// Skinned snowman: linear blend skinning + the HW2 Part 5 compute rasterizer
// + HW2 Part 7 Phong.
//
// Everything is a compute kernel (no vertex/fragment shaders), because the
// hardware render pass crashes slangpy's Vulkan backend on MoltenVK.
// Per frame, hw2_snowman.py runs these kernels in order:
//   1. skin_compute      one thread per VERTEX:   rest pose -> skinned world pos + normal
//   2. project_vertices  one thread per VERTEX:   world -> screen (xy) + inverse depth (z)
//   3. clear_buffers     one thread per PIXEL:    reset depth + triangle ID
//   4. rasterize_depth   one thread per TRIANGLE: closest depth per pixel
//   5. rasterize_id      one thread per TRIANGLE: which triangle has that depth
//   6. shade             one thread per PIXEL:    Phong from the visible triangle
//   7. snow              one thread per FLAKE:    draw a soft falling snowflake on top
// with a global_barrier between steps.

// ---------------------------------------------------------------------------
// SKINNING
// ---------------------------------------------------------------------------
StructuredBuffer<float3> vertices;       // rest pose
StructuredBuffer<float3> normals;
StructuredBuffer<uint4>  bone_ids;
StructuredBuffer<float4> bone_weights;
// skinning matrices M_j = G_j * inverse(B_j), updated every frame
// stored as 3 rows per bone (the 4th is always 0 0 0 1), which avoids
// the NumPy/Slang row- vs column-major mix-up
StructuredBuffer<float4> skin_rows;

// skinned results (world space), read by the later passes
RWStructuredBuffer<float3> out_positions;
RWStructuredBuffer<float3> out_normals;
uniform uint num_vertices;

struct Skinned { float3 position; float3 normal; };

// v' = sum_k w_k M_k v
Skinned skin_vertex(uint vid)
{
    uint4  ids = bone_ids[vid];
    float4 w   = bone_weights[vid];
    float4 p   = float4(vertices[vid], 1.0);
    float4 n   = float4(normals[vid], 0.0);   // w = 0: no translation
    Skinned s;
    s.position = float3(0.0);
    s.normal   = float3(0.0);
    for (int k = 0; k < 4; k++)
    {
        if (w[k] == 0.0) continue;
        uint j = ids[k];
        float4 r0 = skin_rows[3 * j + 0];
        float4 r1 = skin_rows[3 * j + 1];
        float4 r2 = skin_rows[3 * j + 2];
        s.position += w[k] * float3(dot(r0, p), dot(r1, p), dot(r2, p));
        s.normal   += w[k] * float3(dot(r0, n), dot(r1, n), dot(r2, n));   // bones are rigid, so no inverse-transpose
    }
    s.normal = normalize(s.normal);
    return s;
}

// Step 1 (also used by validate.py to test against NumPy)
[shader("compute")]
[numthreads(64, 1, 1)]
void skin_compute(uint3 tid : SV_DispatchThreadID)
{
    uint vid = tid.x;
    if (vid >= num_vertices) return;
    Skinned s = skin_vertex(vid);
    out_positions[vid] = s.position;
    out_normals[vid]   = s.normal;
}

// ---------------------------------------------------------------------------
// RASTERIZER (HW2 Part 5)
// ---------------------------------------------------------------------------

// Step 2: world -> screen. No model matrix, skinning already placed everything.
// With the HW2 projection, p.w = depth, so p.xyz / p.w = (pixel x, pixel y, 1 / depth).
[shader("compute")]
[numthreads(64, 1, 1)]
void project_vertices(uint tid : SV_DispatchThreadID,        // reads out_positions, num_vertices (globals above)
                      uniform float4x4 world_to_screen,
                      RWStructuredBuffer<float3> projected_vertices)
{
    if (tid >= num_vertices) return;
    float4 p = mul(world_to_screen, float4(out_positions[tid], 1.0));
    projected_vertices[tid] = p.xyz / p.w;
}

// Eq. 4 edge function = 2 x signed area of triangle (a, b, p)
float edge(float2 a, float2 b, float2 p)
{
    float2 e = b - a;
    float2 d = p - a;
    return d.x * e.y - d.y * e.x;
}

// Perspective-correct coverage test, shared by every pass so depths match bit for bit.
// v.xy = screen position, v.z = inverse depth.
bool cover(float3 v0, float3 v1, float3 v2, int2 pixel, out float3 w, out float depth)
{
    w = float3(0, 0, 0);
    depth = 0;
    float2 p = float2(pixel) + 0.5;
    float area = edge(v0.xy, v1.xy, v2.xy);
    if (area == 0) return false;
    float b0 = edge(v1.xy, v2.xy, p) / area;    // Eq. 6
    float b1 = edge(v2.xy, v0.xy, p) / area;
    float b2 = edge(v0.xy, v1.xy, p) / area;
    if (b0 < 0 || b1 < 0 || b2 < 0) return false;
    float3 wi = float3(b0 * v0.z, b1 * v1.z, b2 * v2.z);   // Eq. 15
    float sum = wi.x + wi.y + wi.z;
    depth = 1.0 / sum;
    w = wi / sum;
    return true;
}

// Fetch a triangle's projected vertices. Returns false if any vertex is behind
// the camera or closer than the near plane (1/depth too big): the HW2 rasterizer
// has no clipping, so those triangles are dropped. Only ground triangles at the
// camera's feet hit this, and they are far outside the view.
bool load_triangle(uint3 f, StructuredBuffer<float3> pv, float inv_near,
                   out float3 v0, out float3 v1, out float3 v2)
{
    v0 = pv[f.x]; v1 = pv[f.y]; v2 = pv[f.z];
    float3 iz = float3(v0.z, v1.z, v2.z);
    return all(iz > 0) && all(iz < inv_near);
}

void screen_aabb(float3 v0, float3 v1, float3 v2, uint width, uint height,
                 out int2 aabb_min, out int2 aabb_max)
{
    float2 lo = floor(min(min(v0.xy, v1.xy), v2.xy));
    float2 hi = ceil(max(max(v0.xy, v1.xy), v2.xy));
    aabb_min = max(int2(lo), int2(0, 0));
    aabb_max = min(int2(hi), int2(width, height) - 1);
}

// Step 3
[shader("compute")]
[numthreads(64, 1, 1)]
void clear_buffers(uint tid : SV_DispatchThreadID,
                   uniform uint num_pixels,
                   RWStructuredBuffer<uint> depth_buffer,
                   RWStructuredBuffer<uint> triangle_id_buffer)
{
    if (tid >= num_pixels) return;
    depth_buffer[tid] = 0xffffffff;
    triangle_id_buffer[tid] = 0xffffffff;
}

// Step 4: keep the smallest depth per pixel (positive floats order like their bits)
[shader("compute")]
[numthreads(64, 1, 1)]
void rasterize_depth(uint tid : SV_DispatchThreadID,
                     uniform uint num_triangles,
                     uniform uint width,
                     uniform uint height,
                     uniform float inv_near,
                     StructuredBuffer<uint3> faces,
                     StructuredBuffer<float3> projected_vertices,
                     RWStructuredBuffer<uint> depth_buffer)
{
    if (tid >= num_triangles) return;
    float3 v0, v1, v2;
    if (!load_triangle(faces[tid], projected_vertices, inv_near, v0, v1, v2)) return;
    int2 lo, hi;
    screen_aabb(v0, v1, v2, width, height, lo, hi);
    for (int y = lo.y; y <= hi.y; y++)
        for (int x = lo.x; x <= hi.x; x++)
        {
            float3 w; float depth;
            if (cover(v0, v1, v2, int2(x, y), w, depth))
                InterlockedMin(depth_buffer[y * width + x], asuint(depth));
        }
}

// Step 5: the triangle whose depth equals the stored minimum is visible (smallest ID wins ties)
[shader("compute")]
[numthreads(64, 1, 1)]
void rasterize_id(uint tid : SV_DispatchThreadID,
                  uniform uint num_triangles,
                  uniform uint width,
                  uniform uint height,
                  uniform float inv_near,
                  StructuredBuffer<uint3> faces,
                  StructuredBuffer<float3> projected_vertices,
                  RWStructuredBuffer<uint> depth_buffer,
                  RWStructuredBuffer<uint> triangle_id_buffer)
{
    if (tid >= num_triangles) return;
    float3 v0, v1, v2;
    if (!load_triangle(faces[tid], projected_vertices, inv_near, v0, v1, v2)) return;
    int2 lo, hi;
    screen_aabb(v0, v1, v2, width, height, lo, hi);
    for (int y = lo.y; y <= hi.y; y++)
        for (int x = lo.x; x <= hi.x; x++)
        {
            float3 w; float depth;
            uint idx = y * width + x;
            if (cover(v0, v1, v2, int2(x, y), w, depth) && asuint(depth) == depth_buffer[idx])
                InterlockedMin(triangle_id_buffer[idx], tid);
        }
}

// ---------------------------------------------------------------------------
// SHADING (HW2 Part 7 Phong, two directional lights, snow texture, distance fog)
// ---------------------------------------------------------------------------
uniform float3 camera_pos;
uniform float3 light_dir0, light_radiance0;   // warm key light
uniform float3 light_dir1, light_radiance1;   // cool fill light
uniform float3 Ks;
uniform float  phong_exponent;
uniform float3 fog_color;                     // also the sky

float3 phong(float3 Kd, float3 n, float3 v, float3 l, float3 E)
{
    float ndotl = dot(n, l);
    float3 c = Kd * E * max(0.0, ndotl);
    if (ndotl > 0.0)
        c += Ks * E * pow(max(0.0, dot(reflect(-l, n), v)), phong_exponent);
    return c;
}

// ---------------------------------------------------------------------------
// SNOW TEXTURE: bump-mapped normals + sparkle, both procedural (no image texture)
// ---------------------------------------------------------------------------
uniform float snow_detail;     // 0 = smooth (old look), 1 = bumpy + sparkly
uniform float pixel_size;      // size of one pixel at distance 1 (= 2 s / height), for anti-aliasing

// integer hash -> [0, 1)
float hash3(int3 p)
{
    uint h = uint(p.x) * 73856093u ^ uint(p.y) * 19349663u ^ uint(p.z) * 83492791u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return float(h & 0xffffffu) / 16777216.0;
}

// value noise: random value at each integer lattice point, smoothly interpolated
float value_noise(float3 x)
{
    int3 i = int3(floor(x));
    float3 f = frac(x);
    float3 u = f * f * (3.0 - 2.0 * f);                 // smoothstep, same idea as the skin weights
    float a = lerp(hash3(i + int3(0, 0, 0)), hash3(i + int3(1, 0, 0)), u.x);
    float b = lerp(hash3(i + int3(0, 1, 0)), hash3(i + int3(1, 1, 0)), u.x);
    float c = lerp(hash3(i + int3(0, 0, 1)), hash3(i + int3(1, 0, 1)), u.x);
    float d = lerp(hash3(i + int3(0, 1, 1)), hash3(i + int3(1, 1, 1)), u.x);
    return lerp(lerp(a, b, u.y), lerp(c, d, u.y), u.z);
}

// height of the snow bumps: 3 octaves (lumps, clumps, grain). An octave is
// faded out when its features get smaller than a few pixels, otherwise far
// snow would flicker from frame to frame (aliasing).
float snow_height(float3 p, float footprint)
{
    const float freq[3] = { 7.0, 19.0, 47.0 };
    const float amp[3]  = { 0.016, 0.006, 0.0022 };
    float h = 0.0;
    for (int k = 0; k < 3; k++)
    {
        float fade = saturate(1.0 / (freq[k] * footprint) / 3.0 - 1.0);
        h += fade * amp[k] * value_noise(p * freq[k] + float3(17.0 * k));
    }
    return h;
}

// gradient of the height by central differences
float3 snow_gradient(float3 p, float footprint)
{
    const float e = 0.002;
    return float3(snow_height(p + float3(e, 0, 0), footprint) - snow_height(p - float3(e, 0, 0), footprint),
                  snow_height(p + float3(0, e, 0), footprint) - snow_height(p - float3(0, e, 0), footprint),
                  snow_height(p + float3(0, 0, e), footprint) - snow_height(p - float3(0, 0, e), footprint)) / (2.0 * e);
}

// rotation part of skinning matrix M_j (moves a rest-pose direction to world space)
float3 rotate_by_bone(uint j, float3 d)
{
    return float3(dot(skin_rows[3 * j + 0].xyz, d), dot(skin_rows[3 * j + 1].xyz, d), dot(skin_rows[3 * j + 2].xyz, d));
}

// Step 6: one thread per pixel, deferred shading from the visibility buffer
[shader("compute")]
[numthreads(8, 8, 1)]
void shade(uint2 tid : SV_DispatchThreadID,
           uniform uint width,
           uniform uint height,
           StructuredBuffer<uint3> faces,
           StructuredBuffer<float3> vertex_colors,     // Kd (also reads out_positions / out_normals above)
           StructuredBuffer<float3> projected_vertices,
           StructuredBuffer<uint> triangle_id_buffer,
           RWTexture2D<float4> image)
{
    if (tid.x >= width || tid.y >= height) return;
    uint face_id = triangle_id_buffer[tid.y * width + tid.x];
    if (face_id == 0xffffffff)
    {
        image[tid] = float4(fog_color, 1.0);   // sky
        return;
    }
    uint3 f = faces[face_id];
    float3 w; float depth;
    cover(projected_vertices[f.x], projected_vertices[f.y], projected_vertices[f.z], int2(tid), w, depth);

    // Eq. 17, perspective-correct interpolation of the per-vertex attributes
    float3 world_pos = w.x * out_positions[f.x] + w.y * out_positions[f.y] + w.z * out_positions[f.z];
    float3 n  = normalize(w.x * out_normals[f.x] + w.y * out_normals[f.y] + w.z * out_normals[f.z]);
    float3 Kd = w.x * vertex_colors[f.x] + w.y * vertex_colors[f.y] + w.z * vertex_colors[f.z];

    float3 v = normalize(camera_pos - world_pos);
    if (dot(n, v) < 0.0) n = -n;                       // no culling, so light back faces too
    float3 l0 = normalize(light_dir0), l1 = normalize(light_dir1);

    // Snow texture. Only on snow: snow is the only near-white color with a blue tint
    // (SNOW and the ground), so pure white (hat brim, scarf stripes, ornaments) is skipped.
    float is_snow = snow_detail * saturate((min(Kd.r, Kd.g) - 0.85) / 0.03) * saturate((Kd.b - Kd.r - 0.03) / 0.02);
    float3 sparkle = float3(0.0);
    if (is_snow > 0.0)
    {
        // The noise is looked up at the REST-pose position, so the texture sticks to the
        // snowman as he moves instead of swimming over him. Rest-space directions are then
        // rotated to world space by the bone that moves this triangle (snow is rigid: weight 1).
        float3 rest_pos = w.x * vertices[f.x] + w.y * vertices[f.y] + w.z * vertices[f.z];
        uint bone = bone_ids[f.x].x;
        float footprint = pixel_size * length(world_pos - camera_pos);   // world size of one pixel here

        // bump mapping: tilt the normal against the slope of the height field
        float3 g = rotate_by_bone(bone, snow_gradient(rest_pos, footprint));
        g -= dot(g, n) * n;                            // only the part along the surface tilts it
        n = normalize(n - is_snow * g);

        // sparkle: the surface is split into tiny cells; some cells hold an ice crystal
        // with its own random facet normal. It glints when it mirrors the key light into the camera.
        const float cell = 0.012;
        int3 id = int3(floor(rest_pos / cell));
        if (hash3(id) > 0.6)
        {
            float3 jitter = float3(hash3(id + int3(1, 0, 0)), hash3(id + int3(0, 1, 0)), hash3(id + int3(0, 0, 1))) * 2.0 - 1.0;
            float3 facet = normalize(n + 0.9 * rotate_by_bone(bone, jitter));
            float glint = pow(saturate(dot(reflect(-l0, facet), v)), 120.0);
            float visible = saturate(cell / footprint - 0.7);   // fade out when a cell is smaller than a pixel
            if (dot(n, l0) > 0.0)
                sparkle = is_snow * visible * 6.0 * glint * light_radiance0;
        }
    }

    float3 c = 0.2 * Kd
             + phong(Kd, n, v, l0, light_radiance0)
             + phong(Kd, n, v, l1, light_radiance1)
             + sparkle;
    float fog = 1.0 - exp(-max(length(world_pos - camera_pos) - 6.0, 0.0) * 0.08);   // the far snow fades into the sky
    image[tid] = float4(lerp(c, fog_color, fog), 1.0);
}

// ---------------------------------------------------------------------------
// FALLING SNOW (particles, drawn after shading)
// ---------------------------------------------------------------------------
// Each flake's position is a closed-form function of t, so nothing is stored
// between frames. Every motion repeats a whole number of times per `duration`,
// so the video still loops seamlessly:
//   y(t) = top - ((phase + loops * t / duration) mod 1) * (top - bottom)
//   x(t), z(t) = start + amp * sin / cos(2 pi * sway * t / duration + sway_phase)
// flake_a = (x0, z0, phase, radius)    flake_b = (loops, amp, sway, sway_phase)
// loops and sway are whole numbers.

// Step 7: one thread per flake. Projects the flake center like project_vertices,
// then splats a soft disc. depth_buffer (from step 4) hides flakes behind the snowman
// or the ground.
[shader("compute")]
[numthreads(64, 1, 1)]
void snow(uint tid : SV_DispatchThreadID,
          uniform uint num_flakes,
          uniform float t,
          uniform float duration,
          uniform float top,
          uniform float bottom,
          uniform float4x4 world_to_screen,
          uniform uint width,
          uniform uint height,
          uniform float focal,                       // pixels per unit at depth 1 = height / (2 s)
          uniform float inv_near,
          StructuredBuffer<float4> flake_a,
          StructuredBuffer<float4> flake_b,
          StructuredBuffer<uint> depth_buffer,
          RWTexture2D<float4> image)                 // also reads camera_pos and fog_color (globals)
{
    if (tid >= num_flakes) return;
    float4 fa = flake_a[tid];
    float4 fb = flake_b[tid];
    float u = t / duration;                          // 0 -> 1 over the loop
    float fall = frac(fa.z + fb.x * u);
    float sway = 2.0 * 3.14159265 * fb.z * u + fb.w;
    float3 pos = float3(fa.x + fb.y * sin(sway),
                        top - fall * (top - bottom),
                        fa.y + fb.y * cos(sway));

    float4 p = mul(world_to_screen, float4(pos, 1.0));
    float3 v = p.xyz / p.w;                          // pixel x, pixel y, 1 / depth
    if (v.z <= 0 || v.z > inv_near) return;          // behind the camera or too close
    float depth = 1.0 / v.z;
    float r = clamp(fa.w * focal * v.z, 0.7, 16.0);  // radius in pixels (smaller when far away)

    // far flakes fade into the sky with the same fog as the surfaces
    float fog = 1.0 - exp(-max(length(pos - camera_pos) - 6.0, 0.0) * 0.08);
    float3 color = lerp(float3(1.0, 1.0, 1.0), fog_color, fog);

    int2 lo = max(int2(floor(v.xy - r)), int2(0, 0));
    int2 hi = min(int2(ceil(v.xy + r)), int2(width, height) - 1);
    for (int y = lo.y; y <= hi.y; y++)
        for (int x = lo.x; x <= hi.x; x++)
        {
            uint stored = depth_buffer[y * width + x];   // 0xffffffff = sky, nothing in front
            if (stored != 0xffffffff && asfloat(stored) < depth) continue;   // hidden behind a surface
            float d = length(float2(x, y) + 0.5 - v.xy) / r;
            float alpha = 0.85 * (1.0 - smoothstep(0.4, 1.0, d));            // soft edge
            if (alpha <= 0) continue;
            float4 old = image[int2(x, y)];
            image[int2(x, y)] = float4(lerp(old.rgb, color, alpha), 1.0);
        }
}
