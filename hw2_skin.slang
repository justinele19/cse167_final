// hw2_skin.slang -- HW2 Part 7 (Phong, hardware pipeline) + linear blend skinning.
//
// What is new compared to hw2_7.slang:
//   * every vertex carries up to 4 bone ids and weights
//   * the vertex shader blends the bones' skinning matrices:  v' = sum_k w_k M_k v
//   * the model matrix is gone: M_k already maps rest pose -> posed world space
// Everything after skinning (clip-space position, Phong) is the same as HW2.

StructuredBuffer<float3> vertices;       // rest (bind) pose positions, world space
StructuredBuffer<float3> normals;        // rest pose normals
StructuredBuffer<float3> vertex_colors;  // Kd per vertex
StructuredBuffer<uint4>  bone_ids;       // up to 4 bones per vertex
StructuredBuffer<float4> bone_weights;   // their weights (sum to 1)
// Skinning matrices M_j = G_j * inverse(B_j), rewritten every frame from Python.
// Stored as the top 3 rows of each 4x4 (the 4th row is always 0 0 0 1).
// Three float4 rows per bone avoids any row-/column-major mix-up between
// NumPy and Slang (the "try M.T" bug from HW2).
StructuredBuffer<float4> skin_rows;

uniform float4x4 VP;                     // clip_projection @ view (no model matrix)
uniform float3 camera_pos;
uniform float3 light_dir0, light_radiance0;   // warm key light
uniform float3 light_dir1, light_radiance1;   // cool blue fill light
uniform float3 Ks;
uniform float  phong_exponent;
uniform float3 fog_color;

struct Skinned { float3 position; float3 normal; };

// Linear blend skinning for one vertex (lecture 23: v' = sum_i w_i M_i v).
Skinned skin_vertex(uint vid)
{
    uint4  ids = bone_ids[vid];
    float4 w   = bone_weights[vid];
    float4 p   = float4(vertices[vid], 1.0);   // point: translation applies
    float4 n   = float4(normals[vid], 0.0);    // direction: no translation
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
        // Bones only rotate and translate, so the 3x3 part is a rotation and
        // the HW2 inverse-transpose normal matrix equals the matrix itself.
        s.normal   += w[k] * float3(dot(r0, n), dot(r1, n), dot(r2, n));
    }
    s.normal = normalize(s.normal);            // a blend of unit vectors is shorter than 1
    return s;
}

// ------------------------------------------------------------ render pipeline
struct VertexOutput
{
    float4 position  : SV_Position;
    float3 world_pos : POSITION1;
    float3 normal    : NORMAL;
    float3 color     : COLOR0;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID)
{
    Skinned s = skin_vertex(vid);
    VertexOutput o;
    o.position  = mul(VP, float4(s.position, 1.0));   // clip space, no divide (HW2 Part 6)
    o.world_pos = s.position;
    o.normal    = s.normal;
    o.color     = vertex_colors[vid];
    return o;
}

// HW2 Part 7 Phong for one directional light (without the ambient term)
float3 phong(float3 Kd, float3 n, float3 v, float3 l, float3 E)
{
    float ndotl = dot(n, l);
    float3 c = Kd * E * max(0.0, ndotl);
    if (ndotl > 0.0)
        c += Ks * E * pow(max(0.0, dot(reflect(-l, n), v)), phong_exponent);
    return c;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.normal);
    float3 v = normalize(camera_pos - input.world_pos);
    if (dot(n, v) < 0.0) n = -n;                       // cull_mode none: shade back faces too
    float3 Kd = input.color;
    float3 c = 0.2 * Kd                                // HW2 ambient
             + phong(Kd, n, v, normalize(light_dir0), light_radiance0)
             + phong(Kd, n, v, normalize(light_dir1), light_radiance1);
    // optional: distant objects fade into the sky color
    float fog = 1.0 - exp(-max(length(input.world_pos - camera_pos) - 6.0, 0.0) * 0.08);
    c = lerp(c, fog_color, fog);
    return float4(c, 1.0);
}

// ------------------------------------------------------------ compute version
// Same skinning, one thread per vertex, written to buffers. Used to test the
// Slang code against the NumPy reference (validate.py). You could also feed
// its output to your HW2 Part 5 compute rasterizer.
RWStructuredBuffer<float3> out_positions;
RWStructuredBuffer<float3> out_normals;
uniform uint num_vertices;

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
