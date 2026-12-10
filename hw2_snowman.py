# Renders the skinned snowman with the HW2 Part 5 compute rasterizer (+ Part 7 Phong).
# Saves snowman.mp4 and frame_000.png.
#
# Everything runs as compute kernels: slangpy 0.42's Vulkan render pass crashes
# on MoltenVK, and Metal needs Xcode's shader compiler. Before running:
#   export DYLD_LIBRARY_PATH=/opt/homebrew/lib
#   export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json

import numpy as np
import slangpy as spy
import snowman_rig

WIDTH, HEIGHT, FPS = 1280, 720, 30
Z_NEAR = 0.1
SKY = (0.42, 0.52, 0.75)
N_FLAKES = 2500
SNOW_TOP, SNOW_BOTTOM = 5.0, -0.3       # flakes fall from here to just under the ground


def lookat(position, target, up=(0, 1, 0)):            # HW2 Eq. 26
    p, t, u = (np.asarray(x, dtype=float) for x in (position, target, up))
    d = (t - p) / np.linalg.norm(t - p)
    r = np.cross(d, u); r /= np.linalg.norm(r)
    u2 = np.cross(r, d)
    L = np.eye(4)
    L[:3, 0], L[:3, 1], L[:3, 2], L[:3, 3] = r, u2, -d, p
    return L


def camera_at(t):                                       # slow arc around the front
    w = 2 * np.pi / snowman_rig.DURATION
    a = 0.45 * np.sin(w * t)
    eye = [5.6 * np.sin(a), 2.0 + 0.25 * np.sin(2 * w * t), 5.6 * np.cos(a)]
    return lookat(eye, (0, 1.35, 0)), np.array(eye)


def hw2_snowman(snow_detail=1.0, n_frames=None):
    # snow_detail: 1 = bumpy, sparkly snow; 0 = the old smooth look (for before/after comparisons)
    # n_frames: render only the first n frames (None = the whole loop)
    from pathlib import Path
    here = Path(__file__).resolve().parent
    try:
        device = spy.create_device(type=spy.DeviceType.vulkan, include_paths=[here])
    except RuntimeError:
        raise SystemExit('Could not start Vulkan. Run the two export lines '
                         '(DYLD_LIBRARY_PATH and VK_ICD_FILENAMES) in this terminal first.')
    print('rendering on:', device.info.adapter_name, f'({device.info.type.name})', flush=True)

    def kernel(entry):
        return device.create_compute_kernel(device.load_program('hw2_skin.slang', [entry]))
    skin_k, project_k, clear_k, depth_k, id_k, shade_k, snow_k = (kernel(e) for e in (
        'skin_compute', 'project_vertices', 'clear_buffers', 'rasterize_depth', 'rasterize_id', 'shade', 'snow'))

    # rest-pose mesh + weights, uploaded once
    skeleton, m = snowman_rig.build()
    n_verts, n_faces, n_pixels = len(m['V']), len(m['F']), WIDTH * HEIGHT
    U = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access

    def buf(a):
        a = np.ascontiguousarray(a)
        return device.create_buffer(data=a, usage=U, struct_size=a.strides[0], element_count=len(a))

    def empty(n, struct_size):
        return device.create_buffer(element_count=n, struct_size=struct_size, usage=U)

    vertices = buf(m['V'].astype(np.float32))
    normals = buf(m['N'].astype(np.float32))
    vertex_colors = buf(m['C'].astype(np.float32))
    bone_ids = buf(m['ids'].astype(np.uint32))
    bone_weights = buf(m['w'].astype(np.float32))
    faces = buf(m['F'].astype(np.uint32))
    out_positions = empty(n_verts, 12)          # skinned world positions (float3)
    out_normals = empty(n_verts, 12)
    projected_vertices = empty(n_verts, 12)     # pixel x, pixel y, 1 / depth
    depth_buffer = empty(n_pixels, 4)
    triangle_id_buffer = empty(n_pixels, 4)
    n_bones = len(skeleton.names)
    skin_rows = device.create_buffer(element_count=3 * n_bones, struct_size=16,
                                     usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_destination)
    # falling snow: random start + motion per flake, uploaded once (positions come from t in the shader)
    rng = np.random.default_rng(3)
    flake_a = buf(np.stack([rng.uniform(-7, 7, N_FLAKES),              # x0
                            rng.uniform(-7, 4.5, N_FLAKES),            # z0 (camera is at z ~ 5.6)
                            rng.uniform(0, 1, N_FLAKES),               # where in its fall it starts
                            rng.uniform(0.012, 0.03, N_FLAKES)],       # radius
                           axis=1).astype(np.float32))
    flake_b = buf(np.stack([rng.integers(1, 3, N_FLAKES),              # falls 1 or 2 times per loop
                            rng.uniform(0.05, 0.35, N_FLAKES),         # sideways sway
                            rng.integers(1, 4, N_FLAKES),              # sways 1-3 times per loop
                            rng.uniform(0, 2 * np.pi, N_FLAKES)],
                           axis=1).astype(np.float32))
    color_image = device.create_texture(width=WIDTH, height=HEIGHT, format=spy.Format.rgba32_float,
                                        usage=(spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
                                               | spy.TextureUsage.copy_source))

    # HW2 Part 5 projection: world -> camera -> (x, y, 1, depth) -> pixels
    s, a = np.tan(0.39), WIDTH / HEIGHT                  # s = tan(fov_y / 2)
    projection = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0],
                           [0, 0, 0, 1],
                           [0, 0, -1, 0]], dtype=float)
    camera_to_screen = np.array([[WIDTH / (2 * s * a), 0, 0, WIDTH / 2],
                                 [0, -HEIGHT / (2 * s), 0, HEIGHT / 2],
                                 [0, 0, 1, 0],
                                 [0, 0, 0, 1]], dtype=float)

    lights = dict(light_dir0=spy.float3(0.55, 0.75, 0.6), light_radiance0=spy.float3(1.05, 0.82, 0.6),
                  light_dir1=spy.float3(-0.7, 0.35, -0.4), light_radiance1=spy.float3(0.25, 0.35, 0.65),
                  Ks=spy.float3(0.25, 0.25, 0.25), phong_exponent=32.0, fog_color=spy.float3(*SKY))
    raster = dict(num_triangles=n_faces, width=WIDTH, height=HEIGHT, inv_near=1 / Z_NEAR,
                  faces=faces, projected_vertices=projected_vertices, depth_buffer=depth_buffer)

    frames = []
    n_frames = n_frames or int(snowman_rig.DURATION * FPS)
    for f in range(n_frames):
        t = f / FPS
        # pose the skeleton and upload M_j = G_j inv(B_j)
        M = skeleton.skin_matrices(t)
        skin_rows.copy_from_numpy(np.ascontiguousarray(M[:, :3, :].reshape(-1, 4).astype(np.float32)))
        cam_to_world, eye = camera_at(t)
        world_to_screen = (camera_to_screen @ projection @ np.linalg.inv(cam_to_world)).astype(np.float32)

        # vars= fills the shader's globals, keyword arguments fill each kernel's own parameters
        enc = device.create_command_encoder()
        # 1. skin every vertex (world space)
        skin_k.dispatch(thread_count=[n_verts, 1, 1], command_encoder=enc, vars=dict(
            vertices=vertices, normals=normals, bone_ids=bone_ids, bone_weights=bone_weights,
            skin_rows=skin_rows, out_positions=out_positions, out_normals=out_normals, num_vertices=n_verts))
        enc.global_barrier()
        # 2. project to the screen;  3. reset depth + IDs
        project_k.dispatch(thread_count=[n_verts, 1, 1], command_encoder=enc,
                           vars=dict(num_vertices=n_verts, out_positions=out_positions),
                           world_to_screen=spy.float4x4(world_to_screen), projected_vertices=projected_vertices)
        clear_k.dispatch(thread_count=[n_pixels, 1, 1], command_encoder=enc,
                         num_pixels=n_pixels, depth_buffer=depth_buffer, triangle_id_buffer=triangle_id_buffer)
        enc.global_barrier()
        # 4. closest depth per pixel;  5. visible triangle per pixel
        depth_k.dispatch(thread_count=[n_faces, 1, 1], command_encoder=enc, **raster)
        enc.global_barrier()
        id_k.dispatch(thread_count=[n_faces, 1, 1], command_encoder=enc,
                      **raster, triangle_id_buffer=triangle_id_buffer)
        enc.global_barrier()
        # 6. Phong shading from the visible triangle
        shade_k.dispatch(thread_count=[WIDTH, HEIGHT, 1], command_encoder=enc,
                         vars=dict(**lights, camera_pos=spy.float3(*eye),
                                   out_positions=out_positions, out_normals=out_normals,
                                   # snow texture: rest-pose positions + bones so the bumps stick to the snowman
                                   vertices=vertices, bone_ids=bone_ids, skin_rows=skin_rows,
                                   snow_detail=snow_detail, pixel_size=2 * s / HEIGHT),
                         width=WIDTH, height=HEIGHT, faces=faces, vertex_colors=vertex_colors,
                         projected_vertices=projected_vertices, triangle_id_buffer=triangle_id_buffer,
                         image=color_image)
        enc.global_barrier()
        # 7. falling snow on top, hidden behind surfaces by the depth buffer
        snow_k.dispatch(thread_count=[N_FLAKES, 1, 1], command_encoder=enc,
                        vars=dict(camera_pos=spy.float3(*eye), fog_color=spy.float3(*SKY)),
                        num_flakes=N_FLAKES, t=t, duration=snowman_rig.DURATION,
                        top=SNOW_TOP, bottom=SNOW_BOTTOM, world_to_screen=spy.float4x4(world_to_screen),
                        width=WIDTH, height=HEIGHT, focal=HEIGHT / (2 * s), inv_near=1 / Z_NEAR,
                        flake_a=flake_a, flake_b=flake_b, depth_buffer=depth_buffer, image=color_image)
        device.submit_command_buffer(enc.finish())

        img = color_image.to_numpy()[..., :3]
        frames.append((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))   # gamma
        print(f'\rframe {f + 1}/{n_frames}', end='', flush=True)
    print()
    return frames


if __name__ == '__main__':
    # python hw2_snowman.py            -> snowman.mp4 + frame_000.png
    # python hw2_snowman.py --smooth   -> same, without the snow texture, saved as *_smooth
    # python hw2_snowman.py --still    -> only the first frame (fast, for tweaking)
    import sys
    import imageio.v3 as iio
    smooth, still = '--smooth' in sys.argv, '--still' in sys.argv
    suffix = '_smooth' if smooth else ''
    frames = hw2_snowman(snow_detail=0.0 if smooth else 1.0, n_frames=1 if still else None)
    iio.imwrite(f'frame_000{suffix}.png', frames[0])
    if still:
        print(f'saved frame_000{suffix}.png')
    else:
        iio.imwrite(f'snowman{suffix}.mp4', np.stack(frames), fps=FPS)
        print(f'saved snowman{suffix}.mp4 and frame_000{suffix}.png')
