"""hw2_snowman.py -- host code for the skinned snowman, written like hw2_6()/hw2_7().

Drop hw2_skin.slang next to your other HW2 shaders and call hw2_snowman(args)
the way you call hw2_7(args). The structure (device, pipeline, render pass,
ShaderCursor, draw_indexed) follows the HW2 Part 6 host code; the new parts
are marked NEW.

NOTE: written against the slangpy API used in HW2 but not run here (this
workspace has no GPU, and slangpy's CPU device has no render pipeline).
The skinning itself was tested: hw2_skin.slang's compute kernel matches the
NumPy reference to ~6e-7 (see validate.py). If something fails to bind,
compare field names with your hw2_7() and adjust.
"""
import numpy as np
import slangpy as spy
import snowman_rig

WIDTH, HEIGHT, FPS = 1280, 720, 30
Z_NEAR = 0.1


def lookat(position, target, up=(0, 1, 0)):            # same as HW2 Eq. 26
    p, t, u = (np.asarray(x, dtype=float) for x in (position, target, up))
    d = (t - p) / np.linalg.norm(t - p)
    r = np.cross(d, u); r /= np.linalg.norm(r)
    u2 = np.cross(r, d)
    L = np.eye(4)
    L[:3, 0], L[:3, 1], L[:3, 2], L[:3, 3] = r, u2, -d, p
    return L


def camera_at(t):                                       # slow arc in front of the snowman
    w = 2 * np.pi / snowman_rig.DURATION
    a = 0.45 * np.sin(w * t)
    eye = [5.6 * np.sin(a), 2.0 + 0.25 * np.sin(2 * w * t), 5.6 * np.cos(a)]
    return lookat(eye, (0, 1.35, 0)), np.array(eye)


def hw2_snowman(args=None):
    from pathlib import Path
    here = Path(__file__).resolve().parent              # find hw2_skin.slang next to this file
    device = spy.create_device(include_paths=[here])    # your GPU (Vulkan / D3D12 / Metal)
    print('rendering on:', device.info.adapter_name)
    program = device.load_program('hw2_skin.slang', ['vertex_main', 'fragment_main'])

    # ---- NEW: build the rigged mesh once (rest pose + weights) -------------
    skeleton, m = snowman_rig.build()
    usage = spy.BufferUsage.shader_resource

    def buf(a):
        a = np.ascontiguousarray(a)
        return device.create_buffer(data=a, usage=usage, struct_size=a.strides[0], element_count=len(a))

    gpu = {
        'vertices': buf(m['V'].astype(np.float32)),
        'normals': buf(m['N'].astype(np.float32)),
        'vertex_colors': buf(m['C'].astype(np.float32)),
        'bone_ids': buf(m['ids'].astype(np.uint32)),
        'bone_weights': buf(m['w'].astype(np.float32)),
    }
    indices = device.create_buffer(data=m['F'].astype(np.uint32).flatten(), usage=spy.BufferUsage.index_buffer)
    # one buffer for the skinning matrices, rewritten every frame
    n_bones = len(skeleton.names)
    skin_rows = device.create_buffer(element_count=3 * n_bones, struct_size=16,
                                     usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_destination)

    # ---- same pipeline setup as hw2_6 / hw2_7 ------------------------------
    color_image = device.create_texture(width=WIDTH, height=HEIGHT, format=spy.Format.rgba32_float,
                                        usage=(spy.TextureUsage.render_target | spy.TextureUsage.shader_resource
                                               | spy.TextureUsage.copy_source))
    depth_image = device.create_texture(width=WIDTH, height=HEIGHT, format=spy.Format.d32_float,
                                        usage=spy.TextureUsage.depth_stencil)
    pipeline = device.create_render_pipeline(
        program=program, input_layout=None, primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[spy.ColorTargetDesc({'format': color_image.format})],
        depth_stencil=spy.DepthStencilDesc({'format': spy.Format.d32_float, 'depth_test_enable': True,
                                            'depth_write_enable': True, 'depth_func': spy.ComparisonFunc.less}),
        rasterizer=spy.RasterizerDesc({'cull_mode': spy.CullMode.none}))
    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [spy.RenderPassColorAttachment({
            'view': color_image.create_view(), 'load_op': spy.LoadOp.clear, 'store_op': spy.StoreOp.store,
            'clear_value': spy.float4(0.42, 0.52, 0.75, 1.0)})],                 # sky color
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_image.create_view(), 'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.store, 'depth_clear_value': 1.0})})
    render_state = spy.RenderState({
        'viewports': [spy.Viewport.from_size(WIDTH, HEIGHT)],
        'scissor_rects': [spy.ScissorRect.from_size(WIDTH, HEIGHT)],
        'index_buffer': spy.BufferOffsetPair(indices),
        'index_format': spy.IndexFormat.uint32})

    s, a = np.tan(0.39), WIDTH / HEIGHT                # s = tan(fov_y/2), same view as the WebGL demo
    clip_projection = np.array([[1 / (s * a), 0, 0, 0],
                                [0, 1 / s, 0, 0],
                                [0, 0, -1, -Z_NEAR],
                                [0, 0, -1, 0]], dtype=np.float32)

    frames = []
    n_frames = int(snowman_rig.DURATION * FPS)
    for f in range(n_frames):
        t = f / FPS
        # ---- NEW: pose the skeleton and upload the skinning matrices -------
        M = skeleton.skin_matrices(t)                    # (n_bones, 4, 4), M_j = G_j inv(B_j)
        skin_rows.copy_from_numpy(np.ascontiguousarray(M[:, :3, :].reshape(-1, 4).astype(np.float32)))

        cam_to_world, eye = camera_at(t)
        VP = clip_projection @ np.linalg.inv(cam_to_world)   # no model matrix: skinning does it

        enc = device.create_command_encoder()
        rp = enc.begin_render_pass(render_pass_desc)
        root = rp.bind_pipeline(pipeline)
        cur = spy.ShaderCursor(root)
        for name, b in gpu.items():
            cur.find_field(name).write(b)
        cur.find_field('skin_rows').write(skin_rows)
        cur.find_field('VP').write(spy.float4x4(VP))
        cur.find_field('camera_pos').write(spy.float3(*eye))
        cur.find_field('light_dir0').write(spy.float3(0.55, 0.75, 0.6))
        cur.find_field('light_radiance0').write(spy.float3(1.05, 0.82, 0.6))
        cur.find_field('light_dir1').write(spy.float3(-0.7, 0.35, -0.4))
        cur.find_field('light_radiance1').write(spy.float3(0.25, 0.35, 0.65))
        cur.find_field('Ks').write(spy.float3(0.25, 0.25, 0.25))
        cur.find_field('phong_exponent').write(32.0)
        cur.find_field('fog_color').write(spy.float3(0.42, 0.52, 0.75))
        rp.set_render_state(render_state)
        rp.draw_indexed(spy.DrawArguments({'vertex_count': 3 * len(m['F']), 'instance_count': 1,
                                           'start_index_location': 0}))
        rp.end()
        device.submit_command_buffer(enc.finish())
        img = color_image.to_numpy()[..., :3]
        frames.append((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))   # gamma, as in the WebGL demo
        print(f'\rframe {f + 1}/{n_frames}', end='', flush=True)
    print()
    return frames


if __name__ == '__main__':
    import imageio.v3 as iio
    frames = hw2_snowman()
    iio.imwrite('frame_000.png', frames[0])            # quick look at the first frame
    iio.imwrite('snowman.mp4', np.stack(frames), fps=FPS)
    print('saved snowman.mp4 and frame_000.png')
