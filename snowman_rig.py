"""snowman_rig.py -- the snowman: meshes, skeleton, skin weights, animation,
and a NumPy reference implementation of linear blend skinning (LBS).

Everything the renderer needs comes from here, so this file is the single
source of truth. The GPU shader (hw2_skin.slang) and the WebGL demo only
evaluate the same formulas.

Linear blend skinning (lecture 23):      v' = sum_i  w_i M_i v
with one skinning matrix per bone:        M_j = G_j(t) * inverse(B_j)
  B_j    : bone j's frame in the rest (bind) pose, bone -> world
  G_j(t) : bone j's frame in the animated pose, bone -> world
At rest G_j = B_j, so every M_j = I and the mesh is unchanged.
"""
import json
import numpy as np

DURATION = 8.0                       # seconds; every motion loops in 8 s
OMEGA = 2.0 * np.pi / DURATION       # base angular frequency (all frequencies are multiples)
MAX_INFLUENCES = 4                   # bones per vertex (we only ever use 2)


# ============================================================ small helpers
def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def translate(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


def axis_angle(axis, angle):
    """3x3 rotation (Rodrigues). Angle in radians."""
    a = normalize(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rot4(axis, angle):
    M = np.eye(4)
    M[:3, :3] = axis_angle(axis, angle)
    return M


def bone_frame(joint, direction):
    """Rest-pose frame of a bone: origin at the joint, local +y along the bone.
    Columns are the local x, y, z axes (like the lookat matrix in HW2)."""
    y = normalize(direction)
    ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = normalize(np.cross(y, ref))
    z = np.cross(x, y)
    B = np.eye(4)
    B[:3, 0], B[:3, 1], B[:3, 2], B[:3, 3] = x, y, z, joint
    return B


# ============================================================ skeleton
class Skeleton:
    def __init__(self):
        self.names, self.parents, self.B = [], [], []
        self.channels = []        # per bone: list of (axis, bias_deg, amp_deg, freq_mult, phase)

    def add(self, name, parent, joint, direction=(0, 1, 0)):
        self.names.append(name)
        self.parents.append(parent)
        self.B.append(bone_frame(np.asarray(joint, float), direction))
        self.channels.append([])
        return len(self.names) - 1

    def idx(self, name):
        return self.names.index(name)

    def animate(self, name, axis, bias=0.0, amp=0.0, freq=1, phase=0.0):
        """Local rotation about a local axis ('x','y','z'):
           angle(t) = bias + amp * sin(freq * OMEGA * t + phase), degrees."""
        self.channels[self.idx(name)].append((axis, bias, amp, freq, phase))

    def local_rotation(self, j, t):
        R = np.eye(4)
        for axis, bias, amp, freq, phase in self.channels[j]:
            ang = np.radians(bias + amp * np.sin(freq * OMEGA * t + phase))
            R = R @ rot4({'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis], ang)
        return R

    def pose(self, t, rest=False, overrides=None):
        """Forward kinematics. Returns G_j (bone -> world) for every bone.
        G_j = G_parent * L_j * R_j(t), with L_j = inv(B_parent) * B_j the
        bone's rest offset from its parent. Parents always come first."""
        G = []
        for j, p in enumerate(self.parents):
            R = np.eye(4) if rest else self.local_rotation(j, t)
            if overrides and j in overrides:
                R = overrides[j]
            if p < 0:
                # the snowman's root bobs a little; the static 'world' bone does not
                root_bob = translate([0, 0.025 * np.sin(2 * OMEGA * t), 0]) if (self.names[j] == 'root' and not rest) else np.eye(4)
                G.append(root_bob @ self.B[j] @ R)
            else:
                L = np.linalg.inv(self.B[p]) @ self.B[j]
                G.append(G[p] @ L @ R)
        return G

    def skin_matrices(self, t, **kw):
        """M_j = G_j * inv(B_j): maps a rest-pose point to its posed position
        as if it were glued rigidly to bone j."""
        G = self.pose(t, **kw)
        return np.stack([G[j] @ np.linalg.inv(self.B[j]) for j in range(len(G))])


# ============================================================ mesh builder
class Mesh:
    """One big mesh. Every vertex has a color (Kd), up to 4 bone ids and
    weights (smooth LBS), plus a 'rigid' bone id for the comparison."""

    def __init__(self):
        self.V, self.N, self.C, self.F = [], [], [], []
        self.ids, self.w, self.rigid = [], [], []
        self.count = 0

    def add(self, V, N, F, colors, ids, weights, rigid):
        n = len(V)
        F = np.asarray(F)
        # consistent winding: flip any triangle whose face normal disagrees with its vertex normals
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        flip = np.einsum('ij,ij->i', fn, N[F].sum(1)) < 0
        F = F.copy(); F[flip] = F[flip][:, [0, 2, 1]]
        self.V.append(V); self.N.append(N); self.C.append(colors)
        self.ids.append(ids); self.w.append(weights); self.rigid.append(rigid)
        self.F.append(np.asarray(F) + self.count)
        self.count += n

    def add_rigid(self, V, N, F, color, bone):
        n = len(V)
        ids = np.zeros((n, MAX_INFLUENCES), int); ids[:, 0] = bone
        w = np.zeros((n, MAX_INFLUENCES)); w[:, 0] = 1.0
        col = np.broadcast_to(np.asarray(color, float), (n, 3)).copy() if np.ndim(color) == 1 else color
        self.add(V, N, F, col, ids, w, np.full(n, bone))

    def arrays(self):
        return dict(V=np.concatenate(self.V), N=np.concatenate(self.N), C=np.concatenate(self.C),
                    F=np.concatenate(self.F).astype(np.int64), ids=np.concatenate(self.ids),
                    w=np.concatenate(self.w), rigid=np.concatenate(self.rigid))


def grid_faces(nu, nv, wrap_v=True):
    F = []
    cols = nv if wrap_v else nv + 1
    for i in range(nu):
        for j in range(nv):
            a, b = i * cols + j, i * cols + (j + 1) % cols if wrap_v else i * cols + j + 1
            c, d = a + cols, b + cols
            F += [(a, c, b), (b, c, d)]
    return F


def ellipsoid(center, radii, nu=32, nv=48):
    V, N = [], []
    for i in range(nu + 1):
        th = np.pi * i / nu
        for j in range(nv):
            ph = 2 * np.pi * j / nv
            d = np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
            V.append(np.asarray(center) + d * radii)
            N.append(normalize(d / np.asarray(radii)))     # ellipsoid normal
    return np.array(V), np.array(N), grid_faces(nu, nv)


def torus(center, axis, R, r, nu=48, nv=16):
    B = bone_frame(np.asarray(center, float), axis)
    ex, ey, ez = B[:3, 0], B[:3, 1], B[:3, 2]
    V, N = [], []
    for i in range(nu + 1):
        a = 2 * np.pi * i / nu
        ring = np.cos(a) * ex + np.sin(a) * ez
        for j in range(nv):
            b = 2 * np.pi * j / nv
            n = np.cos(b) * ring + np.sin(b) * ey
            V.append(np.asarray(center) + R * ring + r * n)
            N.append(n)
    return np.array(V), np.array(N), grid_faces(nu, nv)


def tube(start, direction, length, radius_fn, nh=40, nr=20, aspect=1.0):
    """Generalized cylinder along a straight axis. radius_fn(u), u in [0,1].
    aspect < 1 squashes the cross-section into a flat ribbon (the scarf).
    Returns V, N, F and the arc length s of every vertex (for skin weights)."""
    B = bone_frame(np.asarray(start, float), direction)
    ex, ey, ez = B[:3, 0], B[:3, 1], B[:3, 2]
    V, N, S = [], [], []
    for i in range(nh + 1):
        u = i / nh
        r = radius_fn(u)
        dr = (radius_fn(min(u + 1e-3, 1)) - radius_fn(max(u - 1e-3, 0))) / (2e-3 * length)   # slope for cone normals
        for j in range(nr):
            a = 2 * np.pi * j / nr
            radial = np.cos(a) * ex + np.sin(a) * ez * aspect          # aspect < 1: flat ribbon
            V.append(np.asarray(start) + u * length * ey + r * radial)
            nrm = normalize(np.cos(a) * ex + np.sin(a) * ez / aspect) - dr * ey
            N.append(normalize(nrm))
            S.append(u * length)
    return np.array(V), np.array(N), grid_faces(nh, nr), np.array(S)


def box(center, size):
    c, h = np.asarray(center, float), np.asarray(size, float) / 2
    V, N, F = [], [], []
    for axis in range(3):
        for sgn in (-1, 1):
            n = np.zeros(3); n[axis] = sgn
            u, v = [(a) for a in range(3) if a != axis]
            base = len(V)
            for du, dv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                p = n * h[axis]
                p = p.copy(); p[u] = du * h[u]; p[v] = dv * h[v]
                V.append(c + p); N.append(n)
            F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(V), np.array(N), F


# ============================================================ skin weights
def chain_weights(s, bone_ids, lengths, blend=0.12, parent=None):
    """Weights for a vertex at arc length s along a chain of bones.
    Rigid: the bone whose segment contains s (the 'closest joint' rule).
    Smooth: near each joint, cross-fade between the two bones with a
    smoothstep over [joint - blend, joint + blend] (the lecture's
    'assign closest, then smooth' idea, done along the chain).
    If parent is given, the chain's base also blends into the parent bone."""
    joints = np.concatenate([[0.0], np.cumsum(lengths)])
    seg = int(np.clip(np.searchsorted(joints, s, side='right') - 1, 0, len(lengths) - 1))
    ids = np.zeros(MAX_INFLUENCES, int); w = np.zeros(MAX_INFLUENCES)
    ids[0], w[0] = bone_ids[seg], 1.0
    rigid = bone_ids[seg]
    cands = [(k, bone_ids[k - 1], bone_ids[k]) for k in range(1, len(lengths))]
    if parent is not None:
        cands.append((0, parent, bone_ids[0]))
    for k, a, b in cands:
        if abs(s - joints[k]) < blend:
            x = (s - joints[k] + blend) / (2 * blend)
            f = x * x * (3 - 2 * x)                       # smoothstep
            ids[:2], w[:2] = (a, b), (1 - f, f)
            break
    return ids, w, rigid


def add_chain(mesh, V, N, F, S, color, bone_ids, lengths, blend, parent=None):
    n = len(V)
    ids = np.zeros((n, MAX_INFLUENCES), int); w = np.zeros((n, MAX_INFLUENCES)); rigid = np.zeros(n, int)
    for i in range(n):
        ids[i], w[i], rigid[i] = chain_weights(S[i], bone_ids, lengths, blend, parent)
    col = color(S) if callable(color) else np.broadcast_to(np.asarray(color, float), (n, 3)).copy()
    mesh.add(V, N, F, col, ids, w, rigid)


def chain(sk, prefix, parent, start, direction, lengths):
    d = normalize(direction)
    ids, p = [], np.asarray(start, float)
    for k, L in enumerate(lengths):
        ids.append(sk.add(f'{prefix}{k}', parent if k == 0 else ids[-1], p, d))
        p = p + d * L
    return ids


# ============================================================ the snowman
def hgt(x, z):
    """Snow drifts (flat near the snowman)."""
    return 0.06 * np.sin(0.7 * x) * np.cos(0.5 * z) + 0.04 * np.sin(1.3 * z + 0.4 * x) - 0.02


def ground_y(x, z):
    return hgt(x, z) * min(1.0, np.hypot(x, z) / 1.2)


SNOW = (0.93, 0.95, 1.0)
COAL = (0.05, 0.05, 0.06)
TWIG = (0.42, 0.26, 0.15)
CARROT = (1.0, 0.45, 0.08)
RED = (0.82, 0.08, 0.10)
WHITE = (0.97, 0.97, 0.97)
GREEN = (0.10, 0.42, 0.22)
GOLD = (1.0, 0.78, 0.2)


def build():
    sk, mesh = Skeleton(), Mesh()

    # ---- bones: body -------------------------------------------------------
    world = sk.add('world', -1, (0, 0, 0))                       # static scenery
    root = sk.add('root', -1, (0, 0, 0))                         # snowman base
    torso = sk.add('torso', root, (0, 1.15, 0))
    head = sk.add('head', torso, (0, 1.92, 0))

    # ---- arms: 3-bone twig chains (from the middle snowball outward and up)
    arm_len = [0.42, 0.36, 0.32]
    r_dir, l_dir = normalize((0.9, 0.45, 0.05)), normalize((-0.9, 0.35, 0.05))
    r_start, l_start = np.array([0.42, 1.62, 0.0]), np.array([-0.42, 1.58, 0.0])
    r_arm = chain(sk, 'r_arm', torso, r_start, r_dir, arm_len)
    l_arm = chain(sk, 'l_arm', torso, l_start, l_dir, arm_len)

    # ---- Santa hat: straight cone in the rest pose, the pose bends it ------
    hat_len = [0.2, 0.2, 0.18, 0.16]
    hat_start = np.array([0.0, 2.48, 0.0])
    hat = chain(sk, 'hat', head, hat_start, (0, 1, 0), hat_len)

    # ---- scarf tail: flat ribbon hanging from the neck ---------------------
    scarf_len = [0.16, 0.16, 0.16, 0.16, 0.16]
    scarf_start = np.array([0.18, 1.9, 0.43])
    scarf_dir = normalize((0.18, -1.0, 0.55))
    scarf = chain(sk, 'scarf', torso, scarf_start, scarf_dir, scarf_len)

    # ---- animation channels (degrees) --------------------------------------
    sk.animate('root', 'z', 0, 2.5, 1, 0.0)            # gentle sway
    sk.animate('torso', 'y', 0, 12, 1, 0.0)            # turn to look around
    sk.animate('torso', 'z', 0, 3, 1, 0.8)
    sk.animate('head', 'y', 0, 18, 1, 0.6)
    sk.animate('head', 'z', 0, 7, 2, 0.0)              # head tilt
    # right arm waves: the same wave travels down the chain (phase lag)
    sk.animate('r_arm0', 'z', 38, 12, 4, 0.0)
    sk.animate('r_arm1', 'z', 15, 28, 4, -0.7)
    sk.animate('r_arm2', 'z', 10, 32, 4, -1.4)
    # left arm relaxes and sways
    sk.animate('l_arm0', 'z', 8, 6, 1, 0.3)
    sk.animate('l_arm1', 'z', -10, 10, 2, 0.0)
    sk.animate('l_arm2', 'z', -6, 12, 2, -0.6)
    # hat droops to the side and flops as the head moves
    sk.animate('hat0', 'z', -8, 3, 2, 0.0)
    for k in range(1, 4):
        sk.animate(f'hat{k}', 'z', -28, 8 + 3 * k, 2, -0.7 * k)
        sk.animate(f'hat{k}', 'x', 0, 6, 1, -0.5 * k)
    # scarf flaps in the wind: bigger and later toward the free end.
    # (+ angle about the scarf's local x lifts it forward, away from the body)
    for k in range(5):
        sk.animate(f'scarf{k}', 'x', 3 + 3 * k, 5 + 3 * k, 3, -0.9 * k)
        sk.animate(f'scarf{k}', 'z', 4 * k, 4 + 3 * k, 2, -0.8 * k)

    # ---- geometry: snowballs, face, buttons (rigid: weight 1 on one bone) ---
    for c, r, bone in [((0, 0.62, 0), (0.72, 0.64, 0.72), root),
                       ((0, 1.45, 0), (0.52, 0.48, 0.52), torso),
                       ((0, 2.2, 0), (0.36, 0.35, 0.36), head)]:
        V, N, F = ellipsoid(c, r)
        mesh.add_rigid(V, N, F, SNOW, bone)
    for x in (-0.12, 0.12):                                       # coal eyes
        V, N, F = ellipsoid((x, 2.3, 0.31), (0.045,) * 3, 12, 16)
        mesh.add_rigid(V, N, F, COAL, head)
    for k, y in enumerate((1.62, 1.45, 1.28)):                     # coal buttons
        z = np.sqrt(max(0.52 ** 2 - (y - 1.45) ** 2 * (0.52 / 0.48) ** 2, 0)) * 0.98
        V, N, F = ellipsoid((0, y, z), (0.05,) * 3, 12, 16)
        mesh.add_rigid(V, N, F, COAL, torso)
    for k in range(5):                                             # coal smile
        a = np.radians(-40 + 20 * k)
        V, N, F = ellipsoid((0.17 * np.sin(a), 2.13 - 0.05 * np.cos(a) + 0.04, 0.32), (0.028,) * 3, 8, 12)
        mesh.add_rigid(V, N, F, COAL, head)
    V, N, F, S = tube((0, 2.21, 0.33), (0, -0.05, 1), 0.32, lambda u: 0.055 * (1 - u) + 0.004, 12, 16)
    mesh.add_rigid(V, N, F, CARROT, head)                         # carrot nose

    # ---- arms (skinned) + little twig fingers (rigid on the last bone) ----
    for ids, start, d in [(r_arm, r_start, r_dir), (l_arm, l_start, l_dir)]:
        V, N, F, S = tube(start, d, sum(arm_len), lambda u: 0.045 - 0.018 * u, 48, 12)
        add_chain(mesh, V, N, F, S, TWIG, ids, arm_len, blend=0.09)
        tip = start + d * sum(arm_len)
        for spread in (-35, 35):
            fd = axis_angle((0, 0, 1), np.radians(spread)) @ d
            V, N, F, S = tube(tip - d * 0.03, fd, 0.16, lambda u: 0.022 - 0.012 * u, 6, 8)
            mesh.add_rigid(V, N, F, TWIG, ids[-1])

    # ---- hat: cone + white fur band + pompom -------------------------------
    H = sum(hat_len)
    V, N, F, S = tube(hat_start, (0, 1, 0), H, lambda u: 0.3 * (1 - u) ** 1.1 + 0.012, 60, 28)
    add_chain(mesh, V, N, F, S, RED, hat, hat_len, blend=0.08, parent=head)
    V, N, F = torus((0, 2.47, 0), (0, 1, 0), 0.3, 0.07, 48, 16)
    mesh.add_rigid(V, N, F, WHITE, head)
    V, N, F = ellipsoid(hat_start + np.array([0, H + 0.03, 0]), (0.085,) * 3, 14, 20)
    mesh.add_rigid(V, N, F, WHITE, hat[-1])

    # ---- scarf: ring around the neck + striped tail ------------------------
    def stripes(s_or_angle, period):
        band = (np.floor(np.asarray(s_or_angle) / period) % 2)[:, None]
        return np.where(band > 0, np.array(WHITE), np.array(RED))
    V, N, F = torus((0, 1.93, 0), (0, 1, 0), 0.33, 0.085, 64, 16)
    ang = (np.degrees(np.arctan2(V[:, 2], V[:, 0])) + 360) % 360
    mesh.add_rigid(V, N, F, stripes(ang, 22.5), torso)
    V, N, F, S = tube(scarf_start, scarf_dir, sum(scarf_len), lambda u: 0.12 * min(1.0, 0.15 + (1 - u) / 0.03), 60, 24, aspect=0.28)
    add_chain(mesh, V, N, F, S, lambda s: stripes(s, 0.1), scarf, scarf_len, blend=0.06, parent=torso)

    # ---- scenery (static, bone 'world') ------------------------------------
    # snowy ground: a subdivided disc with soft drifts
    nu, nv, R = 40, 96, 14.0
    V, N = [], []
    for i in range(nu + 1):
        rr = R * (i / nu) ** 1.5
        for j in range(nv):
            a = 2 * np.pi * j / nv
            x, z = rr * np.cos(a), rr * np.sin(a)
            y = hgt(x, z) * min(1.0, rr / 1.2)
            e = 1e-3
            dx = (hgt(x + e, z) - hgt(x - e, z)) / (2 * e) * min(1.0, rr / 1.2)
            dz = (hgt(x, z + e) - hgt(x, z - e)) / (2 * e) * min(1.0, rr / 1.2)
            V.append((x, y, z)); N.append(normalize((-dx, 1, -dz)))
    F = grid_faces(nu, nv)
    mesh.add_rigid(np.array(V), np.array(N), F, (0.88, 0.92, 1.0), world)

    # Christmas trees: stacked cones + trunk + ornaments + star
    rng = np.random.default_rng(7)
    for (tx, tz, s) in [(-3.0, -2.6, 1.2), (3.3, -3.4, 1.45), (-5.6, -6.5, 1.8), (6.2, -7.0, 2.0), (0.8, -8.5, 1.6)]:
        base = np.array([tx, ground_y(tx, tz), tz])
        V, N, F, S = tube(base - [0, 0.05, 0], (0, 1, 0), 0.5 * s, lambda u: 0.12 * s, 4, 12)
        mesh.add_rigid(V, N, F, (0.35, 0.22, 0.12), world)
        for k, (y0, r0, h0) in enumerate([(0.35, 0.95, 1.1), (0.95, 0.75, 0.95), (1.5, 0.55, 0.8)]):
            V, N, F, S = tube(base + [0, y0 * s, 0], (0, 1, 0), h0 * s, lambda u, r0=r0: r0 * s * (1 - u) + 0.01, 10, 28)
            mesh.add_rigid(V, N, F, GREEN, world)
            for m in range(7 + 3 * (2 - k)):                   # ornaments on the cone surface
                a, u = rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.45)
                rad = r0 * s * (1 - u) + 0.03
                p = base + [rad * np.cos(a), (y0 + u * h0) * s, rad * np.sin(a)]
                col = [RED, GOLD, (0.2, 0.45, 0.95), WHITE][m % 4]
                V, N, F = ellipsoid(p, (0.06 * s,) * 3, 8, 12)
                mesh.add_rigid(V, N, F, col, world)
        V, N, F = ellipsoid(base + [0, (1.5 + 0.8) * s + 0.05, 0], (0.11 * s,) * 3, 10, 14)
        mesh.add_rigid(V, N, F, GOLD, world)

    # presents: box + two ribbons + bow
    for (px, pz, size, col, rib) in [(1.35, 0.9, (0.5, 0.42, 0.5), (0.15, 0.5, 0.85), GOLD),
                                     (1.95, 0.35, (0.38, 0.3, 0.38), RED, WHITE),
                                     (-1.5, 0.8, (0.44, 0.5, 0.44), (0.2, 0.6, 0.3), RED)]:
        sx, sy, sz = size
        c = np.array([px, ground_y(px, pz) + sy / 2 - 0.01, pz])
        for (sz_, col_) in [((sx, sy, sz), col), ((sx * 0.22, sy * 1.02, sz * 1.02), rib), ((sx * 1.02, sy * 1.02, sz * 0.22), rib)]:
            V, N, F = box(c, sz_)
            mesh.add_rigid(V, N, F, col_, world)
        for dx in (-0.06, 0.06):
            V, N, F = ellipsoid(c + [dx, sy / 2 + 0.04, 0], (0.06, 0.04, 0.04), 8, 12)
            mesh.add_rigid(V, N, F, rib, world)

    return sk, mesh.arrays()


# ============================================================ NumPy reference LBS
def skin(V, N, ids, w, M):
    """Reference linear blend skinning: v' = sum_i w_i M_i v (lecture 23).
    Normals use the same blended matrix (no translation, then renormalize).
    Our bone transforms are rigid, so their 3x3 parts are rotations and the
    inverse-transpose rule from HW2 gives the same matrix."""
    Vh = np.c_[V, np.ones(len(V))]
    P = np.zeros((len(V), 3)); Nn = np.zeros((len(V), 3))
    for k in range(ids.shape[1]):
        Mk = M[ids[:, k]]                                   # (n, 4, 4)
        P += w[:, k:k + 1] * np.einsum('nij,nj->ni', Mk, Vh)[:, :3]
        Nn += w[:, k:k + 1] * np.einsum('nij,nj->ni', Mk[:, :3, :3], N)
    return P, Nn / np.linalg.norm(Nn, axis=1, keepdims=True)


def rigid_as_weights(rigid):
    ids = np.zeros((len(rigid), MAX_INFLUENCES), int); ids[:, 0] = rigid
    w = np.zeros((len(rigid), MAX_INFLUENCES)); w[:, 0] = 1
    return ids, w


def export_json(path):
    """Everything the WebGL demo needs, including the animation channels, so
    the browser evaluates exactly the same animation as this file."""
    import base64
    sk, m = build()
    def b64(a, dt):
        return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode()
    data = {
        'duration': DURATION,
        'bones': [{'name': n, 'parent': p, 'B': sk.B[j].T.flatten().tolist(),          # column-major
                   'channels': [list(c) for c in sk.channels[j]]}
                  for j, (n, p) in enumerate(zip(sk.names, sk.parents))],
        'num_vertices': len(m['V']), 'num_faces': len(m['F']),
        'V': b64(m['V'], '<f4'), 'N': b64(m['N'], '<f4'), 'C': b64(m['C'], '<f4'),
        'ids': b64(m['ids'], 'u1'), 'w': b64(m['w'], '<f4'), 'rigid': b64(m['rigid'], 'u1'),
        'F': b64(m['F'], '<u2' if len(m['V']) < 65536 else '<u4'),
        'index32': len(m['V']) >= 65536,
    }
    json.dump(data, open(path, 'w'))
    return sk, m


if __name__ == '__main__':
    sk, m = build()
    print(len(sk.names), 'bones;', len(m['V']), 'vertices;', len(m['F']), 'triangles')
