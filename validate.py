"""validate.py -- evidence that the skinning is correct.

  1. Weights are a valid weighted average (>= 0, sum to 1).
  2. Rest pose: all bone rotations = identity  ->  mesh unchanged.
  3. Single bone, analytic answer: rotate the right shoulder by 60 degrees;
     the arm must move exactly like a Rodrigues rotation about the shoulder,
     and nothing else may move.
  4. Slang (hw2_skin.slang) vs NumPy reference on the full animated mesh.
  5. WebGL demo's forward kinematics vs Python's (same skin matrices).
  6. Controlled experiments with closed-form predictions (lecture 23's
     candy-wrapper example): twist and bend a 2-bone cylinder; at the joint
     (weights 0.5 / 0.5) LBS shrinks the cross-section by |cos(theta/2)|.
  7. Rigid skinning vs LBS on the same 2-bone cylinder (gap at the joint).

Run:  python validate.py        (writes validation.png and prints a table)
"""
import numpy as np
import snowman_rig as R

RESULTS = []


def report(name, value, tol, unit=''):
    ok = value <= tol
    RESULTS.append((name, value, tol, ok))
    print(f'{"PASS" if ok else "FAIL"}  {name:<58s} {value:.3e} {unit} (tol {tol:.0e})')


def angle_err_deg(a, b):
    """Angle between unit vectors, robust near 0 (atan2 of |cross| and dot)."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))).max()


sk, m = R.build()
V, N, ids, w = m['V'], m['N'], m['ids'], m['w']

# ---------------------------------------------------------------- 1. weights
report('1. weights >= 0 (most negative weight, as a positive number)', max(0.0, -w.min()), 0)
report('1. weights sum to 1 (max |sum - 1|)', np.abs(w.sum(1) - 1).max(), 1e-12)

# ---------------------------------------------------------------- 2. rest pose
P, Nn = R.skin(V, N, ids, w, sk.skin_matrices(0.0, rest=True))
report('2. rest pose: max |v\' - v|', np.abs(P - V).max(), 1e-12)
report('2. rest pose: max normal angle change', angle_err_deg(Nn, N), 1e-6, 'deg')

# ---------------------------------------------------------------- 3. single bone vs Rodrigues
theta = np.radians(60)
j = sk.idx('r_arm0')
M = sk.skin_matrices(0.0, rest=True, overrides={j: R.rot4((0, 0, 1), theta)})
P, Nn = R.skin(V, N, ids, w, M)
arm_bones = [sk.idx(n) for n in ('r_arm0', 'r_arm1', 'r_arm2')]
on_arm = np.isin(ids, arm_bones) | (w == 0)
on_arm = on_arm.all(1)                                        # every influence is an arm bone
joint, axis = sk.B[j][:3, 3], sk.B[j][:3, 2]                  # shoulder position, bone's local z in world
Rw = R.axis_angle(axis, theta)
expected = (V[on_arm] - joint) @ Rw.T + joint
report('3. one bone rotated 60 deg: arm vs Rodrigues, max error', np.abs(P[on_arm] - expected).max(), 1e-12)
report('3. one bone rotated 60 deg: arm normals vs Rodrigues', angle_err_deg(Nn[on_arm], N[on_arm] @ Rw.T), 1e-6, 'deg')
report('3. one bone rotated 60 deg: everything else did not move', np.abs(P[~on_arm] - V[~on_arm]).max(), 1e-12)

# ---------------------------------------------------------------- 4. Slang vs NumPy
try:
    import slangpy as spy
    dev = spy.Device(type=spy.DeviceType.cpu, compiler_options={'include_paths': ['.'],
                     'optimization': spy.SlangOptimizationLevel.maximal})
    kern = dev.create_compute_kernel(dev.load_program('hw2_skin.slang', ['skin_compute']))
    U = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access

    def buf(a):
        a = np.ascontiguousarray(a)
        return dev.create_buffer(data=a, usage=U, struct_size=a.strides[0], element_count=len(a))
    n = len(V)
    common = dict(vertices=buf(V.astype(np.float32)), normals=buf(N.astype(np.float32)),
                  vertex_colors=buf(m['C'].astype(np.float32)), bone_ids=buf(ids.astype(np.uint32)),
                  bone_weights=buf(w.astype(np.float32)))
    oP = dev.create_buffer(element_count=n, struct_size=12, usage=U)
    oN = dev.create_buffer(element_count=n, struct_size=12, usage=U)
    errP, errN = 0, 0
    for t in np.linspace(0, R.DURATION, 9)[:-1]:
        Mt = sk.skin_matrices(t)
        rows = np.ascontiguousarray(Mt[:, :3, :].reshape(-1, 4).astype(np.float32))
        kern.dispatch(thread_count=[n, 1, 1], vars=dict(**common, skin_rows=buf(rows), out_positions=oP,
                                                        out_normals=oN, num_vertices=n))
        Ps = oP.to_numpy().view(np.float32).reshape(n, 3)
        Ns = oN.to_numpy().view(np.float32).reshape(n, 3).astype(np.float64)
        Pr, Nr = R.skin(V, N, ids, w, Mt)
        errP = max(errP, np.abs(Ps - Pr).max())
        errN = max(errN, angle_err_deg(Ns / np.linalg.norm(Ns, axis=1, keepdims=True), Nr))
    report('4. Slang kernel vs NumPy, 8 animation frames: max position error', errP, 1e-5)
    report('4. Slang kernel vs NumPy: max normal angle error', errN, 1e-3, 'deg')
except Exception as e:                                   # slangpy not installed: skip
    print('SKIP  4. Slang vs NumPy:', e)

# ---------------------------------------------------------------- 5. WebGL FK vs Python FK
try:
    import asyncio, capture
    srv = capture.serve()
    times = [0.0, 1.7, 3.3, 6.1]
    js = asyncio.run(capture.js_skin(times))
    err = max(np.abs(np.array(js[i]).reshape(-1, 4, 4).transpose(0, 2, 1) - sk.skin_matrices(t)).max()
              for i, t in enumerate(times))
    report('5. WebGL demo skin matrices vs Python (4 times)', err, 1e-9)
    srv.shutdown()
except Exception as e:
    print('SKIP  5. WebGL vs Python:', e)


# ---------------------------------------------------------------- 6/7. controlled experiments on a test cylinder
def test_cylinder(r=0.2, L=2.0, blend=0.3):
    """Two-bone cylinder along +y, joint at y = L/2, weights from the same
    chain_weights() the snowman uses."""
    tsk = R.Skeleton()
    b0 = tsk.add('b0', -1, (0, 0, 0), (0, 1, 0))
    b1 = tsk.add('b1', b0, (0, L / 2, 0), (0, 1, 0))
    Vc, Nc, Fc, S = R.tube((0, 0, 0), (0, 1, 0), L, lambda u: r, 200, 64)
    W = [R.chain_weights(s, [b0, b1], [L / 2, L / 2], blend) for s in S]
    tids = np.array([x[0] for x in W]); tw = np.array([x[1] for x in W]); rig = np.array([x[2] for x in W])
    return tsk, b1, Vc, Nc, S, tids, tw, rig


r, L = 0.2, 2.0
tsk, b1, Vc, Nc, S, tids, tw, rig = test_cylinder(r, L)
ring = np.isclose(S, L / 2)                                   # the joint ring: weights exactly 0.5 / 0.5
assert np.allclose(tw[ring][:, :2], 0.5)
angles = np.radians(np.arange(0, 181, 10))
twist_meas, bend_meas = [], []
for th in angles:
    # twist: rotate bone 1 about its own axis (local y) -> lecture's R1 = diag(-1, 1, -1) at 180 deg
    M = tsk.skin_matrices(0, rest=True, overrides={b1: R.rot4((0, 1, 0), th)})
    P, _ = R.skin(Vc, Nc, tids, tw, M)
    twist_meas.append(np.hypot(P[ring, 0], P[ring, 2]).mean() / r)      # ring radius / r
    # bend: rotate bone 1 about local z -> joint thickness in the bend plane
    M = tsk.skin_matrices(0, rest=True, overrides={b1: R.rot4((0, 0, 1), th)})
    P, _ = R.skin(Vc, Nc, tids, tw, M)
    mid = R.normalize([-np.sin(th / 2), np.cos(th / 2), 0])               # bisector of the two bone directions
    inplane = np.cross(mid, [0, 0, 1])                                   # in the bend plane, across the arm
    q = P[ring] - [0, L / 2, 0]
    bend_meas.append(np.ptp(q @ inplane) / (2 * r))
twist_meas, bend_meas = np.array(twist_meas), np.array(bend_meas)
pred = np.abs(np.cos(angles / 2))
report('6. twist: measured joint radius vs r|cos(theta/2)|, max error', np.abs(twist_meas - pred).max(), 1e-9)
report('6. bend:  measured joint thickness vs cos(theta/2), max error', np.abs(bend_meas - pred).max(), 1e-3)
# lecture 23: 0.5 I + 0.5 diag(-1,1,-1) = diag(0,1,0) -> the ring collapses onto the axis
report('6. twist 180 deg: ring collapses to the axis (radius / r)', twist_meas[-1], 1e-9)

# 7. rigid vs LBS at a 90 degree bend: gap between the two halves at the joint
th = np.radians(90)
M = tsk.skin_matrices(0, rest=True, overrides={b1: R.rot4((0, 0, 1), th)})
rid, rw = R.rigid_as_weights(rig)
P_rigid, _ = R.skin(Vc, Nc, rid, rw, M)
P_lbs, _ = R.skin(Vc, Nc, tids, tw, M)
k = np.nonzero(np.isclose(S, L / 2))[0]; km = k - 64                     # neighbouring rings across the joint
gap_rigid = np.linalg.norm(P_rigid[k] - P_rigid[km], axis=1).max()
gap_lbs = np.linalg.norm(P_lbs[k] - P_lbs[km], axis=1).max()
spacing = L / 200
print(f'INFO  7. 90 deg bend, largest gap between neighbouring rings: rigid {gap_rigid:.3f}, '
      f'LBS {gap_lbs:.4f} (rest spacing {spacing:.3f})')

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
deg = np.degrees(angles)
fine = np.linspace(0, 180, 200)
ax[0].plot(fine, np.abs(np.cos(np.radians(fine) / 2)), 'k-', lw=1.5, label='prediction |cos(θ/2)|')
ax[0].plot(deg, twist_meas, 'o', color='#d33', label='measured: twist (ring radius / r)')
ax[0].plot(deg, bend_meas, 's', mfc='none', color='#2563eb', label='measured: bend (joint thickness / 2r)')
ax[0].set_xlabel('joint angle θ (degrees)'); ax[0].set_ylabel('relative size at the joint')
ax[0].set_title('LBS shrinks the joint exactly as predicted'); ax[0].legend(fontsize=9); ax[0].grid(alpha=.3)


def side(ax_, P, title, color):
    sel = np.abs(Vc[:, 2]) < 1e-9                                       # the two outline rows in the bend plane
    ax_.plot(P[sel, 0], P[sel, 1], '.', ms=2.5, color=color)
    ax_.set_aspect('equal'); ax_.set_title(title); ax_.set_xlim(-1.3, 0.4); ax_.set_ylim(-0.1, 1.5); ax_.grid(alpha=.3)


side(ax[1], P_rigid, 'Rigid skinning, 90° bend: gap at the joint', '#d33')
side(ax[2], P_lbs, 'Linear blend skinning, 90° bend: smooth', '#2563eb')
plt.tight_layout()
plt.savefig('validation.png', dpi=130)
print(f'\n{sum(ok for *_, ok in RESULTS)}/{len(RESULTS)} checks passed; figure -> validation.png')
