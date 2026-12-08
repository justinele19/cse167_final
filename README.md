# Skinned snowman: CSE 167 final project starter

A snowman animated with **linear blend skinning** (lecture 23) and lit with the **HW2 Part 7 Phong** shader.

## Files

| File | What it does |
| --- | --- |
| `snowman_rig.py` | Builds everything: meshes, the 19-bone skeleton (bind matrices `B_j`), skin weights, the animation channels, and a NumPy reference `skin()`. Single source of truth. |
| `hw2_skin.slang` | HW2-style shaders: `vertex_main` (skinning + `VP`), `fragment_main` (HW2 Phong, two directional lights), and `skin_compute` (the same skinning as a compute kernel, used for testing). |
| `hw2_snowman.py` | Host code written like `hw2_6()`/`hw2_7()`: uploads the mesh once, then each frame poses the skeleton, uploads the skinning matrices and draws. |
| `validate.py` | Runs the correctness checks below and writes `validation.png`. |
| `capture.py` | Renders the WebGL demo in headless Chrome (stills, video, JS-vs-Python check). |
| `web/` | The live WebGL demo (`index.html` + `snowman.json`), with the same shader math ported to GLSL. |

## How the skinning works

* Rest (bind) pose: bone `j` has frame `B_j` (bone → world).
* Animated pose (forward kinematics): `G_j = G_parent · L_j · R_j(t)` with `L_j = B_parent⁻¹ · B_j`. Each `R_j(t)` is a product of `bias + amp · sin(freq · ω t + phase)` rotations, so the 8 s loop is seamless.
* Skinning matrix: `M_j = G_j · B_j⁻¹` (identity at rest).
* Linear blend skinning: `v' = Σ_k w_k M_k v`. Normals use the same blend, then get renormalized (bones are rigid, so the inverse-transpose equals the matrix itself).
* Weights: each chain vertex belongs to the bone whose segment contains it, and near each joint the two bones cross-fade with a smoothstep. This is the lecture's "assign the closest joint, then smooth" idea, done along the chain. The rigid comparison uses only the first step.

## Running it

```
pip install numpy slangpy matplotlib imageio playwright
python validate.py                   # 13 checks + validation.png
python hw2_snowman.py                # GPU render -> snowman.mp4 (needs a GPU; not run here)
```

`hw2_snowman.py` follows the slangpy calls from HW2 Part 6 but was **not run** (no GPU in the environment where this was built). If a field fails to bind, compare names with your `hw2_7()`. The shader's skinning code *was* tested through `skin_compute`.

## Validation results (from `validate.py`)

| # | Check | Result |
| --- | --- | --- |
| 1 | Weights ≥ 0 and sum to 1 | exact |
| 2 | Rest pose reproduces the mesh | max error 8e-16 |
| 3 | One bone rotated 60°: arm matches the Rodrigues formula; nothing else moves | max error 9e-16 |
| 4 | Slang `skin_compute` vs NumPy, 8 frames | max error 6e-7 (float32) |
| 5 | WebGL demo forward kinematics vs Python | max error 3e-15 |
| 6 | Twist / bend of a 2-bone cylinder: joint size vs `|cos(θ/2)|` | max error 4e-16; collapses to 0 at 180° (lecture's candy wrapper) |
| 7 | Rigid vs LBS at a 90° bend | rigid leaves a 0.29 gap at the joint; LBS stays connected (0.014 vs 0.010 ring spacing) |

## Known limitation (good for the report)

LBS averages matrices, and an average of rotations is not a rotation (lecture 23: `0.5·I + 0.5·diag(-1,1,-1) = diag(0,1,0)`). Twisting or bending a joint shrinks it by exactly `|cos(θ/2)|` (check 6). Dual quaternion skinning fixes this. Mention it as future work.
