# Skinned snowman: CSE 167 final project starter

A snowman animated with **linear blend skinning** (lecture 23) and lit with the **HW2 Part 7 Phong** shader.

## Files

| File | What it does |
| --- | --- |
| `snowman_rig.py` | Builds everything: meshes, the 19-bone skeleton (bind matrices `B_j`), skin weights, the animation channels, and a NumPy reference `skin()`. Single source of truth. |
| `hw2_skin.slang` | All compute kernels: `skin_compute` (linear blend skinning, also tested by `validate.py`), then the HW2 Part 5 rasterizer (`project_vertices`, `clear_buffers`, `rasterize_depth`, `rasterize_id`) `shade` (HW2 Part 7 Phong, two directional lights, fog) and `snow` (2,500 falling snowflakes, drawn as soft dots and hidden behind the snowman using the depth buffer). |
| `hw2_snowman.py` | Host code written like `hw2_5()`: uploads the mesh once, then each frame poses the skeleton, uploads the skinning matrices and runs the six kernels. |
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
python hw2_snowman.py                # GPU render -> snowman.mp4 + frame_000.png (~10 s on an M2)
```

On macOS, run these first in the same terminal (Vulkan through MoltenVK):

```
export DYLD_LIBRARY_PATH=/opt/homebrew/lib
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
```

Why compute instead of the hardware pipeline (HW2 Part 6/7): slangpy 0.42's Vulkan backend segfaults inside `cmdBeginRenderPass` on MoltenVK, even for an empty render pass, and the Metal backend needs Xcode's shader compiler. Compute kernels work on both, so the snowman uses the HW2 Part 5 software rasterizer. Triangles with a vertex behind the near plane are dropped (that rasterizer has no clipping); only ground triangles at the camera's feet are affected, and they are out of view.

## Validation results (from `validate.py`)

| # | Check | Result |
| --- | --- | --- |
| 1 | Weights ≥ 0 and sum to 1 | exact |
| 2 | Rest pose reproduces the mesh | max error 8e-16 |
| 3 | One bone rotated 60°: arm matches the Rodrigues formula; nothing else moves | max error 9e-16 |
| 4 | Slang `skin_compute` (on the GPU, Vulkan) vs NumPy, 8 frames | max error 5e-7 (float32) |
| 5 | WebGL demo forward kinematics vs Python | max error 3e-15 |
| 6 | Twist / bend of a 2-bone cylinder: joint size vs `|cos(θ/2)|` | max error 4e-16; collapses to 0 at 180° (lecture's candy wrapper) |
| 7 | Rigid vs LBS at a 90° bend | rigid leaves a 0.29 gap at the joint; LBS stays connected (0.014 vs 0.010 ring spacing) |

## Known limitation (good for the report)

LBS averages matrices, and an average of rotations is not a rotation (lecture 23: `0.5·I + 0.5·diag(-1,1,-1) = diag(0,1,0)`). Twisting or bending a joint shrinks it by exactly `|cos(θ/2)|` (check 6). Dual quaternion skinning fixes this. Mention it as future work.
