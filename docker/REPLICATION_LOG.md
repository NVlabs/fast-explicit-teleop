---
venue: IROS
year: 2024
repo: NVlabs__fast-explicit-teleop
url: https://github.com/NVlabs/fast-explicit-teleop
commit: bf10a4c
paper: Fast Explicit-Input Assistance for Teleoperation in Clutter
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/demo.py, docker/demo/world.py, docker/demo/isaac_stubs.py, docker/demo/centring.py
base_image: python:3.9-slim-bookworm
gpu_required: optional
data: synthetic (the study's block scatterings regenerated from the seeds in the code, dropped with MuJoCo instead of PhysX)
demo: "the authors' unmodified suggestion code (explicit grasps and placements, implicit goal inference, Warp collision filter) without Isaac Sim, on three 36-block layouts, plus the timing of Fig. 7"
run_command: docker build -t fast-explicit-teleop:demo . && docker run --rm --gpus all fast-explicit-teleop:demo
result: partial
result_detail: "Demo prints FAIL. Fig. 7 trend reproduced: 7125 candidates filtered in 81-87 ms on the CPU (paper 58) and 3.0-3.2 ms on an RTX 3090 (paper 4.5, RTX 3060 Ti); explicit grasps 147/147 collision-free and on the block pointed at, but offered for only 49 % of the poses (own criterion 50 %); placements 166/173 collision-free; implicit goal equals eq. 3 in 300/300; GPU slower than CPU at 12 candidates in 1 of 2 GPU runs. User study, robot control and Isaac Sim interface not run"
fixes: "stand-ins for omni.*, carb and the SpaceMouse driver; NVIDIA's df.py taken from the public Isaac Sim source; ray cast and block settling without PhysX; warp-lang 0.6.1 and usd-core 22.11 pinned; Debian bookworm because bullseye packages return 404"
image_size: 1.28 GB
build_minutes: 2
work_minutes: 20
date: "2026-12-22"
---

## Summary

The repository is an Isaac Sim 2022.2.1 extension driven by a SpaceMouse, and the paper's main result
is a user study with 20 people. Isaac Sim was not installed, because it requires accepting NVIDIA's
licence. The assistance algorithm itself, however, is NumPy, trimesh, USD and NVIDIA Warp, and it
runs unmodified once the simulator's modules are replaced by small stand-ins.

What was checked: the time of the collision filter against Fig. 7, and whether the explicit and
implicit suggestions do what the paper describes on the study's block layouts. The CPU and GPU times
at 7125 candidates are within a factor 2 of the paper's. Every explicit grasp was free of collisions
and on the block pointed at. The demo still ends with `FAIL`: a suggestion was offered for 49 % of the
scripted poses and the criterion written beforehand asked for 50 %. That threshold is ours, not the
paper's. None of the user-study results (Tables I-IV, Figs. 4, 5, 8) could be checked.

## Repository

- `suggestions.py`, `proposals.py`, `check_collision.py`, `transforms.py`, `behavior/scene.py`,
  `behavior/select.py` (all in `srl/teleop/assistance`): the algorithm. **Run unmodified.**
- `behavior/control.py`, `behavior/display.py`, `behavior/network.py`, `ui.py`, `motion_commander.py`:
  imported; only `build_suggestion_selection_behavior` is called.
- `assistance.py`, `camera_franka.py`, `tasks/`, `srl/teleop/analysis/`: need Isaac Sim; not run.
- No recorded demonstrations, study data or statistics scripts. `data/experiment_layout.json` is the
  window layout of the user interface, not a block layout.
- One branch (`main`), one commit, no issues, no pull requests, no releases.
- The README asks for OpenSCAD for trimesh booleans; the Python code contains no boolean operation.

## Steps

1. Read the code, the paper (arXiv v3) and the page image of Fig. 7. The points of Fig. 7 were decoded
   from the vector drawing in the PDF, so they are more exact than reading the plot by eye.
2. Wrote the pass criterion before the first run and did not change it:
   - A1 CPU time at 7125 candidates within a factor 2 of 58.3 ms; A2 GPU time at most 9.0 ms;
     A3 CPU/GPU ratio at least 5; A4 GPU slower than CPU at 12 candidates
   - B1 at least 95 % of the offered explicit grasps free of collisions deeper than 0.5 mm, by an
     independent box/box test; B2 at least 90 % on the block pointed at; B3 offered for at least 50 %
     of the poses
   - C the implicit goal equals an independent implementation of eq. 3 (with the code's cost) always
   - D at least 95 % of the offered placements free of collisions deeper than 0.5 mm
3. Wrote the stand-ins (`docker/demo/isaac_stubs.py`):

   | Isaac Sim part | Replaced by |
   | --- | --- |
   | `omni.*`, `carb`, `srl.spacemouse` | empty placeholders |
   | prim helpers (`get_prim_type_name`, ...) | the same three queries on a real USD stage |
   | Cortex decision framework | NVIDIA's `df.py` (Apache-2.0) from the public IsaacSim repository, tag v5.0.0 |
   | PhysX ray cast | exact ray/box intersection |
   | PhysX settling of the blocks | MuJoCo, 6 s |
   | `DynamicCuboid`, robot, commander | small classes that return poses; no robot kinematics |
   | package `__init__.py` | skipped, because it starts the extension's windows |

   The gripper boxes are those of `camera_franka.py:135-148`. The end-effector frame (`right_gripper`,
   0.1 m from the hand) comes from `lula_franka_gen.urdf` of IsaacSim v5.0.0; the 2022.2.1 file was not
   available to compare.
4. First build failed: security packages of Debian bullseye return 404. Changed to bookworm.
5. First run (CPU): FAIL on B3 (49 %) and D (38 %). D was an error in our script: it moved the
   held block but did not call the scene monitors at every step, as `assistance.py:103-121` does, so the
   code worked with an old pose of the held block. After calling them, D gives 96 %. B3 stayed at 49 %.
   Neither the poses nor the criterion were changed.
6. Two CPU runs (runs 2 and 5) and two GPU runs (runs 3 and 4) of the corrected demo. The suggestions
   are identical in all four; only the times differ.

The containers were limited to 2 CPU cores on a machine shared with other jobs, so the CPU times are
indicative.

## Result

Fig. 7, median over 20 anchors, ms. Paper: Ryzen 9 5900X and RTX 3060 Ti. Ours: i7-11700KF and RTX 3090.

| Candidates | CPU paper | CPU ours (runs 2, 3, 4, 5) | GPU paper | GPU ours (runs 3, 4) |
| ---: | ---: | --- | ---: | --- |
| 1 | 0.67 | 0.22, 0.22, 0.52, 0.39 | 1.12 | 0.69, 0.35 |
| 12 | 0.69 | 0.38, 0.42, 1.08, 0.63 | 2.61 | 0.48, 0.41 |
| 50 | 0.94 | 0.81, 0.90, 0.91, 0.96 | 4.02 | 0.43, 0.45 |
| 250 | 2.11 | 3.58, 3.43, 3.52, 3.60 | 3.61 | 0.49, 0.52 |
| 750 | 8.49 | 9.26, 8.96, 8.76, 9.36 | 2.42 | 0.67, 0.98 |
| 2500 | 14.78 | 29.13, 29.59, 30.89, 30.76 | 3.43 | 1.40, 1.32 |
| 7125 | 58.3 | 85.25, 81.35, 86.64, 83.96 | 4.51 | 2.97, 3.22 |
| 12000 | - | 146.85, 143.14, 142.05, 148.36 | 6.67 | 5.07, 4.97 |

The scene, the poses and the exact function timed in Fig. 7 are not described; we timed
`WarpGeometeryScene.query` with the gripper against the 36-block scene. The CPU time depends strongly on
the place pointed at (23-117 ms at 7125).

Suggestions, 100 scripted poses per layout (identical in all four runs):

| | Layout 0 | Layout 1 | Layout 2 |
| --- | ---: | ---: | ---: |
| Explicit grasp offered | 41 | 61 | 45 |
| ... collision-free / on the block pointed at | 41 / 41 | 61 / 61 | 45 / 45 |
| ... snapped to an axis-aligned grasp | 0 | 8 | 5 |
| Implicit goal offered / equal to eq. 3 | 100 / 100 | 100 / 100 | 100 / 100 |
| ... on the block pointed at | 7 | 25 | 17 |
| Placement offered / collision-free | 71 / 68 | 38 / 38 | 64 / 60 |

The whole explicit selection step took a median of about 5 ms on the GPU (at most 13 ms in run 3) and
77-85 ms on the CPU (run 2). For comparison, the paper's simulation ran at about 38 frames per second (26 ms).

End of run 3 (GPU):

```
[demo] ok   A1 CPU time at 7125 within a factor 2 of 58.3 ms
[demo] ok   A2 GPU time at 7125 at most 9.0 ms
[demo] ok   A3 CPU/GPU ratio at 7125 at least 5
[demo] ok   A4 GPU slower than CPU at 12
[demo] ok   B1 explicit grasps collision-free 100.0 % (>= 95)
[demo] ok   B2 explicit grasps on the block pointed at 100.0 % (>= 90)
[demo] FAIL B3 explicit grasps offered 49.0 % (>= 50)
[demo] ok   C implicit goal equals eq. 3 in 300/300
[demo] ok   D placements collision-free 96.0 % (>= 95)
[demo] RESULT: FAIL
```

In run 4, A4 also failed (GPU 0.41 ms, CPU 1.08 ms at 12 candidates).

### Differences between the code and the paper

1. **Centring of the grasp** (`select.py:576`). The line computes `(.04 - c1) - (.04 - c0) / 2`; only the
   second term is halved. The block's offset between the fingers is `((.04 - c1) - (.04 - c0)) / 2`. As
   published, the block is off-centre by a median of 6.5 mm (mean 7.2) over 144 suggestions; with the
   brackets the median is 0.00 mm (mean 3.0). Reproduce with `docker/demo/centring.py`.
2. **Cost of the implicit condition** (`select.py:458`). The paper sets C_G = d², and the comment says
   "squared", but only the rotation term is; the translation is not. With C_G = d² the chosen goal is different in 22
   of our 300 poses (8, 13 and 1 per layout; a second implementation gives the same counts).
3. **Number of candidates.** The code generates 15 x 19 x 13 x 2 = 7410 poses per anchor, 6422 of them
   different; the paper says 7125.
4. **Sampling region.** The code's disc has a diameter of 15 mm and two layers 7.5 mm apart; the paper says a
   "2cm diameter, 1cm thick disc".
5. **Placement check** (`select.py:377`). The block is lifted 5 mm before the collision test, so an offered
   placement can overlap the scene by a few millimetres (at most 3.4 mm here, 7 of 173 above 0.5 mm).
6. `scene.py:194` takes `arccos` of values slightly outside [-1, 1]. The result is NaN, and such a face
   counts as valid even when it points down. We saw the warning, but no wrong suggestion caused by it.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NVlabs__fast-explicit-teleop.git
cd NVlabs__fast-explicit-teleop
docker build -t fast-explicit-teleop:demo .
# CPU only (about 1 minute); the exit code is 1 because the demo ends with FAIL
docker run --rm fast-explicit-teleop:demo
# with the GPU column of Fig. 7
docker run --rm --gpus all fast-explicit-teleop:demo
# the centring step
docker run --rm fast-explicit-teleop:demo python /opt/demo/centring.py
```

## Limitations / notes

- Not run: Isaac Sim, the robot and its RMPflow controller, the camera views, the SpaceMouse, the ghosts,
  the approach motion after accepting a suggestion, and the user study.
- The block layouts use the study's sizes, seeds and start poses, but another physics engine, so they are
  not the study's layouts. In layout 2 one velocity component was still 5.7 (m/s or rad/s) after 6 s; the poses
  were frozen there.
- The scripted poses (12-25 cm away, up to 30 degrees from vertical, random roll) are ours. About half get no
  suggestion: the code rejects side grasps below 30 cm, and the gripper often does not fit between
  neighbouring blocks. Per layout, 28 to 40 of 100 poses pointed at a top face without success.
  We did not measure how each cause contributes.
- "On the block pointed at" is our measure. It is low for the implicit condition partly because only 8 to 19
  axis-aligned grasps were valid per layout. It says nothing about how people experience the interface.
- `warp-lang` 0.6.1 is under NVIDIA's source code licence (NVSCL), without any click-through. The version
  bundled with Isaac Sim 2022.2.1 was not checked.

## Reviewer note (2026-12-22)

- Result `partial` confirmed. The authors' suggestion code runs unmodified and the times of Fig. 7 are of the same size as in the paper, but the main result of the paper is the user study, which cannot be repeated from the repository. Robot control and the interface need Isaac Sim, whose licence was not accepted.
- The FAIL of B3 (49 % against 50 %) refers to a threshold of our own for poses of our own, so it says nothing against the paper. It is kept because the criterion is not changed after a run.
- Checked: the pass criterion was written before the first build and run; the verdicts of the five runs; and in the source the centring line (`select.py:576`: as written it differs from `((.04 - c1) - (.04 - c0)) / 2` by `(.04 - c1) / 2`), the translation cost that is not squared (`select.py:458`) and the 5 mm lift before the placement check (`select.py:377`).
