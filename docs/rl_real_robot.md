# Deploying the v4 policy on the course Franka

Branch: `codex/real-robot-rl-deployment`, based on `phase1-real-robot`.
Checkpoint: `artifacts/insertion_v4/best_model.zip`.

The runner uses the trained actor, its 30 × 42 observation history, the training
reference, and bounded position residuals (±1 mm XY / ±0.5 mm Z, 5 mm/s slew).
It reuses the working FrankaPy Cartesian pose/impedance message transport.
The earlier scripted controller remains available through `scripts/insert_live.py`.

The RL runner deliberately keeps the training reference: the hardware script's
10–35 mm preload, integral correction, spiral retries, wiggle, and shallow-stall
completion were absent during training. Combining those behaviors with v4 would
change the policy's inputs and operating conditions. The robot impedance backend
still differs from the simulation's joint torque controller, damping and nullspace
controller. Hardware success is unvalidated; matching observations is not a
sim-to-real performance result.

## Software setup

On the development machine, using the training environment:

```bash
.venv/bin/python scripts/real/export_rl_actor.py
.venv/bin/python -m pytest tests/test_rl_deployment.py tests/test_insertion.py tests/test_real_spiral.py -q
```

Export writes `runs/real/rl_export/actor.pt`, a hash manifest and 64 SB3 parity
examples. Copy all three alongside the repository. The robot needs NumPy,
SciPy, PyYAML, PyTorch, ROS and FrankaPy. It does **not** need SB3, Gymnasium or
MuJoCo for this runner. The small kinematic adapter reads the training robot XML;
its position, rotation and Jacobian are checked independently against MuJoCo.

The lab PC is `student@172.26.63.122` (`iam-bruno`). Code is staged separately at:
`~/16662_RobotAutonomy/src/devel_packages/kilo_rl_deploy`.
Inside `frankapy_docker`, that path is
`/home/ros_ws/src/devel_packages/kilo_rl_deploy`.
Do not use the previous arm's hard-coded `iam-sneezy` startup wrappers on this PC.
The user has already started ROS and the Control PC services.

## No-motion checks

Run on the User PC:

```bash
docker exec -it frankapy_docker bash
source /opt/ros/noetic/setup.bash
source /home/ros_ws/devel/setup.bash
cd /home/ros_ws/src/devel_packages/kilo_rl_deploy
python3 scripts/real/rl_insert.py
python3 scripts/real/rl_insert.py --shadow --seconds 5
```

Both modes only subscribe to robot state; they never instantiate an arm client
or publish motion commands. They verify the exported actor against the saved SB3
examples. Shadow additionally exercises observations and inference with live
sensors. Without calibration its hole reference is synthetic at the current pose
and torque sign is provisionally +1; this is logged and is **not** a control trial.
Home passes the orientation check on iam-bruno, but is far above the box;
execution is refused there until the insertion hover is prepared.

On iam-bruno, the actor loaded in Python 3.8 / Torch 2.4.1; maximum action
difference from the original SB3 examples was 2.38e-7. A five-second shadow run
completed with the peg gripped. ROS publishes at about 100 Hz and sometimes
repeats a robot timestamp. The runner keeps one subscription and waits for the
next timestamp within its deadline instead of treating each repeated publication
as a new control observation.

The existing localization code also needs MuJoCo. This was installed separately
under `.robot-deps` on the lab PC (resolver selected MuJoCo 3.2.3 for Python 3.8),
without changing the container's installed packages. To use it while preserving
the ROS package paths:

```bash
export PYTHONPATH="$PWD/.robot-deps:$PWD:$PYTHONPATH"
python3 scripts/localize_live.py --table-z 0.0072             # dry run
python3 scripts/localize_live.py --table-z 0.0072 --execute --no-live
```

The second command moves the arm and probes the box; only run it with the peg
gripped, the workspace clear and someone at the e-stop. The confirmed previous-
arm top-height setting is 0.0072 + 0.0508 = 0.0580 m. Localization logs also record
a measured surface reference if the hole-search stage reaches it.

## Prepare the first physical trial

Grip the peg reproducibly by its square top. Confirm the peg is secure and the
small insertion region is clear. Use the lab's existing guide/grasp procedure;
this runner never opens/closes the gripper or approaches the box automatically.

Copy `configs/rl_calibration.example.json` into a session file under `runs/real/`
and replace every null with measurements for this setup:

| Field | Meaning |
| --- | --- |
| `hole_xy` | Hole estimate [x, y], meters in the robot base frame, from Phase 1 or measurement |
| `top_z` | Box top in that same frame; table height plus 0.0508 m |
| `tau_sign` | +1 or -1, verified so joint-torque-derived external force is force **on** the peg |
| `tip_offset_ee` | Calibrated peg-tip xyz in FrankaPy's reported EE frame; the old nominal axial extension was 0.047625 m |
| `peg_grasp_verified` | Set true after checking the grasp |
| `workspace_verified` | Set true after checking clearance around the insertion region |

Box geometry and its CAD hole offset stay fixed. Absolute box position/yaw and
table height still depend on placement and the robot base frame. The existing
simulation table height is 0.0001 m; the previous robot calibration was 0.0072 m.
These are different by 7.1 mm. Do not copy an old arm's coordinates without checking.
For a localized box center and yaw, the hole offset is [0.00262, 0.00302] m in
the box frame. A fit modulo 180° leaves two candidates; resolve that ambiguity
before this single-attempt runner. It does not guess between candidates.

To check torque sign, compare change in `joint_torque_wrench` from the no-motion
check against a known externally applied load direction under the lab procedure.
The old scripted runner reversed the Cartesian wrench sign; that does not by
itself prove the correct sign for `tau_ext_hat_filtered` on this arm. The actor
gets signed raw external torques; only the reference's contact trigger is zeroed
at the free-space hover. The low training touch threshold (0.15 N) needs hardware
evaluation before longer runs.

Manually prepare a stationary hover: nominal peg tip at the estimate XY, 3 mm
above the top, with policy TCP rotation close to identity. Check mode prints the
nominal tip and orientation error. Execution requires ≤2 mm XY/height error and
≤0.1 rad orientation error. It also compares calibrated EE-to-tip position to
training FK (≤2 mm). Keep the e-stop accessible and the workspace clear.

```bash
python3 scripts/real/rl_insert.py --shadow --seconds 5 --calibration runs/real/session-calibration.json
python3 scripts/real/rl_insert.py --execute --seconds 5 --residual-scale 0.25 --calibration runs/real/session-calibration.json
```

The execute command prints the trial and requires typing `RUN`. A five-second
trial is an initial tracking/contact check, not a full insertion evaluation.
For subsequent matched experiments, scale 0 uses the training reference alone;
scale 1 uses full v4 residuals. Prepare the same hover again before each trial.
Increase duration up to 60 seconds only after inspecting the initial trial.

## Stops and records

Stops include stale/repeated feedback, controller errors, >60 ms loop or feedback
gaps, early skill termination, >20 N residual force norm, >5 Nm residual torque
norm, >15 mm XY excursion, >12 mm tracking error, >0.15 rad orientation error,
excess depth, and the requested time limit. FrankaPy virtual walls and raw wrench
contact thresholds remain enabled. These are stop criteria, not guarantees on
peak contact load. A killed or hung Python process cannot run its cleanup; the
controller's finite skill duration/contact stop and physical e-stop remain needed.

At the depth threshold the result is `depth_reached_verify_seating`, not ground-
truth success. Real hole alignment and physical seating are not observable from
insertion travel alone. Every exit stops the owned skill. There is no automatic
retraction, retry, release or home move after a fault or apparent success.

Each run saves `result.json` and `trace.jsonl` under `runs/real/<stamp>-rl`, including
model hashes, calibration, joint signals, actions, target/correction, reference
phase, forces and stop reason. Runtime exports and logs are intentionally ignored
by Git; regenerate/copy the export when deploying a fresh clone.
