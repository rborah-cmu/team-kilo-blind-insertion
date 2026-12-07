"""End-to-end Phase 1 localization + v4 RL residual insertion on the real Franka.

Keeps Phase 1 localization identical to ``phase1-real-robot`` (snake sweep + 4 side
contacts + CAD hole offset candidates, or ``--from-run`` to reuse a localization run).
Once localized, optionally measures the exact plate top height ``top_z`` with one
guarded vertical press (which also empirically verifies ``tau_sign``), moves to the
training-aligned hover pose (``R_tcp = I``, 3 mm above ``top_z`` at the hole estimate),
and hands closed-loop control over to the trained v4 RL residual policy.

Usage inside frankapy_docker (with PYTHONPATH="$PWD/.robot-deps:$PWD:$PYTHONPATH"):
  # Dry run (no motion):
  python3 scripts/rl_insert_live.py --from-run runs/real/<stamp>-localize --table-z 0.0072

  # Full localization + RL insertion (moves robot, prompts RUN):
  python3 scripts/rl_insert_live.py --localize --table-z 0.0072 --execute

  # Reuse a localization run + RL insertion:
  python3 scripts/rl_insert_live.py --from-run runs/real/<stamp>-localize --table-z 0.0072 --execute
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kilo.config import load_config  # noqa: E402
from kilo.insertion.deployment import (  # noqa: E402
    PolicyKinematics,
    ResidualController,
    TorchScriptActor,
    finite,
)
from kilo.localization.common import (  # noqa: E402
    PROBE_LOOKAHEAD,
    SEARCH_SPACE_CORNERS,
    SNAKE_SPACING,
    TABLETOP_HEIGHT,
    TRAVEL_SPEED,
)
from scripts.insert_live import cad_candidates, estimate_from_run, home_arm  # noqa: E402
from scripts.real.rl_insert import FeedbackBuffer, validate_state  # noqa: E402


NOMINAL_TIP_OFFSET_EE = np.array([0.0, 0.0, 0.047625], dtype=float)
MAX_POS_STIFFNESS = 3000.0
MAX_ROT_STIFFNESS = 300.0


def verify_exported_actor(actor_path: Path, config_path: Path):
    """Verify actor/config SHA-256 hashes against manifest and SB3 parity <= 2e-5."""
    manifest = json.loads(actor_path.with_suffix(".json").read_text(encoding="utf-8"))
    for path, key in [(actor_path, "actor_sha256"), (config_path, "config_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Export manifest hash mismatch: {path}")
    actor = TorchScriptActor(actor_path)
    parity = np.load(actor_path.with_suffix(".parity.npz"), allow_pickle=False)
    errors = [float(np.max(np.abs(actor(h) - a))) for h, a in zip(parity["history"], parity["action"])]
    max_err = max(errors)
    if max_err > 2e-5:
        raise ValueError(f"Exported actor differs from original checkpoint (max err {max_err:.2e})")
    return actor, manifest, max_err


def build_rl_runtime_config(base_cfg: dict, args) -> dict:
    """Apply optional hardware controller overrides while enforcing Franka gain limits."""
    cfg = copy.deepcopy(base_cfg)
    ins = cfg["insertion"]
    if not args.sim_gains:
        if args.rot_stiffness is not None:
            ins["rotation_stiffness"] = [float(v) for v in args.rot_stiffness]
        if args.search_z_lead is not None:
            ins["search_z_lead"] = float(args.search_z_lead)
        if args.insert_z_lead is not None:
            ins["insert_z_lead"] = float(args.insert_z_lead)
        if args.touch_force is not None:
            ins["touch_force"] = float(args.touch_force)
        if args.search_xy_stiffness is not None:
            ins["search_xy_stiffness"] = float(args.search_xy_stiffness)
        if args.insert_xy_stiffness is not None:
            ins["insert_xy_stiffness"] = float(args.insert_xy_stiffness)
        if args.z_stiffness is not None:
            ins["z_stiffness"] = float(args.z_stiffness)
        if args.tracking_tolerance is not None:
            ins["tracking_tolerance"] = float(args.tracking_tolerance)
        if args.capture_depth is not None:
            ins["capture_depth"] = float(args.capture_depth)
        if args.spiral_max_radius is not None:
            ins["spiral_max_radius"] = float(args.spiral_max_radius)
        if args.success_depth is not None:
            ins["success_depth"] = float(args.success_depth)

    # Hard Franka safety caps (lab instructions: pos <= 3000, rot <= 300).
    for key in ("search_xy_stiffness", "insert_xy_stiffness", "z_stiffness"):
        if not (0.0 < float(ins[key]) <= MAX_POS_STIFFNESS):
            raise ValueError(f"{key}={ins[key]} exceeds safe range (0, {MAX_POS_STIFFNESS}]")
    if len(ins["rotation_stiffness"]) != 3 or any(
        not (0.0 < float(v) <= MAX_ROT_STIFFNESS) for v in ins["rotation_stiffness"]
    ):
        raise ValueError(f"rotation_stiffness={ins['rotation_stiffness']} exceeds safe range (0, {MAX_ROT_STIFFNESS}]")
    return cfg


def validate_rl_command(tip, rotation, target, force, hole, top, cfg, lead):
    """Safety checks every 50 Hz RL tick (mirrors rl_insert + frankapy_insertion lead allowance)."""
    max_excursion = max(0.015, float(cfg["insertion"]["spiral_max_radius"]) + 0.008)
    if np.linalg.norm(force[:3]) > 20.0 or np.linalg.norm(force[3:]) > 5.0:
        raise RuntimeError(f"External wrench limit exceeded: force={np.round(force, 2).tolist()}")
    if np.linalg.norm(tip[:2] - hole) > max_excursion or np.linalg.norm(target[:2] - hole) > max_excursion:
        raise RuntimeError(
            f"Left the {max_excursion*1000:.0f} mm insertion search region "
            f"(tip={np.round(tip[:2], 4).tolist()}, hole={np.round(hole, 4).tolist()})"
        )
    xy_err = float(np.linalg.norm(target[:2] - tip[:2]))
    z_lag = float(tip[2] - target[2])
    rot_err = float(Rotation.from_matrix(rotation).magnitude())
    if xy_err > 0.012 or z_lag > lead + 0.012 or target[2] - tip[2] > 0.012 or rot_err > 0.15:
        raise RuntimeError(
            f"Tracking/orientation limit exceeded (xy={xy_err*1000:.1f} mm, z_lag={z_lag*1000:.1f} mm, "
            f"lead={lead*1000:.1f} mm, rot={rot_err:.3f} rad)"
        )
    if tip[2] < top - cfg["peg"]["shaft_length"] - 0.003:
        raise RuntimeError("Exceeded calibrated insertion depth")


def choose_surface_ref_xy(center, yaw_deg, half_sizes=None):
    """Pick a safe plate-top reference point on the estimated long axis, away from hole and walls."""
    yaw = np.radians(yaw_deg)
    long_axis = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
    ws_center = SEARCH_SPACE_CORNERS.mean(axis=0)
    # Use half the estimated box half-length (never hardcoded box.size); fallback 30 mm.
    offset = float(half_sizes[1]) * 0.5 if half_sizes is not None else 0.030
    opts = [
        np.asarray(center, float) + offset * long_axis,
        np.asarray(center, float) - offset * long_axis,
    ]
    return min(opts, key=lambda p: float(np.linalg.norm(p - ws_center)))


def measure_surface_and_check_tau(robot, feedback, kin, center, yaw_deg, half_sizes, table_z, tau_sign):
    """Do ONE guarded vertical press from travel_z to measure unknown box top_z and verify tau_sign."""
    from kilo.robot.frankapy_insertion import move_keep_wrist

    ref_xy = choose_surface_ref_xy(center, yaw_deg, half_sizes)
    floor_z = float(table_z) + 0.015
    print(
        f"Measuring unknown box top_z at {np.round(ref_xy, 4).tolist()} "
        f"(guarded descent from travel_z={robot.travel_z:.4f} m toward floor {floor_z:.4f} m)...",
        flush=True,
    )
    move_keep_wrist(robot, robot.travel_z, vertical=True)
    move_keep_wrist(robot, np.r_[ref_xy, robot.travel_z])

    # Record free-air state above the plate.
    rest_state = feedback.read(timeout=2.0)
    validate_state(rest_state)
    _, _, _, jac_rest = kin.read(rest_state.q, rest_state.dq)
    tau_rest = finite(rest_state.tau_ext_hat_filtered, 7)
    wrench_rest = finite(rest_state.O_F_ext_hat_K, 6)

    # Guarded vertical descent from travel_z down to floor_z (stops on 5 N contact at any box height).
    contact = robot._move(
        floor_z,
        detect_contact=True,
        vertical=True,
        vertical_contact=True,
        position_eps=1e-6,
    )
    if contact is None:
        move_keep_wrist(robot, robot.travel_z, vertical=True)
        raise RuntimeError(
            f"Surface reference press at {np.round(ref_xy, 4).tolist()} did not contact the box down to {floor_z:.4f} m"
        )
    tip_contact, force_contact = contact

    # Also inspect raw RobotState at contact / settling to verify tau_sign consistency.
    # Note: _move already stopped the skill; check tau_sign against O_F_ext_hat_K sign directly
    # using the contact force captured by FrankaLocalizer (which is F_on_peg = force_zero - O_F).
    # And check instantaneous relation between J^{+T} tau_ext and O_F_ext_hat_K at rest:
    jt_wrench_rest = np.linalg.lstsq(jac_rest.T, tau_rest, rcond=None)[0]
    wrench_tau_dot = float(np.dot(jt_wrench_rest[:3], wrench_rest[:3]))
    print(
        f"Measured plate top_z = {tip_contact[2]:.4f} m "
        f"(contact force_on_peg={np.round(force_contact, 2).tolist()} N, "
        f"J^+T tau_rest={np.round(jt_wrench_rest[:3], 2).tolist()}, "
        f"O_F_rest={np.round(wrench_rest[:3], 2).tolist()})",
        flush=True,
    )
    if float(force_contact[2]) <= 0.0:
        move_keep_wrist(robot, robot.travel_z, vertical=True)
        raise RuntimeError(f"Expected upward (+Z) contact force on plate press, got {force_contact[2]:.2f} N")
    # Since O_F_ext_hat_K is opposite to F_on_peg (force_contact = force_zero - O_F > 0),
    # J^+T (tau_sign * tau_ext) matches F_on_peg when J^+T tau_ext aligns with +O_F_ext_hat_K and tau_sign == -1.
    if wrench_tau_dot > 0.5 and tau_sign != -1:
        move_keep_wrist(robot, robot.travel_z, vertical=True)
        raise RuntimeError(
            f"tau_sign={tau_sign} disagrees with measured J^+T tau_ext vs O_F_ext_hat_K (dot={wrench_tau_dot:.2f}); "
            "expected tau_sign=-1"
        )

    move_keep_wrist(robot, robot.travel_z, vertical=True)
    return float(tip_contact[2]), dict(
        ref_xy=ref_xy.tolist(),
        tip_contact=tip_contact.tolist(),
        force_on_peg=force_contact.tolist(),
        jt_wrench_rest=jt_wrench_rest[:3].tolist(),
        O_F_rest=wrench_rest[:3].tolist(),
    )


def approach_training_hover(robot, hole_xy, hover_z, top_z):
    """Move smoothly to [hole_xy, hover_z] with exact training orientation R_tcp = I and HOME-like posture."""
    from kilo.robot.frankapy_insertion import move_keep_wrist
    from kilo.robot.frankapy_localization import (
        FORCE_LIMIT,
        IK_POSITION_TOLERANCE,
        IK_ROTATION_TOLERANCE,
        JOINT_PEAK_ACCEL,
        JOINT_PEAK_SPEED,
        MIN_MOVE_SECONDS,
        TOOL_Z_PEAK_SPEED,
    )
    from kilo.sim.control import HOME_QPOS, solve_ik

    hole_xy = np.asarray(hole_xy, float)
    thresholds = (np.abs(robot.force_zero) + FORCE_LIMIT).tolist() + [10.0] * 3

    # 1. Lift to travel height and traverse above the hole estimate (fixed current wrist).
    move_keep_wrist(robot, robot.travel_z, vertical=True)
    move_keep_wrist(robot, np.r_[hole_xy, robot.travel_z])

    # 2. At safe travel height (~5 cm above box), rotate to exact training orientation R_tcp = I
    #    seeded from HOME_QPOS so the 7-DOF joint posture matches PegInsertionEnv.reset().
    high_target = np.r_[hole_xy, robot.travel_z]
    q_high, _ = solve_ik(robot.model, "peg_tip", high_target, target_mat=np.eye(3), q0=HOME_QPOS)
    high_tip, high_rot = robot._pose(q_high)
    pos_err = float(np.linalg.norm(high_tip - high_target))
    rot_err = float(Rotation.from_matrix(high_rot).magnitude())
    if pos_err > IK_POSITION_TOLERANCE or rot_err > IK_ROTATION_TOLERANCE:
        raise RuntimeError(
            f"Training-orientation IK failed at travel pose {high_target.tolist()} "
            f"(pos_err={pos_err*1000:.2f} mm, rot_err={rot_err:.4f} rad)"
        )

    q_curr = robot._read_joints()
    # Verify straight joint interpolation keeps peg tip well above the box top.
    for alpha in np.linspace(0.0, 1.0, 21):
        interp_tip, _ = robot._pose((1.0 - alpha) * q_curr + alpha * q_high)
        if interp_tip[2] < top_z + 0.025:
            raise RuntimeError(
                f"Joint wrist-alignment path dips too close to box (z={interp_tip[2]:.4f} m, top={top_z:.4f} m)"
            )

    deltas = np.abs(q_high - q_curr)
    max_delta = float(np.max(deltas))
    if max_delta > 0.002:
        for attempt in range(3):
            q_curr = robot._read_joints()
            deltas = np.abs(q_high - q_curr)
            max_delta = float(np.max(deltas))
            if max_delta <= 0.002:
                joints = q_curr
                break
            joint_speed_time = 1.875 * max(
                float(np.max(deltas[:-1])) / JOINT_PEAK_SPEED,
                float(deltas[-1]) / TOOL_Z_PEAK_SPEED,
            )
            duration = max(
                MIN_MOVE_SECONDS,
                joint_speed_time,
                float(np.sqrt(5.774 * max_delta / JOINT_PEAK_ACCEL)),
            )
            print(
                f"Aligning wrist to training orientation R_tcp=I at travel_z={robot.travel_z:.4f} m "
                f"(max dq={np.degrees(max_delta):.1f} deg, {duration:.1f} s)",
                flush=True,
            )
            try:
                robot.arm.goto_joints(
                    q_high.tolist(),
                    duration=float(duration),
                    use_impedance=False,
                    block=True,
                    ignore_errors=False,
                    ignore_virtual_walls=False,
                    force_thresholds=thresholds,
                    skill_desc="Kilo align training orientation",
                )
                joints = robot._wait_stationary()
                break
            except Exception as err:
                if attempt == 2 or not robot._retryable(err):
                    raise
                if getattr(robot.arm, "_in_skill", False):
                    robot.arm.stop_skill()
                robot._wait_stationary(retrying=True)
    else:
        joints = q_curr

    # 3. Straight vertical descent to hover_z maintaining R_tcp = I.
    start_tip, _ = robot._pose(joints)
    hover_target = np.r_[hole_xy, hover_z]
    length = float(np.linalg.norm(hover_target - start_tip))
    steps = max(1, int(np.ceil(length / PROBE_LOOKAHEAD)))
    print(f"Descending to RL hover {np.round(hover_target, 4).tolist()} (R_tcp=I)...", flush=True)
    for wp in np.linspace(start_tip, hover_target, steps + 1)[1:]:
        joints, _ = robot._move_to_waypoint(wp, np.eye(3), joints, thresholds, speed=TRAVEL_SPEED)
    return robot._wait_stationary()


def run_rl_episode(
    arm,
    feedback: FeedbackBuffer,
    kin: PolicyKinematics,
    actor: TorchScriptActor,
    rl_cfg: dict,
    hole_xy: np.ndarray,
    top_z: float,
    *,
    tau_sign: int,
    residual_scale: float,
    seconds: float,
    zero_tau: bool,
    tip_offset_ee: np.ndarray,
    top_z_measured: bool = True,
    enable_stall_touch: bool = True,
    xy_integral_gain: float = 1.5,
    xy_integral_max: float = 0.006,
    trace_out: Path | None = None,
):
    """Run one closed-loop 50 Hz RL residual insertion episode from the verified hover pose."""
    import rospy
    from franka_interface_msgs.msg import SensorDataGroup
    from kilo.robot.frankapy_insertion import FrankaSpiralInserter

    # 1. Sample 0.5 s stationary baseline at hover.
    base_forces, base_taus = [], []
    state = feedback.read(timeout=2.0)
    validate_state(state)
    prev_t = state.robot_time
    for _ in range(25):
        state = feedback.read(previous_time=prev_t, timeout=0.2)
        validate_state(state, prev_t)
        prev_t = state.robot_time
        base_forces.append(finite(state.O_F_ext_hat_K, 6))
        base_taus.append(finite(state.tau_ext_hat_filtered, 7))
        time.sleep(0.02)

    baseline_wrench = np.mean(base_forces, axis=0)
    baseline_tau = np.mean(base_taus, axis=0)

    tip, rotation, twist, jac = kin.read(state.q, state.dq)
    ins = rl_cfg["insertion"]
    if np.linalg.norm(tip[:2] - hole_xy) > 0.0025:
        raise ValueError(f"Hover XY error {np.linalg.norm(tip[:2] - hole_xy)*1000:.2f} mm > 2.5 mm")
    if abs(tip[2] - top_z - ins["start_clearance"]) > 0.0025:
        raise ValueError(f"Hover Z error {abs(tip[2] - top_z - ins['start_clearance'])*1000:.2f} mm > 2.5 mm")
    if Rotation.from_matrix(rotation).magnitude() > 0.1:
        raise ValueError(f"Hover orientation error {Rotation.from_matrix(rotation).magnitude():.3f} rad > 0.1 rad")
    if np.max(np.abs(state.dq)) > 0.01:
        raise ValueError("Arm not stationary before starting RL")

    ee = arm.get_pose()
    fk_ee_err = float(np.linalg.norm(ee.translation + ee.rotation @ tip_offset_ee - tip))
    if fk_ee_err > 0.002:
        raise ValueError(f"Calibrated TCP and policy FK differ by {fk_ee_err*1000:.2f} mm (>2 mm)")

    desired_ee_R = rotation.T @ ee.rotation
    quaternion = Rotation.from_matrix(desired_ee_R).as_quat()[[3, 0, 1, 2]]
    command_offset = desired_ee_R @ tip_offset_ee

    controller = ResidualController(rl_cfg, hole_xy, top_z, tip, actor, scale=residual_scale)
    force_zero = float(np.linalg.lstsq(jac.T, tau_sign * baseline_tau, rcond=None)[0][2])

    streamer = FrankaSpiralInserter(arm, ins, tip_fn=None, force_fn=None)
    streamer._pub = rospy.Publisher(arm._sensor_publisher_name, SensorDataGroup, queue_size=1)
    deadline = time.monotonic() + 2.0
    while streamer._pub.get_num_connections() == 0:
        if time.monotonic() > deadline:
            raise RuntimeError("No sensor-stream subscriber connected")
        time.sleep(0.02)

    attempt = dict(
        hole_xy=hole_xy.tolist(),
        top_z=float(top_z),
        initial_tip=tip.tolist(),
        initial_q=list(state.q),
        orientation_error_rad=float(Rotation.from_matrix(rotation).magnitude()),
        fk_ee_error_m=fk_ee_err,
        baseline_wrench=baseline_wrench.tolist(),
        baseline_tau=baseline_tau.tolist(),
        status="timeout",
        phases=[],
        motion_started=False,
    )
    rows = []
    dt = 1.0 / float(ins["policy_rate_hz"])
    z_hist = []
    stall_window = max(2, int(round(0.35 / dt)))
    depth_hist = []
    seat_stall_window = max(2, int(round(1.5 / dt)))

    print(
        f"RL TAKEOVER: hole={np.round(hole_xy, 4).tolist()}, top_z={top_z:.4f} m, "
        f"scale={residual_scale:g}, max {seconds:.1f} s, "
        f"Kxy=({ins['search_xy_stiffness']:g}/{ins['insert_xy_stiffness']:g}), "
        f"Kz={ins['z_stiffness']:g}, Krot={ins['rotation_stiffness']}, "
        f"leads=({ins['search_z_lead']*1000:.1f}/{ins['insert_z_lead']*1000:.1f} mm)",
        flush=True,
    )

    try:
        attempt["motion_started"] = True
        arm.goto_pose(
            ee,
            duration=seconds + 2.0,
            buffer_time=seconds + 2.0,
            dynamic=True,
            use_impedance=True,
            ignore_errors=False,
            ignore_virtual_walls=False,
            force_thresholds=(np.abs(baseline_wrench) + [20, 20, 20, 5, 5, 5]).tolist(),
            cartesian_impedances=[ins["search_xy_stiffness"]] * 2
            + [ins["z_stiffness"]]
            + list(ins["rotation_stiffness"]),
            skill_desc="Kilo v4 RL residual insertion",
        )

        t0 = time.monotonic()
        previous = state.robot_time
        last_tick = t0
        count, streak, stale_streak = 0, 0, 0
        last_phase = None
        last_surface = None
        xy_bias = np.zeros(2, dtype=float)

        while time.monotonic() - t0 < seconds:
            tick = time.monotonic()
            if count and tick - last_tick > 0.06:
                raise RuntimeError(f"Control loop delayed {(tick - last_tick)*1000:.1f} ms (>60 ms)")
            last_tick = tick

            state = feedback.read(previous_time=previous, timeout=0.06)
            errors = [name for name in state.current_errors.__slots__ if getattr(state.current_errors, name)]
            if errors or state.robot_mode not in (1, 2):
                raise RuntimeError(f"Robot not ready: mode={state.robot_mode} fresh={state.is_fresh} errors={errors}")
            if any(state.joint_collision) or any(state.cartesian_collision):
                raise RuntimeError("Robot reports collision")
            if not state.is_fresh:
                stale_streak += 1
                if stale_streak >= 4:
                    raise RuntimeError(f"Robot feedback stayed stale for {stale_streak} consecutive ticks")
            else:
                stale_streak = 0
            if not np.isfinite(state.robot_time) or (previous is not None and state.robot_time <= previous):
                raise RuntimeError("Robot feedback time did not advance")
            if count and state.robot_time - previous > 0.06:
                raise RuntimeError(f"Robot feedback gap {(state.robot_time - previous)*1000:.1f} ms (>60 ms)")
            previous = state.robot_time

            tip, rotation, twist, jac = kin.read(state.q, state.dq)
            raw_tau = finite(state.tau_ext_hat_filtered, 7)
            tau = tau_sign * (raw_tau - baseline_tau) if zero_tau else tau_sign * raw_tau
            force = finite(state.O_F_ext_hat_K, 6) - baseline_wrench
            if zero_tau:
                force_z = float(np.linalg.lstsq(jac.T, tau, rcond=None)[0][2])
            else:
                force_z = float(np.linalg.lstsq(jac.T, tau, rcond=None)[0][2]) - force_zero

            # Prevent mid-air false touch from controller-start wrench jump (first 0.25 s or clearly above calibrated top_z).
            ref = controller.reference
            eff_force_z = force_z
            elapsed_pre = time.monotonic() - t0
            in_free_air_guard = elapsed_pre < 0.25 or (top_z_measured and tip[2] > top_z + 0.0020)
            if ref.surface_z is None and in_free_air_guard:
                eff_force_z = 0.0

            # Optional kinematic touch fallback once preload has compressed onto the plate top.
            if enable_stall_touch and ref.surface_z is None and not in_free_air_guard:
                z_hist = (z_hist + [float(tip[2])])[-stall_window:]
                if (
                    len(z_hist) == stall_window
                    and max(z_hist) - min(z_hist) < 0.0003
                    and tip[2] - controller.target[2] >= 0.85 * ins["search_z_lead"]
                ):
                    ref.surface_z = float(min(tip[2], top_z + 0.0008)) if top_z_measured else float(tip[2])
                    print(
                        f"  [{elapsed_pre:5.2f} s] kinematic surface touch at z={ref.surface_z:.4f} m "
                        f"(tip_z={tip[2]:.4f} m)",
                        flush=True,
                    )

            target, action = controller.step(state.q, state.dq, tau, tip, rotation, twist, eff_force_z)
            elapsed = time.monotonic() - t0
            lead = ins["search_z_lead"] if ref.phase == 0 else ins["insert_z_lead"]

            if ref.surface_z is not None and last_surface is None:
                last_surface = ref.surface_z
                print(
                    f"  [{elapsed:5.2f} s] surface touch at z={ref.surface_z:.4f} m (fz={force_z:+.2f} N)",
                    flush=True,
                )
            if ref.phase != last_phase:
                last_phase = ref.phase
                if ref.phase != 0:
                    xy_bias[:] = 0.0  # CAPTURE/INSERT: compliant centering, no integral lean
                pname = ("SEARCH", "CAPTURE", "INSERT")[ref.phase]
                attempt["phases"].append(dict(t=round(elapsed, 3), phase=pname, tip=tip.tolist()))
                print(
                    f"  [{elapsed:5.2f} s] phase {pname}, tip={np.round(tip, 4).tolist()}, "
                    f"fz={force_z:+.2f} N, corr_mm={np.round(controller.correction*1000, 2).tolist()}",
                    flush=True,
                )

            rows.append(
                dict(
                    t=elapsed,
                    robot_time=state.robot_time,
                    tip=tip.tolist(),
                    target=target.tolist(),
                    action=action.tolist(),
                    correction=controller.correction.tolist(),
                    q=list(state.q),
                    dq=list(state.dq),
                    tau=tau.tolist(),
                    force=force.tolist(),
                    force_z=float(force_z),
                    phase=int(ref.phase),
                    surface_z=ref.surface_z,
                    spiral_index=int(ref.index),
                )
            )

            validate_rl_command(tip, rotation, target, force, hole_xy, top_z, rl_cfg, lead)
            if count > 5 and arm.is_skill_done(ignore_errors=False):
                raise RuntimeError("Controller skill ended early (virtual wall, joint limit, or contact backstop)")

            depth = (ref.surface_z if ref.surface_z is not None else top_z) - tip[2]
            streak = streak + 1 if depth >= ins["success_depth"] else 0
            if ref.phase == 2:
                depth_hist = (depth_hist + [float(depth)])[-seat_stall_window:]
            else:
                depth_hist = []
            bottomed_seated = (
                ref.phase == 2
                and depth >= 0.028
                and len(depth_hist) == seat_stall_window
                and max(depth_hist) - min(depth_hist) < 0.0003
            )
            if streak * dt >= ins["success_hold_seconds"] or bottomed_seated:
                reason = "full_depth" if streak * dt >= ins["success_hold_seconds"] else "seated_bottomed_out"
                attempt.update(status="depth_reached_verify_seating", depth_m=float(depth), seat_reason=reason)
                print(
                    f"  [{elapsed:5.2f} s] SEATED ({reason}, depth={depth*1000:.1f} mm) — stopping RL!",
                    flush=True,
                )
                break

            if time.monotonic() - tick > 0.06:
                raise RuntimeError("Inference/feedback took over 60 ms")

            kxy = ins["search_xy_stiffness" if ref.phase == 0 else "insert_xy_stiffness"]
            command = target.copy()
            if ref.phase == 0 and xy_integral_gain > 0.0 and ref.surface_z is not None:
                xy_bias = np.clip(
                    xy_bias + xy_integral_gain * (target[:2] - tip[:2]) * dt,
                    -xy_integral_max,
                    xy_integral_max,
                )
                command[:2] += xy_bias
            streamer._send(count + 1, elapsed, command - command_offset, quaternion, kxy)
            count += 1
            time.sleep(max(0.0, dt - (time.monotonic() - tick)))

        final_tip = np.asarray(rows[-1]["tip"], float) if rows else tip
        final_surface = controller.reference.surface_z if controller.reference.surface_z is not None else top_z
        attempt.update(
            samples=len(rows),
            seconds=time.monotonic() - t0,
            mean_rate_hz=len(rows) / max(time.monotonic() - t0, 1e-9),
            final_tip=final_tip.tolist(),
            final_depth_m=float(final_surface - final_tip[2]),
            surface_z=controller.reference.surface_z,
            final_phase=int(controller.reference.phase),
            spiral_index=int(controller.reference.index),
            spiral_len=len(controller.reference.path),
        )
    except BaseException as exc:
        attempt.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if attempt["motion_started"]:
            try:
                arm.stop_skill()
            except Exception as stop_exc:
                attempt["stop_error"] = str(stop_exc)
                print(f"Stop failed; use the e-stop: {stop_exc}", flush=True)
        if trace_out is not None and rows:
            with Path(trace_out).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
    return attempt, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--localize", action="store_true", help="run Phase 1 plate localization first")
    src.add_argument("--from-run", type=Path, help="reuse a localize_live.py / rl_insert_live.py run dir")
    src.add_argument("--hole", type=float, nargs=2, metavar=("X", "Y"), help="explicit hole XY estimate (m)")

    ap.add_argument("--robot-num", type=int, default=1)
    ap.add_argument("--table-z", type=float, default=0.0072, help="tabletop height for localization travel/search (m)")
    ap.add_argument("--top-z", type=float, default=None, help="explicit plate top height (m); skips surface press")
    ap.add_argument("--no-surface-press", action="store_true", help="do not press plate top to calibrate top_z")
    ap.add_argument("--actor", type=Path, default=ROOT / "runs/real/rl_export/actor.pt")
    ap.add_argument("--config", type=Path, default=ROOT / "artifacts/insertion_v4/config.yaml")
    ap.add_argument("--tau-sign", type=int, choices=(-1, 1), default=-1, help="sign so J^+T(tau_sign*tau_ext)=F_on_peg")
    ap.add_argument("--raw-tau", action="store_true", help="do not subtract static hover bias from tau_ext")
    ap.add_argument("--residual-scale", type=float, default=1.0, help="0=reference only, 1=full v4 RL residual")
    ap.add_argument("--seconds", type=float, default=45.0, help="max RL insertion seconds per candidate (<=60)")
    ap.add_argument("--max-attempts", type=int, default=2, help="max hole candidates to try")
    ap.add_argument("--use-cad-offset", action="store_true",
                    help="use privileged CAD hole offset instead of unprivileged estimated box center")

    # Hardware-tuned controller parameters (validated on real Panda; use --sim-gains for raw sim config).
    ap.add_argument("--sim-gains", action="store_true", help="use unmodified sim config gains/leads/thresholds")
    ap.add_argument("--rot-stiffness", type=float, nargs=3, default=[30.0, 30.0, 50.0])
    ap.add_argument("--search-z-lead", type=float, default=0.010)
    ap.add_argument("--insert-z-lead", type=float, default=0.015)
    ap.add_argument("--touch-force", type=float, default=1.0)
    ap.add_argument("--search-xy-stiffness", type=float, default=1000.0)
    ap.add_argument("--insert-xy-stiffness", type=float, default=None)
    ap.add_argument("--z-stiffness", type=float, default=800.0)
    ap.add_argument("--tracking-tolerance", type=float, default=0.0025)
    ap.add_argument("--capture-depth", type=float, default=0.0015)
    ap.add_argument("--spiral-max-radius", type=float, default=0.014)
    ap.add_argument("--xy-integral-gain", type=float, default=1.5)
    ap.add_argument("--success-depth", type=float, default=0.036)

    ap.add_argument("--release", action="store_true", help="open gripper, lift, and home after seating (default: keep grip)")
    ap.add_argument("--no-home", action="store_true", help="if --release, do not home after lifting")
    ap.add_argument("--execute", action="store_true", help="send motion commands to the robot")
    ap.add_argument("--yes", action="store_true", help="skip interactive RUN prompt (only after explicit user confirmation)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if not (0.0 < args.seconds <= 60.0):
        ap.error("--seconds must be in (0, 60]")
    if not (0.0 <= args.residual_scale <= 1.0):
        ap.error("--residual-scale must be in [0, 1]")

    base_rl_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rl_cfg = build_rl_runtime_config(base_rl_cfg, args)
    loc_cfg = load_config()

    actor, manifest, parity_max_err = verify_exported_actor(args.actor, args.config)
    kin = PolicyKinematics(rl_cfg)

    plan = dict(
        plate=None,
        half_sizes=None,
        contacts=[],
        top_z=args.top_z,
        top_z_measured=args.top_z is not None,
        candidates=[],
        notes=[],
    )
    if args.hole:
        if args.top_z is None:
            ap.error("--hole requires --top-z (do not assume hardcoded box height)")
        plan.update(
            candidates=[np.asarray(args.hole, float)],
            notes=[f"explicit estimate {args.hole}"],
            top_z=float(args.top_z),
            top_z_measured=True,
        )
    elif args.from_run:
        data = json.loads((Path(args.from_run) / "result.json").read_text(encoding="utf-8"))
        res = data.get("result") or {}
        if "center" not in res:
            raise SystemExit(f"{args.from_run} has no plate estimate (result.center)")
        center = np.asarray(res["center"], float)
        yaw_deg = float(res["yaw_deg"])
        est_size = res.get("estimated_size_m")
        half_sizes = np.asarray(est_size, float) / 2.0 if est_size is not None else None
        hole = data.get("hole") or {}
        measured_surface = hole.get("surface_z_m") or data.get("measured_top_z")
        presses = [p for p in hole.get("presses") or [] if p.get("depth_m", 0) >= 0.0005]
        if presses:
            best = max(presses, key=lambda p: p["depth_m"])
            candidates = [np.asarray(best["tip"][:2], float)]
            notes = [f"measured hole press {best['depth_m']*1000:.1f} mm at {np.round(candidates[0], 4).tolist()}"]
        elif args.use_cad_offset:
            candidates = cad_candidates(center, yaw_deg, loc_cfg)
            notes = [f"CAD offset candidate {np.round(c, 4).tolist()}" for c in candidates]
        else:
            candidates = [center]
            notes = [f"unprivileged estimated box center {np.round(center, 4).tolist()}"]
        plan.update(
            plate=(center.tolist(), yaw_deg),
            half_sizes=half_sizes,
            contacts=data.get("contacts") or [],
            candidates=candidates,
            notes=notes,
            top_z=float(args.top_z) if args.top_z is not None else (float(measured_surface) if measured_surface else None),
            top_z_measured=args.top_z is not None or bool(measured_surface),
        )

    ins = rl_cfg["insertion"]
    print(f"Actor verified: max SB3 parity error {parity_max_err:.2e}", flush=True)
    print("RL Insertion Plan:", flush=True)
    for n in plan["notes"] or ["Phase 1 size-free plate localization (snake + 4 contacts) -> estimated box center"]:
        print("  candidate:", n, flush=True)
    top_str = f"{plan['top_z']:.4f} m (calibrated)" if plan["top_z_measured"] else "unknown (will measure via 1 guarded press from travel_z)"
    print(
        f"  top_z={top_str}; "
        f"tau_sign={args.tau_sign}; zero_tau={not args.raw_tau}; residual_scale={args.residual_scale:g}",
        flush=True,
    )
    print(
        f"  gains: Kxy={ins['search_xy_stiffness']:g}/{ins['insert_xy_stiffness']:g}, "
        f"Kz={ins['z_stiffness']:g}, Krot={ins['rotation_stiffness']}; "
        f"leads={ins['search_z_lead']*1000:.1f}/{ins['insert_z_lead']*1000:.1f} mm; "
        f"touch_force={ins['touch_force']:g} N; timeout={args.seconds:g} s",
        flush=True,
    )

    if not args.execute:
        print("Dry run: nothing moved. Add --execute to run on the real robot.", flush=True)
        return

    import rospy
    import rosnode
    from franka_interface_msgs.msg import RobotState
    from frankapy import FrankaArm
    from kilo.robot.frankapy_insertion import move_keep_wrist
    from kilo.robot.frankapy_localization import FrankaLocalizer

    rospy.init_node("franka_arm_client_kilo_rl_live", anonymous=True, disable_signals=True)
    clients = [
        n
        for n in rosnode.get_node_names()
        if n != rospy.get_name() and ("franka_arm_client" in n or "guide" in n)
    ]
    if clients:
        raise RuntimeError(f"Close other robot clients first: {clients}")

    topic = f"/robot_state_publisher_node_{args.robot_num}/robot_state"
    feedback = FeedbackBuffer()
    rospy.Subscriber(topic, RobotState, feedback.update, queue_size=1, tcp_nodelay=True)
    init_state = feedback.read(timeout=2.0)
    validate_state(init_state)

    if not args.yes:
        print("Keep a hand at the e-stop and stay outside the workspace.", flush=True)
        if input("Type RUN to begin: ").strip() != "RUN":
            raise RuntimeError("Cancelled")

    started = datetime.now()
    out = args.out or ROOT / "runs/real" / f"{started:%Y%m%d-%H%M%S-%f}-rl-live"
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        started=started.isoformat(),
        source=str(args.from_run or args.hole or "localize"),
        actor=manifest,
        parity_max_error=parity_max_err,
        tau_sign=args.tau_sign,
        zero_tau=not args.raw_tau,
        residual_scale=args.residual_scale,
        insertion_cfg=ins,
        contacts=list(plan["contacts"]),
        attempts=[],
        status="starting",
    )

    arm = FrankaArm(robot_num=args.robot_num, init_node=False)
    robot = FrankaLocalizer(arm, args.table_z)
    all_traces = []

    try:
        robot.zero_forces(out / "force-zero.csv")

        if args.localize:
            from kilo.localization.fit import point_gaps
            from kilo.localization.plate import localize_plate_with_size
            from kilo.localization.search import generate_snake_waypoints

            t_loc = time.monotonic()

            def probe(xy):
                hit = robot.probe(xy)
                if hit is not None:
                    c = dict(
                        kind="side",
                        label=f"side-{len(report['contacts']) + 1}",
                        xy=hit[0].tolist(),
                        force_xy=hit[1].tolist(),
                        peak_force=float(np.linalg.norm(hit[1])),
                    )
                    report["contacts"].append(c)
                return hit

            waypoints = generate_snake_waypoints(SNAKE_SPACING)
            robot.position_at(waypoints[0])
            center, yaw, half_sizes = localize_plate_with_size(waypoints, probe, robot.travel)
            gaps = point_gaps(
                center,
                np.radians(yaw),
                [c["xy"] for c in report["contacts"]],
                half_sizes,
                loc_cfg["peg"]["shaft_radius"],
            )
            plan["plate"] = (center.tolist(), float(yaw))
            plan["half_sizes"] = half_sizes
            plan["candidates"] = cad_candidates(center, yaw, loc_cfg) if args.use_cad_offset else [center]
            report["result"] = dict(
                center=center.tolist(),
                yaw_deg=float(yaw),
                estimated_size_m=(2.0 * half_sizes).tolist(),
                max_gap_mm=float(1000.0 * np.max(np.abs(gaps))),
                seconds=time.monotonic() - t_loc,
            )
            print(
                f"Localized plate (no box-size prior): center=({center[0]:.4f}, {center[1]:.4f}) m, "
                f"yaw={yaw:.1f} deg (mod 180), est_size=({2000*half_sizes[0]:.1f} x {2000*half_sizes[1]:.1f}) mm, "
                f"max_gap={report['result']['max_gap_mm']:.2f} mm",
                flush=True,
            )
        elif plan["plate"] is not None:
            report["result"] = dict(center=list(plan["plate"][0]), yaw_deg=float(plan["plate"][1]))

        if not plan["top_z_measured"] and not args.no_surface_press and plan["plate"] is not None:
            measured_z, press_info = measure_surface_and_check_tau(
                robot,
                feedback,
                kin,
                plan["plate"][0],
                plan["plate"][1],
                plan["half_sizes"],
                args.table_z,
                args.tau_sign,
            )
            plan["top_z"] = measured_z
            plan["top_z_measured"] = True
            report["measured_top_z"] = measured_z
            report["surface_press"] = press_info
        elif not plan["top_z_measured"]:
            raise RuntimeError("Unknown box top_z: enable surface press or pass --top-z explicitly")

        report["top_z"] = float(plan["top_z"])
        report["candidates"] = [np.asarray(c, float).tolist() for c in plan["candidates"]]

        n_attempts = min(args.max_attempts, len(plan["candidates"]))
        final_attempt = None
        for idx, hole_xy in enumerate(plan["candidates"][:n_attempts]):
            hole_xy = np.asarray(hole_xy, float)
            print(f"\n=== RL Attempt {idx + 1}/{n_attempts}: hole estimate {np.round(hole_xy, 4).tolist()} ===", flush=True)
            hover_z = float(plan["top_z"]) + float(ins["start_clearance"])
            approach_training_hover(robot, hole_xy, hover_z, float(plan["top_z"]))

            try:
                attempt, rows = run_rl_episode(
                    arm,
                    feedback,
                    kin,
                    actor,
                    rl_cfg,
                    hole_xy,
                    float(plan["top_z"]),
                    tau_sign=args.tau_sign,
                    residual_scale=args.residual_scale,
                    seconds=args.seconds,
                    zero_tau=not args.raw_tau,
                    tip_offset_ee=NOMINAL_TIP_OFFSET_EE,
                    top_z_measured=bool(plan["top_z_measured"]),
                    xy_integral_gain=0.0 if args.sim_gains else float(args.xy_integral_gain),
                    trace_out=out / f"trace_attempt_{idx + 1}.jsonl",
                )
            except BaseException:
                raise
            report["attempts"].append(attempt)
            final_attempt = attempt

            if attempt["status"] == "depth_reached_verify_seating":
                report["status"] = "depth_reached_verify_seating"
                break
            if attempt["status"] == "timeout" and attempt.get("final_depth_m", 0.0) < 0.005 and idx + 1 < n_attempts:
                print(
                    f"Attempt {idx + 1} timed out above surface (depth {attempt.get('final_depth_m', 0)*1000:.1f} mm); "
                    "lifting and trying next CAD candidate...",
                    flush=True,
                )
                move_keep_wrist(robot, robot.travel_z, vertical=True)
                continue
            report["status"] = attempt["status"]
            break

        if report["status"] == "depth_reached_verify_seating" and args.release:
            print("Releasing the peg and lifting clear...", flush=True)
            arm.open_gripper()
            time.sleep(1.0)
            report["released"] = True
            move_keep_wrist(robot, robot.travel_z, vertical=True)
            if not args.no_home:
                home_arm(arm)
                report["homed"] = True
        elif final_attempt and final_attempt.get("final_depth_m", 0.0) < 0.005:
            # Safely clear the box if we did not insert into the bore.
            move_keep_wrist(robot, robot.travel_z, vertical=True)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        try:
            arm.stop_skill()
        except Exception:
            pass
        raise
    finally:
        (out / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for idx, rows in all_traces:
            with (out / f"trace_attempt_{idx + 1}.jsonl").open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        print(f"RL live run finished: status={report['status']}; log={out}", flush=True)


if __name__ == "__main__":
    main()
