"""Check, shadow, or execute one v4 insertion from a manually prepared hover.

Default check and --shadow never create a FrankaArm or publish robot commands.
Execution requires a calibration file, --execute, and a local RUN confirmation.
No automatic grasp, approach, retry, release, retreat or home motion.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from kilo.insertion.deployment import PolicyKinematics, ResidualController, TorchScriptActor, finite


class FeedbackBuffer:
    """Latest sample only; duplicate ROS publications do not advance control."""
    def __init__(self):
        self.condition = threading.Condition()
        self.latest, self.received = None, 0.

    def update(self, state):
        with self.condition:
            self.latest, self.received = state, time.monotonic()
            self.condition.notify_all()

    def read(self, previous_time=None, timeout=.06):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if (self.latest is not None and time.monotonic() - self.received < .06
                        and (previous_time is None or self.latest.robot_time > previous_time)):
                    return self.latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('No new robot feedback within deadline')
                self.condition.wait(remaining)


def validate_state(state, previous_time=None):
    errors = [name for name in state.current_errors.__slots__ if getattr(state.current_errors, name)]
    if not state.is_fresh or errors or state.robot_mode not in (1, 2):
        raise RuntimeError('Robot not ready: mode=%s fresh=%s errors=%s' %
                           (state.robot_mode, state.is_fresh, errors))
    if any(state.joint_collision) or any(state.cartesian_collision):
        raise RuntimeError('Robot reports collision')
    if not np.isfinite(state.robot_time) or (previous_time is not None and state.robot_time <= previous_time):
        raise RuntimeError('Robot feedback time did not advance')
    for key, size in [('q', 7), ('dq', 7), ('tau_ext_hat_filtered', 7), ('O_F_ext_hat_K', 6), ('O_T_EE', 16)]:
        finite(getattr(state, key), size)


def validate_start(tip, rotation, qvel, hole, top, cfg, calibration):
    if np.linalg.norm(tip[:2] - hole) > .002:
        raise ValueError('Manually position peg within 2 mm XY of the hole estimate')
    if abs(tip[2] - top - cfg['insertion']['start_clearance']) > .002:
        raise ValueError('Manually position peg 3 mm above the calibrated surface (tolerance 2 mm)')
    if Rotation.from_matrix(rotation).magnitude() > .1:
        raise ValueError('Peg orientation differs from training by >0.1 rad; align the wrist first')
    if np.max(np.abs(qvel)) > .01:
        raise ValueError('Arm must be stationary before starting')
    if calibration.get('tau_sign') not in (-1, 1):
        raise ValueError('Calibration needs verified tau_sign (+1 or -1)')
    if not calibration.get('peg_grasp_verified') or not calibration.get('workspace_verified'):
        raise ValueError('Verify peg grasp and clear insertion workspace in calibration')
    finite(calibration.get('tip_offset_ee'), 3)


def validate_command(tip, rotation, target, force, hole, top, cfg):
    if np.linalg.norm(force[:3]) > 20 or np.linalg.norm(force[3:]) > 5:
        raise RuntimeError('External wrench limit exceeded')
    if np.linalg.norm(tip[:2] - hole) > .015 or np.linalg.norm(target[:2] - hole) > .015:
        raise RuntimeError('Left the insertion search region')
    if np.linalg.norm(target - tip) > .012 or Rotation.from_matrix(rotation).magnitude() > .15:
        raise RuntimeError('Position/orientation tracking limit exceeded')
    if tip[2] < top - cfg['peg']['shaft_length'] - .003:
        raise RuntimeError('Exceeded calibrated insertion depth')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shadow', action='store_true', help='read sensors and infer; never send commands')
    mode.add_argument('--execute', action='store_true', help='one insertion from the verified hover pose')
    parser.add_argument('--actor', type=Path, default=ROOT / 'runs/real/rl_export/actor.pt')
    parser.add_argument('--config', type=Path, default=ROOT / 'artifacts/insertion_v4/config.yaml')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--seconds', type=float, default=5.)
    parser.add_argument('--residual-scale', type=float, default=1.)
    parser.add_argument('--robot-num', type=int, default=1)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 0 < args.seconds <= 60:
        parser.error('--seconds must be in (0, 60]')
    if not np.isfinite(args.residual_scale) or not 0 <= args.residual_scale <= 1:
        parser.error('--residual-scale must be in [0, 1]')
    cfg = yaml.safe_load(args.config.read_text())
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    if args.execute and not args.calibration:
        parser.error('--execute requires --calibration')
    manifest = json.loads(args.actor.with_suffix('.json').read_text())
    for path, key in [(args.actor, 'actor_sha256'), (args.config, 'config_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError('Export manifest hash mismatch: %s' % path)
    actor = TorchScriptActor(args.actor)
    parity = np.load(args.actor.with_suffix('.parity.npz'), allow_pickle=False)
    errors = [np.max(np.abs(actor(h) - a)) for h, a in zip(parity['history'], parity['action'])]
    if max(errors) > 2e-5:
        raise ValueError('Exported actor differs from original checkpoint')
    kin = PolicyKinematics(cfg)
    out = args.out or ROOT / 'runs/real' / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '-rl')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(mode='execute' if args.execute else 'shadow' if args.shadow else 'check',
                  actor=manifest, parity_max_error=float(max(errors)), calibration=calibration,
                  residual_scale=args.residual_scale, status='starting', motion_started=False)
    rows, arm = [], None
    try:
        import rospy
        import rosnode
        from franka_interface_msgs.msg import RobotState
        rospy.init_node('franka_arm_client_kilo_rl' if args.execute else 'kilo_rl_observer',
                        anonymous=True, disable_signals=True)
        clients = [n for n in rosnode.get_node_names()
                   if n != rospy.get_name() and ('franka_arm_client' in n or 'guide' in n)]
        if clients:
            raise RuntimeError('Close other robot clients first: %s' % clients)
        topic = '/robot_state_publisher_node_%d/robot_state' % args.robot_num
        feedback = FeedbackBuffer()
        subscriber = rospy.Subscriber(topic, RobotState, feedback.update, queue_size=1, tcp_nodelay=True)
        read = feedback.read
        state = read(timeout=2.)
        validate_state(state)
        tip, rotation, twist, jac = kin.read(state.q, state.dq)
        report.update(initial_tip=tip.tolist(), initial_q=list(state.q),
                      orientation_error_rad=float(Rotation.from_matrix(rotation).magnitude()),
                      tau_ext=list(state.tau_ext_hat_filtered), wrench=list(state.O_F_ext_hat_K),
                      joint_torque_wrench=np.linalg.lstsq(jac.T, state.tau_ext_hat_filtered, rcond=None)[0].tolist())
        print(json.dumps(report, indent=2), flush=True)
        if not args.shadow and not args.execute:
            report['status'] = 'checked_no_motion'
            return
        # Shadow without calibration is a software/sensor check at the current
        # pose. Its synthetic hole and unverified torque sign are logged explicitly.
        hole = finite(calibration.get('hole_xy', tip[:2]), 2)
        top = float(calibration.get('top_z', tip[2] - cfg['insertion']['start_clearance']))
        tau_sign = calibration.get('tau_sign', 1)
        report['synthetic_shadow_reference'] = not bool(calibration)
        if args.execute:
            hole = finite(calibration['hole_xy'], 2)
            top = float(calibration['top_z'])
            if not np.isfinite(top):
                raise ValueError('Invalid calibrated top height')
            validate_start(tip, rotation, state.dq, hole, top, cfg, calibration)
            print('One insertion, at most %.1f s. Keep a hand at the e-stop and stay outside the workspace.'
                  % args.seconds, flush=True)
            if input('Type RUN to begin: ').strip() != 'RUN':
                raise RuntimeError('Cancelled')
            from frankapy import FrankaArm
            arm = FrankaArm(robot_num=args.robot_num, init_node=False)
            state = read(previous_time=state.robot_time)
            validate_state(state)
            tip, rotation, twist, jac = kin.read(state.q, state.dq)
            validate_start(tip, rotation, state.dq, hole, top, cfg, calibration)
        controller = ResidualController(cfg, hole, top, tip, actor, args.residual_scale)
        baseline = finite(state.O_F_ext_hat_K, 6)
        tau0 = finite(state.tau_ext_hat_filtered, 7)
        # Use raw signed external torques for actor observations. Only the
        # contact trigger is zeroed at free-space hover to reject static bias.
        force_zero = np.linalg.lstsq(jac.T, tau_sign * tau0, rcond=None)[0][2]
        streamer = None
        if arm is not None:
            from kilo.robot.frankapy_insertion import FrankaSpiralInserter
            from franka_interface_msgs.msg import SensorDataGroup
            streamer = FrankaSpiralInserter(arm, cfg['insertion'], tip_fn=None, force_fn=None)
            streamer._pub = rospy.Publisher(arm._sensor_publisher_name, SensorDataGroup, queue_size=1)
            pub = streamer._pub
            deadline = time.monotonic() + 2.
            while pub.get_num_connections() == 0:
                if time.monotonic() > deadline:
                    raise RuntimeError('No sensor-stream subscriber')
                time.sleep(.02)
            ee = arm.get_pose()
            offset = finite(calibration['tip_offset_ee'], 3)
            if np.linalg.norm(ee.translation + ee.rotation @ offset - tip) > .002:
                raise ValueError('Calibrated TCP and policy FK differ by >2 mm')
            # Keep training's desired peg orientation (identity), accounting
            # for the fixed transform between the reported EE and policy TCP.
            desired_ee_R = rotation.T @ ee.rotation
            quaternion = Rotation.from_matrix(desired_ee_R).as_quat()[[3, 0, 1, 2]]
            command_offset = desired_ee_R @ offset
            c = cfg['insertion']
            report['motion_started'] = True  # cleanup also runs on partial start failure
            arm.goto_pose(ee, duration=args.seconds + 1, buffer_time=args.seconds + 1,
                          dynamic=True, use_impedance=True, ignore_errors=False, ignore_virtual_walls=False,
                          force_thresholds=(np.abs(baseline) + [20, 20, 20, 5, 5, 5]).tolist(),
                          cartesian_impedances=[c['search_xy_stiffness']] * 2 + [c['z_stiffness']] + c['rotation_stiffness'],
                          skill_desc='Kilo v4 residual insertion')
        t0, previous, count, streak = time.monotonic(), None, 0, 0
        dt = 1. / cfg['insertion']['policy_rate_hz']
        last_tick = t0
        report['status'] = 'timeout' if args.execute else 'shadow_complete'
        while time.monotonic() - t0 < args.seconds:
            tick = time.monotonic()
            if count and tick - last_tick > .06:
                raise RuntimeError('Control loop delayed over 60 ms')
            last_tick = tick
            state = read(previous_time=previous)
            validate_state(state, previous)
            if previous is not None and state.robot_time - previous > .06:
                raise RuntimeError('Robot feedback gap over 60 ms')
            previous = state.robot_time
            tip, rotation, twist, jac = kin.read(state.q, state.dq)
            tau = tau_sign * finite(state.tau_ext_hat_filtered, 7)
            force = finite(state.O_F_ext_hat_K, 6) - baseline
            force_z = np.linalg.lstsq(jac.T, tau, rcond=None)[0][2] - force_zero
            target, action = controller.step(state.q, state.dq, tau, tip, rotation, twist, force_z)
            ref = controller.reference
            elapsed = time.monotonic() - t0
            rows.append(dict(t=elapsed, robot_time=state.robot_time, tip=tip.tolist(),
                             target=target.tolist(), action=action.tolist(), correction=controller.correction.tolist(),
                             q=list(state.q), dq=list(state.dq), tau=tau.tolist(), force=force.tolist(),
                             force_z=float(force_z), phase=ref.phase, surface_z=ref.surface_z))
            if streamer is not None:
                # Check all stops before completion and before publishing.
                validate_command(tip, rotation, target, force, hole, top, cfg)
                if arm.is_skill_done(ignore_errors=False):
                    raise RuntimeError('Controller skill ended early')
                depth = (ref.surface_z if ref.surface_z is not None else top) - tip[2]
                streak = streak + 1 if depth >= cfg['insertion']['success_depth'] else 0
                if streak * dt >= cfg['insertion']['success_hold_seconds']:
                    report.update(status='depth_reached_verify_seating', depth_m=float(depth))
                    break
                if time.monotonic() - tick > .06:
                    raise RuntimeError('Inference/feedback took over 60 ms')
                kxy = cfg['insertion']['search_xy_stiffness' if ref.phase == 0 else 'insert_xy_stiffness']
                streamer._send(count + 1, elapsed, target - command_offset, quaternion, kxy)
            count += 1
            time.sleep(max(0., dt - (time.monotonic() - tick)))
        report.update(samples=len(rows), seconds=time.monotonic() - t0,
                      mean_rate_hz=len(rows) / max(time.monotonic() - t0, 1e-9))
    except BaseException as exc:
        report.update(status='stopped', error='%s: %s' % (type(exc).__name__, exc))
        raise
    finally:
        if arm is not None and report['motion_started']:
            try:
                arm.stop_skill()
            except Exception as exc:
                report['stop_error'] = str(exc)
                print('Stop failed; use the e-stop: %s' % exc, flush=True)
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        with (out / 'trace.jsonl').open('w') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
        print('Result: %s; log: %s' % (report['status'], out), flush=True)


if __name__ == '__main__':
    main()
