"""Training-compatible insertion inference; no ROS, MuJoCo or SB3 dependency."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from kilo.insertion.reference import InsertionReference


class PolicyKinematics:
    """Read the training MJCF's fixed Panda chain, with analytic TCP Jacobian.

    Only the seven revolute arm joints are supported. The nominal TCP is the
    same site as scene.py's peg_tcp, not the randomized training peg tip.
    """
    def __init__(self, cfg):
        root = ET.parse(Path(__file__).resolve().parents[1] /
                        'sim/assets/franka/panda_table_shelves.xml').getroot()
        self.chain = []
        for name in ['link0'] + ['link%d' % i for i in range(1, 8)] + ['hand']:
            body = root.find(".//body[@name='%s']" % name)
            p = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
            wxyz = np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')
            R = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
            self.chain.append((p, R, name.startswith('link') and name != 'link0'))
        self.tip_z = .1034 + cfg['peg']['top_size'][2] / 2 + cfg['peg']['shaft_length']

    def read(self, q, dq):
        q, dq = finite(q, 7), finite(dq, 7)
        p, R, origins, axes, j = np.zeros(3), np.eye(3), [], [], 0
        for local_p, local_R, joint in self.chain:
            p = p + R @ local_p
            R = R @ local_R
            if joint:
                origins.append(p.copy())
                axes.append(R[:, 2].copy())
                R = R @ Rotation.from_rotvec([0., 0., q[j]]).as_matrix()
                j += 1
        tip = p + R[:, 2] * self.tip_z
        axes, origins = np.asarray(axes), np.asarray(origins)
        jac = np.vstack((np.cross(axes, tip - origins).T, axes.T))
        return tip, R @ np.diag([1., -1., -1.]), jac @ dq, jac


def finite(value, size):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError('Expected %d finite values' % size)
    return result


def observation_frame(q, dq, tau, tip, rotation, twist, estimate_xy, top_z,
                      previous_action, target, reference):
    """Exactly the 42 features and scales in PegInsertionEnv._current_frame."""
    orientation_error = Rotation.from_matrix(rotation.T).as_rotvec()
    frame = np.r_[finite(q, 7) / np.pi, finite(dq, 7) / 5., finite(tau, 7) / 10.,
                  (np.r_[estimate_xy, top_z] - tip) / .01, orientation_error / .1,
                  finite(twist, 6) / [.1, .1, .1, 1., 1., 1.], previous_action,
                  (target - tip) / .01,
                  (reference.path[reference.index] - estimate_xy) / .01,
                  reference.phase / 2.]
    return finite(frame, 42).astype(np.float32)


class ResidualController:
    def __init__(self, cfg, estimate_xy, top_z, initial_tip, actor, scale=1.):
        if not np.isfinite(scale) or not 0. <= scale <= 1.:
            raise ValueError('Residual scale must be between zero and one')
        self.cfg, self.ins, self.actor, self.scale = cfg, cfg['insertion'], actor, scale
        self.xy, self.top = finite(estimate_xy, 2), float(top_z)
        if not np.isfinite(self.top):
            raise ValueError('top_z must be finite')
        self.reference = InsertionReference(self.ins, self.xy, self.top, initial_tip)
        self.target = np.r_[self.xy, self.top + self.ins['start_clearance']]
        self.previous_action, self.correction = np.zeros(3), np.zeros(3)
        self.history = None

    def step(self, q, dq, tau, tip, rotation, twist, force_z):
        frame = observation_frame(q, dq, tau, tip, rotation, twist, self.xy, self.top,
                                  self.previous_action, self.target, self.reference)
        if self.history is None:
            self.history = np.tile(frame, (self.ins['history_frames'], 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        action = np.clip(finite(self.actor(self.history.ravel()), 3), -1., 1.) * self.scale
        nominal = self.reference.step(tip, self.cfg['peg']['shaft_length'], force_z)
        slew = self.ins['residual_speed'] / self.ins['policy_rate_hz']
        desired = action * np.asarray(self.ins['action_limit_xyz'])
        self.correction += np.clip(desired - self.correction, -slew, slew)
        self.target = nominal + self.correction
        lead = self.ins['search_z_lead'] if self.reference.phase == 0 else self.ins['insert_z_lead']
        self.target[2] = max(self.target[2], tip[2] - lead)
        self.previous_action = action
        return self.target.copy(), action.copy()


class TorchScriptActor:
    def __init__(self, path):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        self.model = torch.jit.load(str(path), map_location='cpu').eval()
        self(np.zeros(1260, dtype=np.float32))  # warm up before connecting to ROS

    def __call__(self, history):
        with self.torch.inference_mode():
            return self.model(self.torch.as_tensor(history, dtype=self.torch.float32)
                              .reshape(1, -1)).numpy()[0]
