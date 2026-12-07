"""Export only the deterministic v4 actor, checking parity against SB3."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        extractor = policy.pi_features_extractor
        self.temporal, self.fusion = extractor.temporal, extractor.fusion
        self.actor, self.action = policy.mlp_extractor.actor_net, policy.action_net

    def forward(self, history):
        sequence = history.reshape(-1, 30, 42)
        encoded = self.temporal(sequence.transpose(1, 2))
        latent = self.fusion(torch.cat((encoded, sequence[:, -1]), dim=1))
        return torch.clamp(self.action(self.actor(latent)), -1., 1.)


def export(model_path, output):
    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device='cpu')
    model.policy.set_training_mode(False)
    actor = Actor(model.policy).eval()
    traced = torch.jit.trace(actor, torch.zeros(1, 1260))
    rng = np.random.default_rng(7)
    histories = rng.normal(size=(64, 1260)).astype(np.float32)
    expected, _ = model.predict({'history': histories,
                                 'privileged': rng.normal(size=(64, 8)).astype(np.float32)},
                                deterministic=True)
    with torch.no_grad():
        actual = traced(torch.from_numpy(histories)).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))
    np.savez_compressed(output.with_suffix('.parity.npz'), history=histories, action=expected)
    manifest = dict(checkpoint_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
                    actor_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    config_sha256=hashlib.sha256(Path(model_path).with_name('config.yaml').read_bytes()).hexdigest(),
                    max_action_error=float(np.max(np.abs(actual - expected))),
                    history_frames=30, frame_features=42, deterministic=True, torch=torch.__version__)
    output.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'artifacts/insertion_v4/best_model.zip')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/real/rl_export/actor.pt')
    args = parser.parse_args()
    export(args.model, args.output)
