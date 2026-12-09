"""Shared R4 effort policy tensor contract."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
POLICY_FROM_CONTROL = (0, 1, 3, 4, 2, 5)
CONTROL_FROM_POLICY = (0, 1, 4, 2, 3, 5)
GAINS = ('normal', 'climb', 'spin', 'fly')
INPUT_LAYOUT = (
    ('state_error', 10), ('leg_length_m', 2), ('leg_jacobian', 8),
    ('leg_xz_m', 4), ('radial_force_n', 2), ('split_nm', 1),
    ('spring_compensation_nm', 4), ('wheel_override_or_trim_nm', 2),
    ('gain_id', 1), ('wheel_override', 1),
    ('leg_lqr_delta_nm', 2), ('longitudinal_force_n', 2), ('moment_mix', 1),
)

OBS_SIZE = sum(width for _, width in INPUT_LAYOUT)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Policy:
    def __init__(self, path):
        import onnxruntime as ort

        interface = read(path.parent / 'deployment/interface.json')
        if interface['schema'] != 'r4-classical-effort-v3':
            raise ValueError('Unexpected effort ABI version')
        identity = interface['identity']
        checks = {'onnx_sha256': path, 'gains_sha256': ROOT / 'gain_schedules.json',
                  'wheel_signs_sha256': ROOT / 'vmc-verification.json',
                  'parent_baseline_manifest_sha256': ROOT / 'BASELINE.sha256'}
        for key, source in checks.items():
            if digest(source) != identity[key]:
                raise ValueError(f'Mismatched input for {key}: {source}')
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        for ports, name, size in ((self.session.get_inputs(), 'obs', OBS_SIZE),
                                  (self.session.get_outputs(), 'actions', 6)):
            if len(ports) != 1 or (ports[0].name, ports[0].shape, ports[0].type) != (
                    name, ['batch', size], 'tensor(float)'):
                raise ValueError(f'Unexpected ONNX port {ports}')

    def __call__(self, obs):
        batch = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_SIZE)
        if not np.isfinite(batch).all():
            raise FloatingPointError('Nonfinite ONNX input')
        actions = self.session.run(['actions'], {'obs': batch})[0]
        if not np.isfinite(actions).all():
            raise FloatingPointError('Nonfinite ONNX output')
        return actions[:, CONTROL_FROM_POLICY]
