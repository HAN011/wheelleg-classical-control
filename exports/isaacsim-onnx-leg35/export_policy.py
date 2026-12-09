"""Export the Ubuntu R4 1 ms baseline's six-joint effort law as opset 17."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from policy_abi import (CONTROL_FROM_POLICY, GAINS, INPUT_LAYOUT, OBS_SIZE,
                        POLICY_FROM_CONTROL, ROOT, digest, read)


LEG_JOINT_EFFORT_LIMIT_NM = 35.0


def export(output):
    output.mkdir(exist_ok=True)
    deployment = output / 'deployment'
    deployment.mkdir(exist_ok=True)
    gains_path = ROOT / 'gain_schedules.json'
    signs_path = ROOT / 'vmc-verification.json'
    schedule = read(gains_path)
    signs = read(signs_path)['wheel_forward_signs']
    nodes, constants = [], []

    def const(name, values, dtype=np.float64):
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name=name))
        return name

    def op(name, kind, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def vector(name, start, count):
        return op(name, 'Gather', 'input64', const(name + '_columns', range(start, start + count), np.int64), axis=1)

    def reshape(name, source, shape):
        return op(name, 'Reshape', source, const(name + '_shape', shape, np.int64))

    def unsqueeze(name, source, axes):
        return op(name, 'Unsqueeze', source, const(name + '_axes', axes, np.int64))

    def sum_last(name, source, keepdims=False):
        return op(name, 'ReduceSum', source, 'last_axis', keepdims=int(keepdims))

    def clip(name, source, limit, dtype=np.float64):
        return op(name, 'Clip', source, const(name + '_min', -limit, dtype),
                  const(name + '_max', limit, dtype))

    op('input64', 'Cast', 'obs', to=TensorProto.DOUBLE)
    keys, offset = {}, 0
    for name, count in INPUT_LAYOUT:
        keys[name] = vector(name, offset, count)
        offset += count
    error, lengths, jac, leg, radial_force, split, comp, wheel_data, gain, wheel_override, leg_delta, long_force, mix = keys.values()

    const('last_axis', [-1], np.int64)
    const('leg_side', [1., -1.])
    ids = op('gain_ids', 'Cast', reshape('gain_id_vector', gain, [-1]), to=TensorProto.INT64)
    table = np.array([schedule['modes'][name]['csl']['coefficients'] for name in GAINS])
    coeff = op('selected_coefficients', 'Gather', const('coefficients', table), ids, axis=0)
    low, high = np.asarray(schedule['csl_lengths_m'])[[0, -1]]
    scheduled = op('scheduled_lengths', 'Clip', lengths, const('min_length', low), const('max_length', high))
    powers = op('length_powers', 'Pow', unsqueeze('length_terms', scheduled, [1]),
                const('exponents', schedule['terms']))
    left_right_powers = op('powers_transposed', 'Transpose', powers, perm=[0, 2, 1])
    left = op('left_terms', 'Gather', left_right_powers, const('left_index', 0, np.int64), axis=1)
    right = op('right_terms', 'Gather', left_right_powers, const('right_index', 1, np.int64), axis=1)
    basis = op('basis', 'Mul', left, right)
    matrix = sum_last('gain_matrix', op('weighted_coefficients', 'Mul', coeff,
                                       unsqueeze('broadcast_basis', basis, [1, 2])))
    raw = sum_last('lqr_output', op('weighted_error', 'Mul', matrix, unsqueeze('broadcast_error', error, [1])))
    wheels = op('wheel_lqr', 'Gather', raw, const('wheel_columns', [0, 1], np.int64), axis=1)
    legs = op('leg_lqr', 'Gather', raw, const('leg_columns', [2, 3], np.int64), axis=1)
    wheels = op('trimmed_wheels', 'Add', wheels, wheel_data)
    legs = op('trimmed_leg_moments', 'Add', legs, leg_delta)
    signed = op('signed_wheel_effort', 'Mul', clip('wheel_cap', wheels, 5.), const('negative_wheel_sign', -np.array(signs)))
    wheel_effort = op('wheel_effort', 'Where',
                      op('has_override', 'Equal', wheel_override, const('override_enabled', 1.)), wheel_data, signed)

    split_side = op('leg_split', 'Mul', op('scaled_split', 'Mul', split, const('split_scale', .3)), 'leg_side')
    moment = clip('leg_moment', op('unsaturated_moment', 'Sub', clip('leg_lqr_cap', legs, 15.), split_side), 50.)
    leg = reshape('leg_vectors', leg, [0, 2, 2])
    length = unsqueeze('broadcast_length', lengths, [2])
    radial = op('radial', 'Div', leg, length)
    perpendicular = op('perpendicular', 'Mul',
                       op('swap_xz', 'Gather', leg, const('xz_swap', [1, 0], np.int64), axis=2),
                       const('perpendicular_sign', [-1., 1.]))
    tangent = op('tangent', 'Div', perpendicular, op('length_squared', 'Mul', length, length))
    radial_term = op('radial_term', 'Mul', radial, unsqueeze('force_column', radial_force, [2]))
    scaled_moment = op('scaled_moment', 'Mul', moment, mix)
    pitch_term = op('pitch_term', 'Mul', tangent, unsqueeze('moment_column', scaled_moment, [2]))
    virtual = op('radial_plus_pitch', 'Add', radial_term, pitch_term)
    extra_force = op('xz_longitudinal_force', 'Mul', unsqueeze('longitudinal_column', long_force, [2]),
                     const('longitudinal_axis', [1., 0.]))
    virtual = op('virtual_force', 'Add', virtual, extra_force)

    jac = reshape('jacobian', jac, [0, 2, 2, 2])
    weighted = op('jacobian_times_force', 'Mul', jac, unsqueeze('force_to_joint', virtual, [3]))
    effort = op('vmc_effort', 'ReduceSum', weighted, const('xz_axis', [2], np.int64), keepdims=0)
    leg_effort = op('compensated_legs', 'Add', reshape('flat_vmc', effort, [0, 4]), comp)
    legs = op('leg_effort_float', 'Cast', leg_effort, to=TensorProto.FLOAT)
    bounded_legs = clip('bounded_leg_effort', legs, LEG_JOINT_EFFORT_LIMIT_NM, np.float32)
    # Preserve nonfinite results for the host's output validation.
    finite = op('leg_effort_is_finite', 'LessOrEqual', op('leg_effort_magnitude', 'Abs', legs),
                const('float32_max', np.finfo(np.float32).max, np.float32))
    legs = op('leg_effort_output', 'Where', finite, bounded_legs, legs)
    wheels = op('wheel_effort_float', 'Cast', wheel_effort, to=TensorProto.FLOAT)
    op('actions', 'Concat', legs, wheels, axis=1)

    graph = helper.make_graph(nodes, 'R4 classical effort', [
        helper.make_tensor_value_info('obs', TensorProto.FLOAT, ['batch', OBS_SIZE]),
    ], [helper.make_tensor_value_info('actions', TensorProto.FLOAT, ['batch', 6])], constants)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('', 17)])
    onnx.checker.check_model(model, full_check=True)
    model_path = output / 'policy.onnx'
    onnx.save(model, model_path)
    interface = {
        'schema': 'r4-classical-effort-v3',
        'identity': {'onnx_sha256': digest(model_path), 'gains_sha256': digest(gains_path),
                     'wheel_signs_sha256': digest(signs_path),
                     'parent_baseline_manifest_sha256': digest(ROOT / 'BASELINE.sha256')},
        'input': {'name': 'obs', 'dtype': 'float32', 'shape': ['batch', OBS_SIZE],
                  'layout': dict(INPUT_LAYOUT), 'normalization': None,
                  'state_error_order': ['position', 'forward_speed', 'yaw', 'yaw_rate',
                                        'left_swing', 'left_swing_rate', 'right_swing',
                                        'right_swing_rate', 'pitch', 'pitch_rate'],
                  'state_error_units': ['m', 'm/s', 'rad', 'rad/s', 'rad', 'rad/s',
                                        'rad', 'rad/s', 'rad', 'rad/s'],
                  'array_order': 'left then right, row-major; jacobian axes side, x/z, joint 1/2',
                  'gain_id': dict(zip(GAINS, range(len(GAINS)))),
                  'wheel_override': {'0': 'add wheel data before clipping and signing',
                                     '1': 'wheel data is an already signed effort override'}},
        'output': {'name': 'actions', 'dtype': 'float32', 'shape': ['batch', 6],
                   'semantics': f'leg joint effort capped at ±{LEG_JOINT_EFFORT_LIMIT_NM:g} N m '
                                'and pre-actuator-limit wheel effort in N m',
                   'joint_order': ['L_joint1', 'LL_joint1', 'R_joint1', 'RR_joint1', 'L_joint3', 'R_joint3'],
                   'policy_from_control': POLICY_FROM_CONTROL, 'control_from_policy': CONTROL_FROM_POLICY},
        'constants': {'pre_sign_wheel_cap_nm': 5.,
                      'leg_joint_effort_limit_nm': LEG_JOINT_EFFORT_LIMIT_NM},
        'feedback_hz': 1000,
        'host': ['drive, jump, spin and climb state machines and reference history',
                 'state errors and airborne masks, VMC geometry and validity guard',
                 'radial force, jump air-tuck PD latch, split correction history and spring compensation',
                 'short-tuck PD and spin-exit corrections to the scheduled LQR channels',
                 'spin wheel PI trim and anti-windup, wheel overrides, actuator limits and transport, gimbal control'],
        'deployment_scope': 'R4 classical body efforts in Isaac Sim; dedicated classical effort ABI',
    }
    (deployment / 'interface.json').write_text(json.dumps(interface, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    export(parser.parse_args().output)
