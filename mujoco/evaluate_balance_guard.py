"""Exercise the balance boundary and the actual six-axis feedback output."""
import json
import math

import mujoco as mj
import numpy as np

from h7_modes import Maneuver
from r4_sim import R4


def place(sim, pitch_deg, vertical_speed=0.):
    root = sim.data.qpos
    root[2] = sim.initial_pos[2] + 2.
    mj.mju_axisAngle2Quat(root[3:7], np.array([0., 1., 0.]), math.radians(pitch_deg))
    sim.data.qvel[4] = vertical_speed
    mj.mj_forward(sim.model, sim.data)
    sim.ever_supported = True
    sim.read_contacts()


def run():
    results = []
    for pitch, expected in (
        (-89., None),
        (-90., 'Chassis reached horizontal'),
        (-91., 'Chassis reached horizontal'),
        (88., 'Left wheel reached hip height / Right wheel reached hip height'),
        (180., 'Chassis reached horizontal / Left wheel reached hip height / Right wheel reached hip height'),
    ):
        sim = R4()
        place(sim, pitch)
        rotation = sim.data.xmat[sim.root].reshape(3, 3)
        hip_z = sim.data.xpos[sim.root, 2] + sim.hip_body @ rotation[2]
        wheel_offset_mm = (sim.data.site_xpos[sim.wheel_sites, 2] - hip_z) * 1000.
        sim.feedback(0.)
        assert sim.balance_stop == expected, (pitch, sim.balance_stop)
        if expected:
            assert not sim.data.ctrl[:6].any()
            assert sim.data.xfrc_applied.any(), 'Physical gas spring forces must remain active'
        results.append(dict(pitch_deg=pitch, wheel_minus_hip_mm=wheel_offset_mm.tolist(),
                            stop=sim.balance_stop))

    # Test exactly one wheel at its own hip height while the chassis stays upright.
    sim = R4()
    sim.data.site_xpos[sim.wheel_sites[1], 2] = sim.data.xpos[sim.root, 2] + sim.hip_body[1, 2]
    sim.feedback(0.)
    assert sim.balance_stop == 'Right wheel reached hip height'
    results.append(dict(single_wheel_at_hip=True, stop=sim.balance_stop))

    sim = R4()
    place(sim, -89., -8.)
    sim.motor_state[:] = np.array([10., -12., 2., -8., 14., -2.])
    for request in sim.request_history:
        request[:] = 3.
    original_feedback_calls = sim.calls
    while not sim.balance_stop and sim.calls < 20:
        previous_motor = sim.motor_state.copy()
        sim.advance(0.)
    assert sim.balance_stop == 'Chassis reached horizontal'
    assert sim.balance_stop_time > 0. and sim.calls > original_feedback_calls
    assert all(not r.any() for r in sim.request_history)
    assert np.all(abs(sim.motor_state) <= abs(previous_motor))
    assert np.all(sim.motor_state * previous_motor >= 0.)
    first_applied = sim.data.ctrl[:6].copy()

    # Even if the pose returns upright, held commands and mode keys cannot rearm it.
    place(sim, 0.)
    sim.toggle_spin()
    sim.start_maneuver(Maneuver.CLIMB)
    assert not sim.spin_enabled and sim.maneuver == Maneuver.NONE
    for _ in range(50):
        sim.feedback(3., .8, 1.)
    assert sim.balance_stop and not sim.speed_ref and not sim.yaw_rate_ref
    assert np.max(abs(sim.data.ctrl[:6])) < .001
    final_applied = sim.data.ctrl[:6].copy()
    stop_time = sim.balance_stop_time
    sim.reset()
    assert sim.balance_stop is None and sim.balance_stop_time is None
    sim.advance(3.)
    assert sim.speed_ref > 0. and sim.calls == 1
    results.append(dict(dynamic_stop_s=stop_time, first_applied_nm=first_applied.tolist(),
                        after_50ms_nm=final_applied.tolist(), manual_reset=True))
    for result in results:
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    run()
