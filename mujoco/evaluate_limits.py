"""Verify clearance at the minimum manual leg command."""
import json
import math
import sys

import mujoco as mj
import numpy as np

from r4_sim import DRIVE_SPEED, LENGTH_RANGE, R4, SPIN_RATE


def evaluate(case):
    sim = R4()
    nonwheel_geoms = [g for g in np.flatnonzero(sim.model.geom_group == 3) if g not in sim.wheel_geoms]
    clearance = math.inf
    aim_peak = 0.
    minimum_actual = math.inf
    speeds = []
    yaws = []
    spinning = case in ('spin', 'spin_move')
    duration = 17000 if case in ('forward', 'reverse') else 13500
    for tick in range(duration):
        if spinning and tick in (4450, 10800):
            sim.toggle_spin()
        command = 0.
        if tick >= 4450:
            if case == 'forward' or (case == 'spin_move' and tick < 10800):
                command = DRIVE_SPEED
            if case == 'reverse':
                command = -DRIVE_SPEED
        sim.advance(command, lift=-1 if 1100 <= tick < 4300 else 0)
        if tick >= 4200:
            minimum_actual = min(minimum_actual, sim.leg_length)
            if tick % 20 == 0:
                clearance = min(clearance, *(mj.mj_geomDistance(sim.model, sim.data, sim.floor, g, .15, None)
                                              for g in nonwheel_geoms))
        aim_peak = max(aim_peak, math.degrees(sim.gimbal_aim_error))
        if tick >= duration - 1000:
            speeds.append(sim.actual)
        if 9500 <= tick < 10800:
            yaws.append(sim.yaw_rate)
    report = dict(case=case, leg_target_m=sim.leg_length_ref, min_actual_leg_m=minimum_actual,
                  sampled_min_clearance_mm=clearance * 1000., nonwheel_contact_peak_n=sim.peak_nonwheel,
                  closure_mm=sim.peak_closure * 1000., mean_final_speed_mps=float(np.mean(speeds)),
                  spin_yaw_rate_rad_s=float(np.mean(yaws)) if spinning else None,
                  gimbal_peak_aim_error_deg=aim_peak)
    assert sim.leg_length_ref == LENGTH_RANGE[0] and sim.peak_nonwheel == 0 and clearance > 0, report
    if spinning:
        assert abs(report['spin_yaw_rate_rad_s'] - SPIN_RATE) < .15 and aim_peak < 1., report
        assert sim.gimbal_target is None, report
    elif case in ('forward', 'reverse'):
        speed = DRIVE_SPEED if case == 'forward' else -DRIVE_SPEED
        assert abs(report['mean_final_speed_mps'] - speed) < .08, report
    return report


if __name__ == '__main__':
    for name in sys.argv[1:] or ('standing', 'forward', 'reverse', 'spin', 'spin_move'):
        print(json.dumps(evaluate(name), allow_nan=False), flush=True)
