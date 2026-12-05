"""Verify R4 MuJoCo mode transitions and physical outcomes on the 1 ms port."""
import json
import math

import numpy as np

from h7_modes import Maneuver, Mode, Phase
from r4_sim import DRIVE_SPEED, FEEDBACK_DT, R4, SPIN_RATE, TURN_RATE


def simulate(case):
    sim = R4()
    spinning = case in ('spin', 'spin_stationary')
    frames = 15000 if case in ('forward', 'reverse') else 12000 if spinning else 7400
    phases = []
    gains = set()
    peak_clearance = 0.
    flight_ticks = 0
    stable_ticks = 0
    speeds = []
    yaw_travel = 0.
    last_yaw = 0.
    spin_origin = None
    spin_distance = 0.
    aim_peak = 0.
    aim_squared = 0.
    aim_frames = 0
    body_rates = []
    aim_targets = set()
    original_height = raised_height = lowered_height = 0.
    for frame in range(frames):
        if frame == 1200:
            if case == 'climb':
                sim.start_maneuver(Maneuver.CLIMB)
            if case in ('jump', 'reverse_jump'):
                sim.start_maneuver(Maneuver.MOVING_JUMP, -1 if case == 'reverse_jump' else 1)
            if spinning:
                spin_origin = sim.data.xpos[sim.root, :2].copy()
                sim.toggle_spin()
        if spinning and frame == 9000:
            sim.toggle_spin()
        speed = 0.
        turn = 0.
        # Start below the high-speed ceiling to exercise both height directions.
        lift = -1. if case == 'spin' and 500 <= frame < 1200 else 0.
        if case == 'forward' and frame >= 1200:
            speed = DRIVE_SPEED
        if case == 'reverse' and frame >= 1200:
            speed = -DRIVE_SPEED
        if case == 'reverse_jump' and 500 <= frame < 1200:
            speed = -.12
        if case == 'spin' and 1200 <= frame < 8000:
            speed = DRIVE_SPEED
            turn = TURN_RATE if frame >= 6200 else 0.
            lift = 1. if 2800 <= frame < 4000 else -1. if 4400 <= frame < 5900 else 0.
        sim.advance(speed, turn, lift)
        assert sim.balance_stop is None, (case, frame, sim.balance_stop)
        if not phases or phases[-1] != sim.phase.name:
            phases.append(sim.phase.name)
        gains.add(sim.gain)
        if case in ('jump', 'reverse_jump') and sim.machine.jump_lifted and not sim.jump_landed:
            flight_ticks += 1
            peak_clearance = max(peak_clearance, float(
                sim.data.site_xpos[sim.wheel_sites, 2].min() - sim.wheel_radius))
        if sim.maneuver_result.endswith('complete'):
            stable = (abs(sim.pitch) < .12 and abs(sim.roll) < .12
                      and np.all(sim.wheel_support > 3.))
            stable_ticks = stable_ticks + 1 if stable else 0
        if frame >= frames - 1000:
            speeds.append(sim.actual)
        if sim.gimbal_target is not None:
            aim_peak = max(aim_peak, sim.gimbal_aim_error)
            aim_squared += sim.gimbal_aim_error ** 2
            aim_frames += 1
            aim_targets.add(tuple(sim.gimbal_target))
        if spinning and 1200 <= frame < 9000:
            assert sim.gimbal_target is not None
            if frame >= 7000:
                body_rates.append(sim.yaw_rate)
            yaw_travel += math.remainder(sim.yaw - last_yaw, math.tau)
            spin_distance = float(np.linalg.norm(sim.data.xpos[sim.root, :2] - spin_origin))
        last_yaw = sim.yaw
        if case == 'spin':
            if frame == 2799:
                original_height = sim.leg_length
            if frame == 4399:
                raised_height = sim.leg_length
            if frame == 6199:
                lowered_height = sim.leg_length
    assert sim.steps == sim.calls == frames
    assert math.isclose(sim.data.time, frames * FEEDBACK_DT, abs_tol=1e-8)
    report = dict(case=case, time_s=sim.data.time, physics_ticks=sim.steps,
                  pc_ticks=sim.calls, lqr_ticks=sim.calls, gains=sorted(gains), phases=phases,
                  peak_nonwheel_n=sim.peak_nonwheel, peak_closure_mm=sim.peak_closure * 1000,
                  mean_final_speed_mps=float(np.mean(speeds)), vmc_invalid_ticks=sim.vmc_invalid_ticks,
                  outcome=sim.maneuver_result)
    if case in ('forward', 'reverse'):
        assert abs(report['mean_final_speed_mps'] - (3. if case == 'forward' else -3.)) < .05, report
    elif case in ('jump', 'reverse_jump'):
        required = [phase.name for phase in (Phase.JUMP_CONTRACT, Phase.JUMP_EXTEND,
                                             Phase.JUMP_AIR_TUCK, Phase.JUMP_LAND, Phase.JUMP_FINISH)]
        assert all(phase in phases for phase in required), report
        assert sim.jump_landed and sim.maneuver_result == 'Jump complete', report
        assert flight_ticks >= 20 and peak_clearance > 0 and stable_ticks >= 500, report
        report.update(peak_two_wheel_clearance_m=peak_clearance, measured_flight_s=flight_ticks * FEEDBACK_DT,
                      first_wheel_handoff=sim.jump_landed, stable_final_s=stable_ticks * FEEDBACK_DT)
    elif case == 'climb':
        required = [phase.name for phase in (Phase.CLIMB_DETECT, Phase.CLIMB_EXTEND,
                                             Phase.CLIMB_CONTRACT, Phase.CLIMB_RESTAND)]
        assert all(phase in phases for phase in required) and stable_ticks >= 500, report
        assert sim.maneuver_result == 'Climb complete' and sim.on_step, report
        report.update(two_wheels_on_step=sim.on_step, stable_final_s=stable_ticks * FEEDBACK_DT)
    elif spinning:
        report.update(spin_yaw_deg=math.degrees(yaw_travel), spin_displacement_m=spin_distance,
                      leg_before_m=original_height, leg_raised_m=raised_height, leg_lowered_m=lowered_height,
                      final_yaw_rate_rad_s=sim.yaw_rate,
                      body_mean_yaw_rate_rad_s=float(np.mean(body_rates)),
                      body_std_yaw_rate_rad_s=float(np.std(body_rates)),
                      gimbal_peak_aim_error_deg=math.degrees(aim_peak),
                      gimbal_rms_aim_error_deg=math.degrees(math.sqrt(aim_squared / max(1, aim_frames))),
                      gimbal_lock_s=aim_frames * FEEDBACK_DT)
        assert 'spin' in gains and abs(yaw_travel) > math.tau, report
        assert len(aim_targets) == 1 and report['gimbal_peak_aim_error_deg'] < 1., report
        assert abs(report['body_mean_yaw_rate_rad_s'] - SPIN_RATE) < .3, report
        assert sim.machine.mode == Mode.FOLLOW and abs(sim.yaw_rate) < .25, report
        assert sim.gimbal_target is None, report
        if case == 'spin':
            assert spin_distance > .2, report
            assert raised_height - original_height > .02 and raised_height - lowered_height > .02, report
    return report


if __name__ == '__main__':
    import sys

    for name in sys.argv[1:] or ('forward', 'reverse', 'jump', 'reverse_jump', 'climb', 'spin', 'spin_stationary'):
        print(json.dumps(simulate(name), allow_nan=False), flush=True)
