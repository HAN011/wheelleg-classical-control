"""Measure 90 rpm spin against a fixed world-frame trajectory and an upright body."""
import argparse
import json
import math

import numpy as np

import r4_sim
from h7_modes import Mode

WORLD_SPEED = .18
WORLD_ACCEL = .30
TARGET_RPM = -90.
CASES = {
    'stationary': (.259, 0., 0.),
    'forward': (.259, 1., 0.),
    'reverse': (.259, -1., 0.),
    'right': (.259, 0., -1.),
    'left': (.259, 0., 1.),
    'diagonal': (.259, 1., 1.),
    'low_stationary': (.175, 0., 0.),
    'low_forward': (.175, 1., 0.),
    'high_entry': (.315, 0., 0.),
    'high_forward': (.315, 1., 0.),
}

def rms(samples):
    return float(np.sqrt(np.mean(samples ** 2)))

def run(case, request_only):
    if request_only:
        r4_sim.SPIN_RATE = TARGET_RPM * math.tau / 60.
    sim = r4_sim.R4()
    height, forward, lateral = CASES[case]
    sim.leg_length_ref = height
    dt = r4_sim.FEEDBACK_DT
    for _ in range(2200):
        sim.advance(0.)
    sim.toggle_spin()
    origin = sim.data.xpos[sim.root, :2].copy()
    target_position = origin.copy()
    target_velocity = np.zeros(2)
    heading = np.array([math.cos(sim.spin_heading), math.sin(sim.spin_heading)])
    cross = np.array([-heading[1], heading[0]])
    target = forward * heading + lateral * cross
    target *= WORLD_SPEED / max(1., np.linalg.norm(target))
    direction = target / np.linalg.norm(target) if np.any(target) else heading

    records = []
    first_active_s = None
    safe_peak = 0.
    previous_yaw = sim.yaw
    for tick in range(14000):
        if sim.machine.mode == Mode.SPIN_CONTROL or request_only:
            if first_active_s is None:
                first_active_s = tick * dt
            if abs(sim.yaw_rate_ref) >= .80 * abs(TARGET_RPM) * math.tau / 60.:
                delta = target - target_velocity
                speed_step = WORLD_ACCEL * dt
                target_velocity += delta * min(1., speed_step / max(np.linalg.norm(delta), 1e-12))
            target_position += target_velocity * dt
        sim.advance(forward * r4_sim.DRIVE_SPEED, lateral * r4_sim.TURN_RATE)
        assert sim.balance_stop is None, (case, tick, sim.balance_stop)
        if first_active_s is not None:
            safe_peak = max(safe_peak, sim.leg_length)
        position = sim.data.xpos[sim.root, :2]
        velocity = sim.data.qvel[:2]
        yaw_rpm = math.remainder(sim.yaw - previous_yaw, math.tau) / dt * 60. / math.tau
        previous_yaw = sim.yaw
        records.append((yaw_rpm, np.linalg.norm(position - target_position),
                        np.linalg.norm(velocity - target_velocity), math.degrees(sim.pitch),
                        math.degrees(sim.roll), velocity @ direction, np.linalg.norm(position - origin),
                        sim.leg_length))
    steady = np.asarray(records)[-5000:]
    report = dict(case=case, requested_height_m=height, profile='request_only' if request_only else 'optimized',
                  world_target_speed_mps=float(np.linalg.norm(target)), first_active_s=first_active_s,
                  yaw_rpm_mean=float(steady[:,0].mean()), yaw_rpm_mae=float(np.mean(abs(steady[:,0]-TARGET_RPM))),
                  position_rms_m=rms(steady[:,1]), speed_rms_mps=rms(steady[:,2]), pitch_rms_deg=rms(steady[:,3]),
                  roll_rms_deg=rms(steady[:,4]), along_speed_mps=float(steady[:,5].mean()),
                  net_displacement_m=float(steady[-1,6]), actual_leg_mean_m=float(steady[:,7].mean()),
                  peak_leg_during_spin_m=safe_peak, invalid_vmc_ticks=sim.vmc_invalid_ticks,
                  peak_nonwheel_n=sim.peak_nonwheel, peak_closure_mm=1000. * sim.peak_closure,
                  gimbal_aim_error_deg=math.degrees(sim.gimbal_aim_error))
    sim.toggle_spin()
    aligned_since = None
    for tick in range(3500):
        sim.advance(0.)
        assert sim.balance_stop is None, (case, 'exit', sim.balance_stop)
        alignment = math.degrees(math.remainder(sim.gimbal_yaw - sim.yaw, math.tau))
        if sim.machine.mode == Mode.FOLLOW and abs(alignment) < 2. and abs(sim.yaw_rate) < .25:
            if aligned_since is None:
                aligned_since = (tick + 1) * dt
        else:
            aligned_since = None
    report['exit_yaw_rpm'] = sim.yaw_rate * 60. / math.tau
    report['exit_follow'] = sim.machine.mode == Mode.FOLLOW
    report['exit_alignment_deg'] = alignment
    report['exit_settling_s'] = aligned_since
    if not request_only:
        assert abs(report['yaw_rpm_mean'] - TARGET_RPM) < 1., report
        assert aligned_since is not None and aligned_since < 2., report
        assert report['peak_nonwheel_n'] == 0 and report['invalid_vmc_ticks'] == 0, report
        if np.any(target):
            assert report['along_speed_mps'] > .13 and report['speed_rms_mps'] < .12, report
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', choices=tuple(CASES))
    parser.add_argument('--request-only', action='store_true')
    args = parser.parse_args()
    for case in args.cases or CASES:
        print(json.dumps(run(case, args.request_only), allow_nan=False), flush=True)
