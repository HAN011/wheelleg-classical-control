"""Replay the flat-ground jump candidates at a steady commanded driving speed."""
import argparse
import json
import math

import numpy as np

from h7_modes import JUMP_EXTENSION_LENGTH, JUMP_PRELOAD_LENGTH, Maneuver, Phase
import r4_sim

DT = r4_sim.FEEDBACK_DT
SUPPORT_N = 3.
DRIVE_SETTLE_S = 1.5
MAX_INITIAL_MEAN_SPEED_ERROR_MPS = .05
OBSERVATION_S = 3.5


def signed_speed(sim):
    forward_world = sim.data.xmat[sim.root, [0, 3, 6]]
    return float(forward_world @ sim.data.qvel[:3])


def state(sim):
    data = sim.data
    rotation = data.xmat[sim.root].reshape(3, 3)
    leg_xz = ((data.site_xpos[sim.wheel_sites] - data.xpos[sim.root]) @ rotation)[:, r4_sim.XZ]
    return {
        'speed_mps': signed_speed(sim),
        'speed_reference_mps': sim.speed_ref,
        'leg_lengths_m': np.linalg.norm(leg_xz - sim.hip, axis=1).tolist(),
        'wheel_support_n': sim.wheel_support.tolist(),
    }


def drive_to_target(speed):
    sim = r4_sim.R4()
    for _ in range(round(.6 / DT)):
        sim.advance(0.)
    settle_steps = math.ceil((abs(speed) / r4_sim.RAMP + DRIVE_SETTLE_S) / DT)
    speeds = []
    for tick in range(settle_steps):
        sim.advance(speed)
        if tick >= settle_steps - round(.25 / DT):
            speeds.append(signed_speed(sim))
    assert math.isclose(sim.speed_ref, speed, abs_tol=1e-8), (sim.speed_ref, speed)
    mean_speed = float(np.mean(speeds))
    assert abs(mean_speed - speed) <= MAX_INITIAL_MEAN_SPEED_ERROR_MPS, (mean_speed, speeds[-1], speed)
    return sim, {
        **state(sim), 'steady_mean_speed_mps': mean_speed,
        'steady_speed_mae_mps': float(np.mean(np.abs(np.array(speeds) - speed))),
        'simulation_time_s': sim.data.time,
    }


def replay(sim, command_speed, trigger):
    d, m = sim.data, sim.model
    wheels = sim.wheel_geoms
    radius, half_width = m.geom_size[wheels, :2].T
    floor_z = d.geom_xpos[sim.floor, 2]
    phase = sim.phase
    phase_changes = {}
    prior_loss = None
    liftoff = None
    first_touch = None
    reached_support_in_extension = False
    current_peak_clearance = 0.
    peak_clearance = None
    completion_s = None
    fault = None
    peak_nonwheel = 0.
    sim.peak_closure = 0.
    invalid_before = sim.vmc_invalid_ticks
    final_speeds = []
    stable_ticks = 0
    total_steps = round(OBSERVATION_S / DT)

    sim.start_maneuver(Maneuver.MOVING_JUMP, jump_speed_mps=command_speed)
    accepted = sim.maneuver == Maneuver.MOVING_JUMP

    for tick in range(1, total_steps + 1):
        supported_before_step = bool(np.any(sim.wheel_support > SUPPORT_N))
        try:
            sim.advance(command_speed)
        except RuntimeError as error:
            fault = str(error)
            break
        now = tick * DT
        supported = bool(np.any(sim.wheel_support > SUPPORT_N))
        if sim.phase != phase and completion_s is None:
            phase_changes[sim.phase.name] = {'time_s': now, **state(sim)}
            phase = sim.phase
        if sim.phase == Phase.JUMP_EXTEND:
            reached_support_in_extension |= supported_before_step or supported
        if completion_s is None:
            peak_nonwheel = max(peak_nonwheel, sim.nonwheel)
            if not supported:
                if prior_loss is None:
                    prior_loss = {
                        'time_s': now, 'phase': sim.phase.name,
                        'supported_during_extension': reached_support_in_extension,
                        **state(sim),
                    }
                    current_peak_clearance = 0.
                axis_z = abs(d.geom_xmat[wheels, 8])
                extent = radius * np.sqrt(np.maximum(0., 1. - axis_z**2)) + half_width * axis_z
                gap = d.geom_xpos[wheels, 2] - floor_z - extent
                current_peak_clearance = max(current_peak_clearance, float(gap.min()))
                if sim.machine.jump_lifted and liftoff is None:
                    liftoff = prior_loss
                if liftoff is not None and first_touch is None:
                    peak_clearance = current_peak_clearance
            else:
                if liftoff is not None and first_touch is None:
                    first_touch = {'time_s': now, **state(sim)}
                prior_loss = None
            if sim.maneuver_result:
                completion_s = now
        if tick > total_steps - round(.5 / DT):
            final_speeds.append(signed_speed(sim))
            stable_ticks += bool(
                abs(sim.pitch) < .12 and abs(sim.roll) < .12 and np.all(sim.wheel_support > SUPPORT_N))

    valid_launch = bool(liftoff and liftoff['phase'] == 'JUMP_EXTEND'
                        and liftoff['supported_during_extension'])
    stable_recovery = len(final_speeds) == round(.5 / DT) == stable_ticks
    final_speed = float(np.mean(final_speeds)) if final_speeds else None
    track_recovered = stable_recovery and abs(final_speed - command_speed) <= .10
    return {
        'preload_target_cm': 100 * JUMP_PRELOAD_LENGTH,
        'extension_target_cm': 100 * JUMP_EXTENSION_LENGTH,
        'settle_after_ramp_s': DRIVE_SETTLE_S, 'physics_dt_s': r4_sim.DT, 'feedback_dt_s': DT,
        'physics_ticks': sim.steps, 'feedback_ticks': sim.calls,
        'command_mps': command_speed, 'jump_accepted': accepted, 'trigger': trigger,
        'phases': phase_changes, 'liftoff': liftoff, 'first_wheel_recontact': first_touch,
        'peak_both_wheel_clearance_m': peak_clearance, 'reported_result': sim.maneuver_result,
        'controller_completion_s': completion_s,
        'vmc_invalid_steps': sim.vmc_invalid_ticks - invalid_before, 'fault': fault,
        'peak_nonwheel_force_n': peak_nonwheel, 'peak_closure_mm': 1000 * sim.peak_closure,
        'final_half_second_stable_ticks': stable_ticks, 'final_half_second_mean_speed_mps': final_speed,
        'valid_launch': valid_launch, 'stable_recovery': stable_recovery,
        'recovered_speed_tracking': track_recovered,
        'passed': bool(accepted and valid_launch and first_touch and peak_clearance is not None
                       and sim.maneuver_result == 'Jump complete' and fault is None
                       and sim.vmc_invalid_ticks == invalid_before and track_recovered),
    }


def main():
    global DRIVE_SETTLE_S, MAX_INITIAL_MEAN_SPEED_ERROR_MPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('speed', type=float)
    parser.add_argument('settle', type=float)
    args = parser.parse_args()
    DRIVE_SETTLE_S = args.settle
    MAX_INITIAL_MEAN_SPEED_ERROR_MPS = .05 if args.settle == 1.5 else .08
    sim, trigger = drive_to_target(args.speed)
    print(json.dumps(replay(sim, args.speed, trigger), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
