"""Replay the fixed 20 cm torque-controlled climb from the initial standing pose."""

import argparse
from dataclasses import replace
import json
import math

import mujoco as mj
import numpy as np

from build_model import FEEDBACK_DT, ROOT, read
from climb20 import Climb20Config, DECK, EDGE, FACE
from h7_modes import Maneuver, Phase
from r4_sim import R4


def run(config, *, initial_yaw_deg=0.):
    sim = R4(climb20_config=config)
    climb = sim.climb20
    mj.mju_axisAngle2Quat(sim.data.qpos[3:7], np.array([0., 0., 1.]), math.radians(initial_yaw_deg))
    mj.mj_forward(sim.model, sim.data)
    first = {}
    deck_hold = max_step_loss = 0.
    loss = max_loss = clipped = jump_ticks = 0
    gains = set()
    impulse = 0.
    outcome = 'Timeout'
    for _ in range(round(22. / FEEDBACK_DT)):
        if sim.data.time >= .85 and not climb.events:
            sim.start_maneuver(Maneuver.CLIMB, climb_pose=((0., 0.), 0.))
            if sim.maneuver != Maneuver.CLIMB:
                raise RuntimeError(sim.maneuver_result)
        try:
            sim.advance(0.)
        except RuntimeError as error:
            outcome = str(error)
            break
        clipped += int(sim.clipped)
        jump_ticks += int(Phase.JUMP_CONTRACT <= sim.phase <= Phase.JUMP_FINISH)
        impulse += sim.nonwheel * FEEDBACK_DT
        deck_hold = max(deck_hold, climb.deck_time)
        if sim.maneuver == Maneuver.CLIMB:
            gains.add(sim.gain)
        max_step_loss = max(max_step_loss, climb.contact_loss)
        for region, name in ((FACE, 'face'), (EDGE, 'edge'), (DECK, 'deck')):
            if np.any(climb.normals[:, region] > 1.):
                first.setdefault(name, sim.data.time)
        if climb.on_deck:
            first.setdefault('both_on_deck', sim.data.time)
        if sim.nonwheel > 1.:
            first.setdefault('nonwheel', sim.data.time)
        if climb.events:
            loss = loss + 1 if not np.any(climb.normals > 1.) else 0
            max_loss = max(max_loss, loss)
        if sim.balance_stop or sim.maneuver_result:
            outcome = sim.balance_stop or sim.maneuver_result
            break
    return {
        'outcome': outcome,
        'events': climb.events,
        'first_contact_s': first,
        'peak_nonwheel_n': sim.peak_nonwheel,
        'nonwheel_impulse_ns': impulse,
        'peak_closure_m': sim.peak_closure,
        'simultaneous_wheel_unload_ms': max_loss * FEEDBACK_DT * 1000.,
        'longest_loss_of_bilateral_step_contact_ms': max_step_loss * 1000.,
        'deck_hold_s': deck_hold,
        'recovery_s': climb.recovery_s,
        'gains': sorted(gains),
        'clipped_ticks': clipped,
        'vmc_invalid_ticks': sim.vmc_invalid_ticks,
        'jump_ticks': jump_ticks,
        'elapsed_s': sim.data.time,
        'native_ticks': sim.steps,
        'feedback_ticks': sim.calls,
        'final_forward_speed_mps': sim.actual,
        'final_pitch_deg': math.degrees(sim.pitch),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yaw-deg', type=float, default=0.)
    parser.add_argument('--distance-m', type=float, help='Override the initial distance to the step face')
    args = parser.parse_args()
    config = Climb20Config(**read(ROOT / 'climb20.json'))
    if args.distance_m is not None:
        config = replace(config, reach_dist=args.distance_m)
    print(json.dumps(run(config, initial_yaw_deg=args.yaw_deg), indent=2))
