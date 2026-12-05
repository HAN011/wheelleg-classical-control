"""Contact-driven 20 cm step climb for the native R4 controller."""

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from h7_modes import Mode, Phase, Reference


STEP_HEIGHT = .20
STEP_DEPTH = .80
STEP_WIDTH = 1.
FLOOR, FACE, EDGE, DECK = range(4)
DECK_LOAD = 12.
DECK_HOLD_S = 1.
PARK_SPEED = .045


@dataclass(frozen=True)
class Climb20Config:
    speed: float
    extend_at: float
    extend_s: float
    swing_at: float
    swing_s: float
    hold_s: float
    return_s: float
    swing_deg: float
    face_swing_deg: float
    end_swing_deg: float
    high: float
    short: float
    climb_at: float
    tuck_s: float
    push: float
    pitch_deg: float
    leg_k: float
    leg_d: float
    moment_mix: float
    position_limit: float
    face_v: float
    switch_v: float
    reach_dist: float
    face_pitch_deg: float
    end_pitch_deg: float
    wheel_cap: float
    edge_length: float
    edge_push: float
    edge_switch_z: float
    restand_s: float
    boost_length: float
    rise_length_dz: float
    wall_radial_bias: float
    return_leg: float


def load_step_model(path):
    tree = ET.parse(path)
    for element in tree.findall('.//*[@file]'):
        element.set('file', str(path.parent / element.attrib['file']))
    tree.find(".//geom[@name='step']").set(
        'size', f'{STEP_DEPTH / 2} {STEP_WIDTH / 2} {STEP_HEIGHT / 2}')
    with tempfile.TemporaryDirectory() as directory:
        model_path = Path(directory) / 'r4_step.xml'
        tree.write(model_path)
        return mj.MjModel.from_xml_path(str(model_path))


def smooth(fraction):
    return fraction * fraction * (3. - 2. * fraction)


class Climb20:
    def __init__(self, config):
        self.config = config
        self.contacts = np.zeros((2, 4, 3))
        self.normals = np.zeros((2, 4))
        self.reset()

    def reset(self):
        self.stage = 'idle'
        self.stage_time = 0.
        self.face = np.zeros(2)
        self.heading = np.array([1., 0.])
        self.events = []
        self.wheel_effort = None
        self.deck_ticks = 0
        self.clear_contacts()

    @property
    def on_wall(self):
        return self.stage in ('rise', 'edge')

    @property
    def on_deck(self):
        return bool(np.all(self.contacts[:, DECK, 2] > DECK_LOAD))

    def start(self, sim, origin, yaw):
        self.heading = np.array([math.cos(yaw), math.sin(yaw)])
        self.face = np.asarray(origin) + self.config.reach_dist * self.heading
        center = self.face + (STEP_DEPTH / 2) * self.heading
        sim.data.mocap_pos[sim.step_mocap] = (*center, STEP_HEIGHT / 2)
        sim.data.mocap_quat[sim.step_mocap] = (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
        self.reference = (0., sim.nominal_length, 0., 0.)
        self.events.clear()
        self.deck_ticks = 0
        self.enter('approach', sim.data.time)

    def clear_contacts(self):
        self.contacts.fill(0.)
        self.normals.fill(0.)

    def observe_contact(self, wheel, on_step, position, normal, force, normal_force):
        if not on_step:
            region = FLOOR
        elif normal[2] >= .98 and (position[:2] - self.face) @ self.heading >= -.001:
            region = DECK
        elif normal[:2] @ self.heading < -.98 and position[2] < STEP_HEIGHT - .001:
            region = FACE
        else:
            region = EDGE
        self.contacts[wheel, region] += force
        self.normals[wheel, region] += normal_force

    def enter(self, stage, now):
        self.stage = stage
        self.stage_time = now
        self.last_reference = self.reference
        self.events.append((now, stage))

    def blend(self, goal, age, seconds):
        fraction = smooth(float(np.clip(age / seconds, 0., 1.)))
        return tuple(a + fraction * (b - a) for a, b in zip(self.last_reference, goal))

    def next_reference(self, sim):
        p = self.config
        now = sim.data.time
        elapsed = now - self.stage_time
        wheels = sim.data.site_xpos[sim.wheel_sites]
        progress = (wheels[:, :2] - self.face) @ self.heading
        gap = -progress.max() - sim.wheel_radius
        self.wheel_effort = None

        if self.stage == 'approach' and gap < p.extend_at:
            self.enter('extend', now)
        elif self.stage == 'extend' and gap < p.swing_at and elapsed >= p.extend_s * .90:
            self.enter('rear_swing', now)
        elif self.stage == 'rear_swing' and elapsed >= p.swing_s + p.hold_s:
            self.enter('contract_to_face', now)
        elif self.stage == 'contract_to_face' and (gap <= p.climb_at or np.any(self.normals[:, FACE:DECK] > 8.)):
            self.enter('rise', now)
        elif self.stage == 'rise' and np.all(wheels[:, 2] > p.edge_switch_z):
            self.enter('edge', now)
        elif self.stage == 'edge' and self.on_deck:
            self.enter('restand', now)
        elif self.stage == 'restand' and elapsed > .30 and progress.min() > .15:
            self.enter('park', now)
            sim.position_ref = sim.distance

        prior_phase_age = elapsed
        elapsed = now - self.stage_time
        phase, gain = Phase.CLIMB_DETECT, 'climb'
        if self.stage == 'approach':
            self.reference = (p.speed, sim.nominal_length, 0., 0.)
            phase, gain = Phase.READY, 'normal'
        elif self.stage == 'extend':
            self.reference = self.blend((p.speed, p.high, 0., math.radians(p.pitch_deg)), elapsed, p.extend_s)
        elif self.stage == 'rear_swing':
            self.reference = self.blend((p.speed, p.high, math.radians(p.swing_deg), 0.), elapsed, p.swing_s)
        elif self.stage == 'contract_to_face':
            goal = (p.face_v, p.return_leg, math.radians(p.face_swing_deg), math.radians(p.face_pitch_deg))
            self.reference = self.blend(goal, elapsed, p.return_s)
        elif self.stage == 'rise':
            goal = (p.face_v, p.short, math.radians(p.end_swing_deg), math.radians(p.end_pitch_deg))
            # Match the recorded transition command on the first tick of rise.
            speed, length, angle, pitch = self.blend(goal, prior_phase_age, p.tuck_s)
            wheel_z = float(np.mean(wheels[:, 2]))
            length = max(length, p.high + p.boost_length - p.rise_length_dz * (wheel_z - .060))
            self.reference = (speed, length, angle, pitch)
            self.wheel_effort = p.push
        elif self.stage == 'edge':
            self.reference = self.blend((p.switch_v, p.edge_length, 0., 0.), elapsed, .14)
            self.wheel_effort = p.edge_push
        else:
            gain = 'normal'
            if self.stage == 'restand':
                self.reference = self.blend((p.switch_v, sim.nominal_length, 0., 0.), elapsed, p.restand_s)
            else:
                self.reference = (0., sim.nominal_length, 0., 0.)
            sim.speed_ref = float(np.clip(sim.speed_ref, -.25, .25))
            sim.position_ref = sim.distance + float(np.clip(sim.position_ref - sim.distance, -.06, .06))

        speed, length, swing, pitch = self.reference
        return Reference(Mode.FOLLOW, phase, gain, speed, 0., 0., pitch, -swing, length, False, False)
