"""Four-stage, contact-gated climb for the native R4 controller."""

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
STAGES = {
    'detect': (Phase.CLIMB_DETECT, 8.),
    'contact': (Phase.CLIMB_EXTEND, 5.),
    'tuck': (Phase.CLIMB_CONTRACT, 3.),
    'restand': (Phase.CLIMB_RESTAND, 4.),
}
CONTACT_LOAD = 8.
CONTACT_HOLD_S = .015
STEP_CONTACT_LOSS_S = .050
DECK_LOAD = 12.
DECK_HOLD_S = .025
STABLE_HOLD_S = .50
POSITION_LIMIT = .12
TUCK_KNOT_FRACTION = 1.60 / 2.45


@dataclass(frozen=True)
class Climb20Config:
    reach_dist: float
    detect_gap: float
    detect_speed: float
    contact_speed: float
    contact_length: float
    contact_swing_deg: float
    contact_s: float
    tuck_speed: float
    tuck_s: float
    tuck_retreat: float
    tuck_lower: float
    deck_center: float
    centered_length: float
    restand_s: float
    leg_k: float
    leg_d: float
    tuck_leg_k: float | None = None
    tuck_leg_d: float | None = None
    tuck_swing_k: float = 40.
    tuck_swing_d: float = 2.
    tuck_knot_fraction: float = TUCK_KNOT_FRACTION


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
    u = min(1., max(0., fraction))
    return u * u * u * (10. + u * (-15. + 6. * u))


class Climb20:
    def __init__(self, config):
        self.config = config
        self.contacts = np.zeros((2, 4, 3))
        self.normals = np.zeros((2, 4))
        self.heading = np.zeros(2)
        self.face = np.zeros(2)
        self.reset()

    def reset(self):
        self.stage = None
        self.events = []
        self.stage_time = 0.
        self.contact_time = self.deck_time = self.stable_time = 0.
        self.contact_loss = 0.
        self.first_deck_s = self.recovery_s = None
        self.clear_contacts()

    @property
    def on_deck(self):
        return bool(np.all(self.contacts[:, DECK, 2] > DECK_LOAD))

    def start(self, sim, origin, yaw):
        self.reset()
        self.heading[:] = math.cos(yaw), math.sin(yaw)
        self.face[:] = np.asarray(origin) + self.config.reach_dist * self.heading
        center = self.face + (STEP_DEPTH / 2.) * self.heading
        sim.data.mocap_pos[sim.step_mocap] = (*center, STEP_HEIGHT / 2.)
        sim.data.mocap_quat[sim.step_mocap] = (math.cos(yaw / 2.), 0., 0., math.sin(yaw / 2.))
        self.reference = (0., sim.leg_length, 0., 0.)
        self.enter('detect', sim.data.time)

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

    def blend(self, goal, fraction):
        weight = smooth(fraction)
        return tuple(a + weight * (b - a) for a, b in zip(self.last_reference, goal))

    def tuck_reference(self, sim, fraction):
        """Track the riser, round the nosing, and center the wheels over the tread."""
        p = self.config
        radius = sim.wheel_radius
        riser = STEP_HEIGHT - radius
        edge = radius * math.pi / 2.
        to_tuck = riser + radius * math.radians(35.)
        to_center = riser + edge + p.deck_center
        _, length, swing, _ = self.last_reference
        start_x = -radius + length * math.sin(swing)
        start_z = radius + length * math.cos(swing)
        tucked_x = start_x - p.tuck_retreat
        tucked_z = start_z - p.tuck_lower
        centered_z = STEP_HEIGHT + radius + p.centered_length

        if fraction < p.tuck_knot_fraction:
            u = smooth(fraction / p.tuck_knot_fraction)
            distance = u * to_tuck
            body_x = start_x + (tucked_x - start_x) * u
            body_z = start_z + (tucked_z - start_z) * u
        else:
            u = smooth((fraction - p.tuck_knot_fraction) / (1. - p.tuck_knot_fraction))
            distance = to_tuck + (to_center - to_tuck) * u
            body_x = tucked_x + (p.deck_center - tucked_x) * u
            body_z = tucked_z + (centered_z - tucked_z) * u

        if distance <= riser:
            x, z = -radius, radius + distance
        elif distance < riser + edge:
            angle = (distance - riser) / radius
            x, z = -radius * math.cos(angle), STEP_HEIGHT + radius * math.sin(angle)
        else:
            x, z = distance - riser - edge, STEP_HEIGHT + radius

        dx, dz = x - body_x, z - body_z
        braking = smooth((distance - riser - edge) / p.deck_center)
        return (p.tuck_speed * (1. - braking), math.hypot(dx, dz), math.atan2(-dx, -dz), 0.)

    def next_reference(self, sim):
        p = self.config
        now = sim.data.time
        wheel_x = (sim.data.site_xpos[sim.wheel_sites, :2] - self.face) @ self.heading
        if self.stage == 'detect':
            if -wheel_x.max() - sim.wheel_radius <= p.detect_gap:
                self.enter('contact', now)
        elif self.stage == 'contact' and self.contact_time >= CONTACT_HOLD_S:
            self.enter('tuck', now)
            sim.position_ref = sim.distance
        elif (self.stage == 'tuck' and now - self.stage_time >= p.tuck_s
              and self.deck_time >= DECK_HOLD_S
              and min(wheel_x) >= p.deck_center - .010):
            self.enter('restand', now)
            sim.position_ref = sim.distance

        age = now - self.stage_time
        if self.stage == 'detect':
            self.reference = (p.detect_speed, sim.nominal_length, 0., 0.)
        elif self.stage == 'contact':
            goal = (p.contact_speed, p.contact_length, math.radians(p.contact_swing_deg), 0.)
            self.reference = self.blend(goal, age / p.contact_s)
        elif self.stage == 'tuck':
            self.reference = self.tuck_reference(sim, age / p.tuck_s)
        else:
            self.reference = self.blend((0., sim.nominal_length, 0., 0.), age / p.restand_s)

        speed, length, swing, pitch = self.reference
        phase, _ = STAGES[self.stage]
        return Reference(Mode.FOLLOW, phase, 'normal', speed, 0., 0., pitch, -swing,
                         length, False, False)

    def after_step(self, sim, dt):
        now = sim.data.time
        age = now - self.stage_time
        if self.stage == 'contact':
            touching = np.all(self.normals[:, FACE:DECK].sum(axis=1) > CONTACT_LOAD)
            self.contact_time = self.contact_time + dt if touching else 0.
        if self.stage in ('tuck', 'restand'):
            bilateral = np.all(self.normals[:, FACE:].sum(axis=1) > 1.)
            self.contact_loss = 0. if bilateral else self.contact_loss + dt
            if self.contact_loss >= STEP_CONTACT_LOSS_S:
                sim.finish_maneuver(f'Climb lost bilateral step contact in {self.stage}')
                return
            if self.on_deck and self.first_deck_s is None:
                self.first_deck_s = now
            self.deck_time = self.deck_time + dt if self.on_deck else 0.
        if self.stage == 'restand':
            d = sim.data
            rotation = d.xmat[sim.root].reshape(3, 3)
            pitch = math.atan2(-rotation[2, 0], rotation[2, 2])
            roll = math.atan2(rotation[2, 1], rotation[2, 2])
            legs = ((d.site_xpos[sim.wheel_sites] - d.xpos[sim.root]) @ rotation)[:, [0, 2]] - sim.hip
            standing = np.all(abs(np.linalg.norm(legs, axis=1) - sim.nominal_length) <= .012)
            steady = (self.on_deck and age >= self.config.restand_s and standing
                      and abs(pitch) <= math.radians(5.) and abs(roll) <= math.radians(3.)
                      and np.linalg.norm(d.qvel[:2]) <= .05 and np.linalg.norm(d.qvel[3:6]) <= .25)
            self.stable_time = self.stable_time + dt if steady else 0.
            if self.stable_time >= STABLE_HOLD_S:
                self.recovery_s = now - self.stable_time + dt - self.first_deck_s
                sim.finish_maneuver('Climb complete')
                return
        _, timeout = STAGES[self.stage]
        if age > timeout:
            sim.finish_maneuver(f'Climb timed out in {self.stage}')
