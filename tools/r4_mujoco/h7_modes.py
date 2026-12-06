"""H7 chassis command and maneuver state machines for the CSL controller."""
from dataclasses import dataclass
from enum import IntEnum
import math


JUMP_PRELOAD_LENGTH = .196
JUMP_PRELOAD_RAMP_S = .180
JUMP_EXTENSION_LENGTH = .342


class Mode(IntEnum):
    STOP = 0
    FOLLOW = 1
    SPIN = 2
    BALANCELESS = 3
    UNKNOWN = 4
    SPIN_CONTROL = 5
    SPIN_STOP = 6
    SPIN_DANCE = 7
    SIDEWAYS_L = 8


class Maneuver(IntEnum):
    NONE = 0
    CLIMB = 1
    FLY = 2
    MOVING_JUMP = 3


class Phase(IntEnum):
    READY = 0
    CLIMB_DETECT = 1
    CLIMB_EXTEND = 2
    CLIMB_CONTRACT = 3
    CLIMB_RESTAND = 4
    JUMP_CONTRACT = 5
    JUMP_EXTEND = 6
    JUMP_AIR_TUCK = 7
    JUMP_LAND = 8
    JUMP_FINISH = 9


@dataclass(frozen=True)
class Command:
    mode: Mode = Mode.FOLLOW
    maneuver: Maneuver = Maneuver.NONE
    speed: float = 0.
    lateral_speed: float = 0.
    yaw: float = 0.
    spin_rate: float = -3.
    leg_length: float | None = None
    dance: bool = False


@dataclass(frozen=True)
class Sensors:
    yaw: float
    yaw_rate: float
    pitch: float
    roll: float
    lengths: tuple[float, float]
    swing: tuple[float, float]
    wheel_contact: tuple[bool, bool]
    obstruction_force: float
    on_step: bool = False


@dataclass(frozen=True)
class Reference:
    mode: Mode
    phase: Phase
    gain: str
    speed: float
    yaw: float
    yaw_rate: float
    pitch: float
    swing: float
    length: float
    airborne: bool
    falling: bool


def angle_error(target, current):
    return math.remainder(target - current, 2. * math.pi)


class ModeController:
    def __init__(self, nominal_length, dt=.005):
        self.dt = dt
        self.nominal = nominal_length
        self.mode = Mode.STOP
        self.phase = Phase.READY
        self.pending = Maneuver.NONE
        self.last_maneuver = Maneuver.NONE
        self.spin_rate = 0.
        self.phase_age = 0.
        self.fall_timer = 0.
        self.off_ground_seconds = 0
        self.grounded_seconds = 0
        self.completed_climb = False
        self.completed_jump = False
        self.jump_lifted = False
        self.jump_preload_start_length = nominal_length
        self.fly_landing_timer = 0.

    def transition(self, phase):
        self.phase = phase
        self.phase_age = 0.

    def step(self, command, sensors):
        requested = command.mode
        if requested == Mode.UNKNOWN:
            requested = Mode.STOP
        if requested == Mode.SPIN_DANCE:
            requested = Mode.SPIN
        spinning = (Mode.SPIN, Mode.SPIN_CONTROL)
        if requested == Mode.FOLLOW and (self.mode in spinning or self.mode == Mode.SPIN_STOP):
            requested = Mode.SPIN_STOP if abs(sensors.yaw_rate) >= 2. else Mode.FOLLOW
        self.mode = requested
        is_spin = self.mode in (*spinning, Mode.SPIN_STOP)
        if self.mode in spinning:
            alpha = 1. - math.exp(-self.dt / 1.)
            self.spin_rate += alpha * (command.spin_rate - self.spin_rate)
        elif self.mode == Mode.SPIN_STOP:
            self.spin_rate *= math.exp(-self.dt / .5)
        else:
            self.spin_rate = 0.
        if not any(sensors.wheel_contact):
            self.off_ground_seconds += self.dt
            self.grounded_seconds = 0
        else:
            self.off_ground_seconds = 0
            self.grounded_seconds += self.dt
        airborne = self.off_ground_seconds >= .020
        if command.maneuver == Maneuver.FLY and airborne:
            self.fly_landing_timer = .35
        else:
            self.fly_landing_timer = max(0., self.fly_landing_timer - self.dt)
        leg_length = self.nominal if command.leg_length is None else command.leg_length
        swing, pitch, speed = 0., 0., command.speed
        yaw = sensors.yaw if is_spin else command.yaw
        if self.mode == Mode.SIDEWAYS_L:
            yaw += math.pi / 2.
            speed *= max(0., math.cos(angle_error(yaw, sensors.yaw)))
        if is_spin:
            if command.leg_length is None:
                leg_length = self.nominal - .025
            pitch = -.06 if self.mode in spinning else 0.
            if self.mode == Mode.SPIN_STOP:
                speed = 0.
            else:
                relative_heading = angle_error(command.yaw, sensors.yaw)
                sector = round(relative_heading / (math.pi / 2.))
                if abs(angle_error(relative_heading, sector * math.pi / 2.)) > math.pi / 6.:
                    speed = 0.
                else:
                    speed = (speed, command.lateral_speed, -speed, -command.lateral_speed)[sector % 4]
            if command.dance or command.mode == Mode.SPIN_DANCE:
                leg_length = self.nominal - .02 + .025 * math.sin(sensors.yaw / 2.)
        gain = "spin" if is_spin else "normal"
        motion_allowed = self.mode not in (Mode.STOP, Mode.BALANCELESS)
        if not motion_allowed:
            self.transition(Phase.READY)
            self.pending = Maneuver.NONE
        elif self.phase == Phase.READY and command.maneuver != self.last_maneuver:
            if command.maneuver == Maneuver.CLIMB:
                self.completed_climb = False
                self.pending = Maneuver.CLIMB
                self.transition(Phase.CLIMB_DETECT)
            elif command.maneuver == Maneuver.MOVING_JUMP:
                self.pending = Maneuver.MOVING_JUMP
                self.completed_jump = False
                self.jump_lifted = False
                self.jump_preload_start_length = leg_length
                self.transition(Phase.JUMP_CONTRACT)
        self.last_maneuver = command.maneuver
        active_phase = self.phase
        self.phase_age += self.dt
        if self.pending == Maneuver.CLIMB:
            gain, pitch = "climb", .10
            if active_phase == Phase.CLIMB_DETECT:
                leg_length = min(self.nominal + .035, self.nominal + .15 * self.phase_age)
                speed = max(-.6, min(.6, speed))
                if sensors.obstruction_force > 40.:
                    self.transition(Phase.CLIMB_EXTEND)
            elif active_phase == Phase.CLIMB_EXTEND:
                # R4 assembly branch uses a smaller reachable swing target.
                swing = .10
                leg_length = self.nominal + .015
                if sensors.on_step:
                    self.transition(Phase.CLIMB_CONTRACT)
            elif active_phase == Phase.CLIMB_CONTRACT:
                leg_length = self.nominal + .006
                if sensors.on_step and max(sensors.lengths) < leg_length + .018:
                    self.transition(Phase.CLIMB_RESTAND)
            elif active_phase == Phase.CLIMB_RESTAND:
                self.pending = Maneuver.NONE
                self.completed_climb = True
                self.transition(Phase.READY)
        elif self.pending == Maneuver.MOVING_JUMP:
            if active_phase == Phase.JUMP_CONTRACT:
                elapsed = self.phase_age - self.dt
                progress = min(1., elapsed / JUMP_PRELOAD_RAMP_S)
                leg_length = self.jump_preload_start_length + progress * (
                    JUMP_PRELOAD_LENGTH - self.jump_preload_start_length)
                preload_ready = progress == 1. and max(sensors.lengths) < JUMP_PRELOAD_LENGTH + .012
                if preload_ready or self.phase_age > .30:
                    self.transition(Phase.JUMP_EXTEND)
            elif active_phase == Phase.JUMP_EXTEND:
                leg_length = JUMP_EXTENSION_LENGTH
                if airborne:
                    self.jump_lifted = True
                    self.transition(Phase.JUMP_AIR_TUCK)
                elif self.phase_age > .22:
                    self.transition(Phase.JUMP_LAND)
            elif active_phase == Phase.JUMP_AIR_TUCK:
                gain = "fly"
                leg_length = self.nominal - .065
                if self.phase_age > .15 or self.grounded_seconds >= .015:
                    self.transition(Phase.JUMP_LAND)
            elif active_phase == Phase.JUMP_LAND:
                leg_length = self.nominal - .015
                if self.grounded_seconds >= .060 and self.phase_age > .10:
                    self.transition(Phase.JUMP_FINISH)
            elif active_phase == Phase.JUMP_FINISH:
                self.completed_jump |= self.jump_lifted
                self.pending = Maneuver.NONE
                self.transition(Phase.READY)
        elif command.maneuver == Maneuver.FLY:
            gain = "fly"
            leg_length = self.nominal + .025 if self.fly_landing_timer > 0. else self.nominal - .015
        if airborne:
            gain = "fly"
        if (abs(sensors.pitch) > .10 + self.nominal * .5 or abs(sensors.roll) > .6):
            self.fall_timer = .50
        else:
            self.fall_timer = max(0., self.fall_timer - self.dt)
        falling = (self.fall_timer > 0. and motion_allowed and not airborne
                   and active_phase == Phase.READY and self.mode != Mode.SPIN_CONTROL
                   and command.maneuver != Maneuver.FLY)
        if falling:
            leg_length = self.nominal - .030
        return Reference(self.mode, active_phase, gain, speed, yaw, self.spin_rate,
                         pitch, swing, leg_length, airborne, falling)
