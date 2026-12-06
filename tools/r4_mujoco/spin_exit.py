"""Bounded yaw planning from spin to a stationary world heading."""

import math

from h7_modes import angle_error

MAX_ACCEL = 25.             # rad/s², acceleration request limit
BRAKE_ACCEL = 18.5          # rad/s², conservative usable braking acceleration
MOVING_BRAKE_ACCEL = 16.5   # rad/s², while unloading the spin translation controller
MAX_RATE = 10.              # rad/s
RESPONSE_DELAY = .035       # s, effective wheel and chassis response
TORQUE_PER_ACCEL = 1. / 11.8 # N m per wheel per rad/s²
YAW_DRAG = .6               # rad/s² per rad/s
MAX_TORQUE = 2.05            # N m per wheel for yaw; reserve the rest for balance
TORQUE_SLEW = 45.           # N m/s per wheel
POSITION_GAIN = 430.       # s⁻²
RATE_GAIN = 35.            # s⁻¹
DAMPING_RATE = 5.           # rad/s
ALIGN_ANGLE = math.radians(.75)
ALIGN_RATE = .12
ALIGN_HOLD = .060
MAX_PREDICTED_OVERSHOOT = math.radians(1.)


def minimum_time(displacement, rate, acceleration, speed_limit):
    """Time to a stopped target for the bounded double integrator."""
    stopping_displacement = rate * abs(rate) / (2. * acceleration)
    direction = math.copysign(1., displacement - stopping_displacement)
    distance, initial_rate = direction * displacement, direction * rate
    peak = math.sqrt(max(0., acceleration * distance + .5 * initial_rate ** 2))
    if peak <= speed_limit:
        return (2. * peak - initial_rate) / acceleration
    cruise_distance = distance - (2. * speed_limit ** 2 - initial_rate ** 2) / (2. * acceleration)
    return (2. * speed_limit - initial_rate) / acceleration + cruise_distance / speed_limit


class SpinExit:
    """Capture one equivalent gimbal heading and update braking from measured yaw."""

    def __init__(self, yaw, rate, target, torque, translation_weight):
        self.brake_accel = BRAKE_ACCEL + translation_weight * (MOVING_BRAKE_ACCEL - BRAKE_ACCEL)
        first_target = angle_error(target, yaw)
        delayed_travel = rate * RESPONSE_DELAY
        stopping_displacement = delayed_travel + rate * abs(rate) / (2. * self.brake_accel)
        # The closest target on each side of the stopping point minimizes the travel on that side.
        lower = first_target + math.tau * math.floor((stopping_displacement - first_target) / math.tau)
        upper = lower + math.tau
        # Skip a heading the chassis would pass during maximum braking.
        if 0. <= lower < stopping_displacement - MAX_PREDICTED_OVERSHOOT:
            lower = -((yaw - target) % math.tau)
        if stopping_displacement + MAX_PREDICTED_OVERSHOOT < upper <= 0.:
            upper = (target - yaw) % math.tau
        self.error = min((lower, upper), key=lambda displacement: minimum_time(
            displacement - delayed_travel, rate, self.brake_accel, max(MAX_RATE, abs(rate))))
        self.last_yaw = yaw
        self.torque = torque
        self.aligned_seconds = 0.

    def update(self, yaw, rate, supported, dt):
        self.error -= angle_error(yaw, self.last_yaw)
        self.last_yaw = yaw
        if supported and abs(self.error) <= ALIGN_ANGLE and abs(rate) <= ALIGN_RATE:
            self.aligned_seconds += dt
        else:
            self.aligned_seconds = 0.
        # Smooth the minimum-time switching curve and add damping in the capture region.
        stopping_error = self.error - rate * (RESPONSE_DELAY + abs(rate) / (2. * self.brake_accel))
        damping = RATE_GAIN * rate / (1. + abs(rate) / DAMPING_RATE)
        accel = min(MAX_ACCEL, max(-MAX_ACCEL, POSITION_GAIN * stopping_error - damping))
        accel = min(max(0., (MAX_RATE - rate) / dt), accel)
        accel = max(min(0., (-MAX_RATE - rate) / dt), accel)
        torque = TORQUE_PER_ACCEL * (accel + YAW_DRAG * rate)
        torque = min(MAX_TORQUE, max(-MAX_TORQUE, torque)) if supported else 0.
        step = TORQUE_SLEW * dt
        self.torque += min(step, max(-step, torque - self.torque))
        return rate + accel * dt

    @property
    def aligned(self):
        return self.aligned_seconds >= ALIGN_HOLD
