"""H7 cascaded leg-length feedback at the R4 simulation feedback rate."""

from dataclasses import dataclass

from h7_modes import Phase


@dataclass(frozen=True)
class CascadeGains:
    length_kp: float
    rate_limit_mps: float
    rate_kp: float
    force_limit_n: float

    def force(self, reference_m, length_m, rate_mps):
        speed_ref = max(-self.rate_limit_mps, min(self.rate_limit_mps,
                        self.length_kp * (reference_m - length_m)))
        force = self.rate_kp * (speed_ref - rate_mps)
        return speed_ref, max(-self.force_limit_n, min(self.force_limit_n, force))


@dataclass(frozen=True)
class LegLengthPD:
    drive: CascadeGains
    push: CascadeGains

    def gains(self, phase: Phase, *, tuck_target_reached: bool = False) -> CascadeGains:
        if phase == Phase.JUMP_EXTEND or (phase == Phase.JUMP_AIR_TUCK and not tuck_target_reached):
            return self.push
        return self.drive


DEFAULT_PROFILE = 'h7-cascade'
PROFILES = {DEFAULT_PROFILE: LegLengthPD(
    drive=CascadeGains(length_kp=10., rate_limit_mps=1.5, rate_kp=150., force_limit_n=500.),
    push=CascadeGains(length_kp=84., rate_limit_mps=50., rate_kp=80., force_limit_n=500.),
)}


class LegLengthFeedback:
    """Run the H7 1 kHz length filter with the held encoder sample."""

    _input_gain = 0.0674552738890719
    _denominator_1 = -1.1429805025399
    _denominator_2 = 0.412801598096189

    def __init__(self):
        self.previous_length = None

    def update(self, length_m, dt):
        if self.previous_length is None:
            self.previous_length = length_m
            self.state_1 = self.state_2 = length_m / 4.
            return length_m, 0.

        for _ in range(round(dt / .001)):
            state = (self._input_gain * length_m - self._denominator_1 * self.state_1
                     - self._denominator_2 * self.state_2)
            filtered = state + 2. * self.state_1 + self.state_2
            self.state_1, self.state_2 = state, self.state_1
        rate = (filtered - self.previous_length) / dt
        self.previous_length = filtered
        return filtered, rate
