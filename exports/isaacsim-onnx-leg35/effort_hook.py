"""Expose the ONNX effort call in a frozen R4 feedback loop."""


def bind_effort(source):
    def replace(old, new):
        nonlocal source
        if old not in source:
            raise ValueError(f'Could not instrument frozen effort at {old!r}')
        source = source.replace(old, new)

    replace("        if climb and self.phase == Phase.CLIMB_CONTRACT:\n            # Both portions",
            """        gain_lengths = np.clip(lengths, *self.length_range)
        basis = np.prod(gain_lengths ** self.exponents, axis=1)
        scheduled_gain = self.gain
        lqr_output = (self.gains[scheduled_gain] @ basis) @ error
        if climb and self.phase == Phase.CLIMB_CONTRACT:
            # Both portions""")
    replace('        else:\n            gain_lengths = np.clip(lengths, *self.length_range)\n'
            '            self.gain_clamped = bool(np.any(gain_lengths != lengths))\n'
            '            basis = np.prod(gain_lengths ** self.exponents, axis=1)\n'
            '            output = (self.gains[self.gain] @ basis) @ error',
            '''        else:
            self.gain_clamped = bool(np.any(gain_lengths != lengths))
            output = lqr_output.copy()''')
    replace('        if climb is None and climbing:\n            lead',
            '        longitudinal_force = np.zeros(2)\n        moment_mix = 1.\n'
            '        if climb is None and climbing:\n            lead')
    replace('            virtual[:, 0] += maintain_x\n            virtual -= .82 * tangent * leg_pitch[:, None]',
            '''            longitudinal_force = maintain_x
            moment_mix = 1. - .82
            virtual[:, 0] += maintain_x
            virtual -= .82 * tangent * leg_pitch[:, None]''')
    replace('        if not valid:\n            request.fill(0.)',
            '''        if valid:
            # Wheel overrides are already in signed joint coordinates.
            wheel_data = wheel_effort if self.airborne else output[:2] - lqr_output[:2]
            obs = np.concatenate((error, lengths, jac.ravel(), leg.ravel(), radial_force,
                                  [split], self.compensation, wheel_data,
                                  [GAINS.index(scheduled_gain), int(self.airborne)],
                                  output[2:] - lqr_output[2:], longitudinal_force, [moment_mix]))
            request = self.policy_effort(obs, request)
        else:
            request.fill(0.)''')
    return source
