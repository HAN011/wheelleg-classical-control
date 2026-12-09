"""Single-vehicle R4 controller and MuJoCo stepping."""

from collections import deque
import math

import numpy as np

from policy_abi import GAINS, ROOT, read

FEEDBACK_DT = .001
STEP_HEIGHT, STEP_LENGTH, STEP_WIDTH, STEP_APPROACH = .020, 1.75, 1.25, .77
from climb20 import POSITION_LIMIT
from h7_modes import Command, Maneuver, Mode, ModeController, Phase, Sensors
from leg_length_pd import DEFAULT_PROFILE, PROFILES, LegLengthFeedback
from spin_exit import SpinExit


LEG = np.array([0, 1, 3, 4])
WHEEL = np.array([2, 5])
SIDE = np.array([1., -1.])
XZ = np.array([0, 2])
DRIVE_SPEED = 3.
RAMP = .30
TURN_RATE = .8
TURN_RAMP = 1.5
SPIN_RPM = 90.
SPIN_RATE = -SPIN_RPM * math.tau / 60.
SPIN_YAW_PROPORTIONAL_GAIN = 2.8
SPIN_YAW_INTEGRAL_GAIN = 6.
SPIN_YAW_INTEGRAL_LIMIT_NM = 1.5
SPIN_YAW_FEEDFORWARD_NM = .40
SPIN_PITCH_REF = -.006
SPIN_STATIONARY_ROLL_GAINS = (155., 10.)
SPIN_MOVING_ROLL_GAINS = (240., 13.)
SPIN_TRANSLATION_SPEED = .18
SPIN_TRANSLATION_ACCEL = .30
SPIN_TRANSLATION_PROJECTION_GAIN = 1.35
SPIN_STATIONARY_PHASE = math.radians(-105.)
SPIN_MOVING_PHASE = math.radians(-116.)
SPIN_STATIONARY_POSITION_GAIN = .60
SPIN_STATIONARY_VELOCITY_TIME_S = .25
SPIN_VELOCITY_FILTER_TIME_S = .142
SPIN_MOVING_POSITION_GAIN = .50
SPIN_POSITION_ERROR_LIMIT = .12
SPIN_MAX_LENGTH = .260
SPIN_ENTRY_LENGTH_MARGIN = .006
SPIN_ENTRY_SPEED = .22
SPIN_MOVE_YAW_FRACTION = .80
SPIN_EXIT_LEG_YAW_GAIN = 3.5
LENGTH_RATE = .04
LENGTH_RANGE = (.175, .315)
LANDING_EXTENSION = .025
# The measured startup draw of the prior single-car PhysX session.
ROUND_TRIP_DELAY = .002332801564086443
# Include a numerically exact horizontal pose in both geometric boundary checks.
HORIZONTAL_TOLERANCE = 1e-12


class WheelMap:
    """Bilinear interpolation in the same two active-axis coordinates as the PhysX demo."""

    def __init__(self):
        table = read(ROOT / 'wheel_map.json')
        self.mean = np.array(table['mean_rad'])
        self.delta = np.array(table['delta_rad'])
        self.xyz = np.array(table['xyz_m'])
        self.valid = np.array(table['valid'])

    def forward(self, pairs):
        pairs = pairs * SIDE[:, None]
        common = pairs.mean(axis=1)
        delta = pairs[:, 1] - pairs[:, 0]
        ci = np.searchsorted(self.mean, common).clip(1, len(self.mean) - 1)
        di = np.searchsorted(self.delta, delta).clip(1, len(self.delta) - 1)
        cw = (common - self.mean[ci - 1]) / (self.mean[ci] - self.mean[ci - 1])
        dw = (delta - self.delta[di - 1]) / (self.delta[di] - self.delta[di - 1])
        valid = np.all((cw >= 0) & (cw <= 1) & (dw >= 0) & (dw <= 1))
        value = np.zeros((2, 3))
        for i in (0, 1):
            for j in (0, 1):
                valid = valid and np.all(self.valid[ci - 1 + i, di - 1 + j])
                w = (cw if i else 1 - cw) * (dw if j else 1 - dw)
                value += w[:, None] * self.xyz[ci - 1 + i, np.arange(2), di - 1 + j]
        return value, valid

    def jacobian(self, pairs):
        wrapped = pairs - np.round(pairs.mean(axis=1, keepdims=True) / (2 * np.pi)) * (2 * np.pi)
        step = .005
        columns, valid = [], True
        for offset in np.eye(2) * step:
            above, ok_above = self.forward(wrapped + offset)
            below, ok_below = self.forward(wrapped - offset)
            columns.append((above[:, XZ] - below[:, XZ]) / (2 * step))
            valid = valid and ok_above and ok_below
        return np.stack(columns, axis=-1), valid


class R4:
    def toggle_spin(self):
        if self.balance_stop or self.maneuver != Maneuver.NONE:
            return
        self.spin_enabled = not self.spin_enabled
        if not self.spin_enabled:
            self.position_ref = self.distance
            self.speed_ref = self.actual
        if self.spin_enabled:
            if self.spin_exit is not None:
                self.machine.spin_rate = self.yaw_rate
                self.spin_exit = None
            self.spin_heading = self.yaw
            self.gimbal_yaw_rate_ref = 0.
            self.spin_xy_position_ref[:] = self.data.xpos[self.root, :2]
            self.spin_xy_velocity_ref.fill(0.)
            self.spin_xy_velocity[:] = self.data.qvel[:2]
            self.spin_preparing = True
            self.spin_translation_ready = False
            if self.leg_length > SPIN_MAX_LENGTH + SPIN_ENTRY_LENGTH_MARGIN:
                self.spin_height_override = self.commanded_length
            self.spin_translation_weight = 0.
            self.gimbal_target = self.data.xmat[self.gimbal_bodies[1], ::3].copy()
            if self.gimbal_target_yaw is None:
                self.gimbal_target_yaw = math.atan2(self.gimbal_target[1], self.gimbal_target[0])
            else:
                horizontal = np.hypot(*self.gimbal_target[:2])
                self.gimbal_target[:2] = horizontal * np.array(
                    [math.cos(self.gimbal_target_yaw), math.sin(self.gimbal_target_yaw)])

    def stop_maneuvers(self):
        if self.spin_enabled:
            self.toggle_spin()
        if self.maneuver == Maneuver.CLIMB:
            self.finish_maneuver('Climb cancelled')

    def start_maneuver(self, maneuver, drive_direction=0, *, jump_speed_mps=None, climb_pose=None):
        if self.balance_stop:
            return
        if (self.maneuver != Maneuver.NONE or self.spin_enabled
                or self.machine.mode in (Mode.SPIN_CONTROL, Mode.SPIN_STOP)
                or not self.ever_supported or self.airborne or not np.all(self.wheel_support > 3.)):
            self.maneuver_result = 'Maneuver requires grounded drive mode'
            return
        if maneuver == Maneuver.CLIMB:
            if np.any(self.step_support > 3.):
                self.maneuver_result = 'Move off the step before retrying'
                return
            if self.climb20:
                if climb_pose is None:
                    origin, heading = self.data.xpos[self.root, :2], self.yaw
                    # A step placed from the current chassis pose starts a new approach.
                    self.position_ref = self.distance
                    self.speed_ref = 0.
                else:
                    origin, heading = climb_pose
                self.climb20.start(self, origin, heading)
            else:
                self.step_heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
                center = self.data.xpos[self.root, :2] + (STEP_APPROACH + STEP_LENGTH / 2) * self.step_heading
                self.data.mocap_pos[self.step_mocap] = (*center, STEP_HEIGHT / 2)
                self.data.mocap_quat[self.step_mocap] = (math.cos(self.yaw / 2), 0., 0., math.sin(self.yaw / 2))
        self.maneuver = maneuver
        self.maneuver_heading = heading if self.climb20 and maneuver == Maneuver.CLIMB else self.yaw
        if self.climb20 and maneuver == Maneuver.CLIMB:
            self.yaw_ref = self.maneuver_heading
            self.yaw_rate_ref = 0.
        self.maneuver_since = self.data.time
        self.maneuver_result = ''
        self.jump_speed = -.12 if drive_direction < 0 else .12
        if maneuver == Maneuver.MOVING_JUMP and jump_speed_mps is not None:
            self.jump_speed = jump_speed_mps
        self.jump_landed = False
        self.jump_tuck_target_reached = False

    def finish_maneuver(self, result):
        self.maneuver_result = result
        self.maneuver = self.machine.pending = Maneuver.NONE
        self.machine.transition(Phase.READY)
        self.yaw_ref = self.yaw
        self.position_ref = self.distance

    def maneuver_reference(self, target, turn, lengths, swing):
        if self.climb20 and self.maneuver == Maneuver.CLIMB:
            ref = self.climb20.next_reference(self)
            self.phase = ref.phase
            return ref
        if self.step_heading is not None:
            relative = self.data.site_xpos[self.wheel_sites] - self.data.mocap_pos[self.step_mocap]
            lateral = relative[:, 1] * self.step_heading[0] - relative[:, 0] * self.step_heading[1]
            self.on_step = bool(np.all(
                (abs(relative[:, :2] @ self.step_heading) < STEP_LENGTH / 2)
                & (abs(lateral) < STEP_WIDTH / 2)
                & (self.data.site_xpos[self.wheel_sites, 2] > self.wheel_radius + STEP_HEIGHT - .006)
                & (self.step_support > 3.)))
        obstruction = 0.
        if self.maneuver == Maneuver.CLIMB:
            obstruction = float((-self.wheel_force[:, :2] @ self.step_heading).max())
            target = .30
        elif self.maneuver == Maneuver.MOVING_JUMP:
            target = self.jump_speed
        sensors = Sensors(self.yaw, self.yaw_rate, self.pitch, self.roll, tuple(lengths), tuple(-swing),
                          tuple(self.wheel_support > 3.), obstruction, self.on_step)
        spin_active = self.spin_enabled and not self.spin_preparing
        preparing_or_spinning = self.spin_enabled
        mode = Mode.SPIN_CONTROL if spin_active else Mode.FOLLOW
        if self.spin_exit is not None:
            mode = Mode.SPIN_STOP
        command = Command(mode=mode,
                          maneuver=self.maneuver, speed=0. if preparing_or_spinning else target,
                          spin_rate=SPIN_RATE, lateral_speed=0.,
                          yaw=self.gimbal_yaw,
                          leg_length=self.leg_length_ref)
        ref = self.machine.step(command, sensors)
        self.phase = ref.phase
        if self.maneuver != Maneuver.NONE:
            if self.maneuver == Maneuver.CLIMB and self.machine.completed_climb:
                self.finish_maneuver('Climb complete')
            elif self.maneuver == Maneuver.MOVING_JUMP and self.phase == Phase.JUMP_FINISH:
                self.finish_maneuver('Jump complete' if self.machine.completed_jump else 'Jump failed: no liftoff')
            elif self.data.time - self.maneuver_since > (7. if self.maneuver == Maneuver.CLIMB else 3.):
                self.finish_maneuver('Maneuver timed out')
        return ref

    def spin_length_reference(self, spinning):
        length = min(self.leg_length_ref, SPIN_MAX_LENGTH) if spinning else self.leg_length_ref
        if self.spin_height_override is not None:
            difference = length - self.spin_height_override
            step = LENGTH_RATE * FEEDBACK_DT
            if abs(difference) > step:
                self.spin_height_override += math.copysign(step, difference)
                return self.spin_height_override
        self.spin_height_override = length if spinning else None
        return length

    def spin_translation(self, target, turn):
        heading = np.array([math.cos(self.spin_heading), math.sin(self.spin_heading)])
        lateral = np.array([-heading[1], heading[0]])
        command = target / DRIVE_SPEED * heading + turn / TURN_RATE * lateral
        command *= SPIN_TRANSLATION_SPEED / max(1., np.linalg.norm(command))
        delta = command - self.spin_xy_velocity_ref
        delta_norm = np.linalg.norm(delta)
        if delta_norm > SPIN_TRANSLATION_ACCEL * FEEDBACK_DT:
            delta *= SPIN_TRANSLATION_ACCEL * FEEDBACK_DT / delta_norm
        self.spin_xy_velocity_ref += delta
        self.spin_xy_position_ref += self.spin_xy_velocity_ref * FEEDBACK_DT
        desired_weight = float(bool(np.any(command) or np.any(self.spin_xy_velocity_ref)))
        self.spin_translation_weight += float(np.clip(desired_weight - self.spin_translation_weight,
                                                     -4. * FEEDBACK_DT, 4. * FEEDBACK_DT))

    def check_balance_boundary(self, rot, xyz):
        if self.balance_stop:
            return
        hip_z = xyz[2] + self.hip_body @ rot[2]
        wheel_z = self.data.site_xpos[self.wheel_sites, 2]
        reasons = []
        if rot[2, 2] <= HORIZONTAL_TOLERANCE:
            reasons.append('Chassis reached horizontal')
        for side, offset in zip(('Left', 'Right'), wheel_z - hip_z):
            if offset >= -HORIZONTAL_TOLERANCE:
                reasons.append(f'{side} wheel reached hip height')
        if reasons:
            self.balance_stop = ' / '.join(reasons)
            self.balance_stop_time = float(self.data.time)
            self.spin_enabled = False
            self.spin_preparing = False
            self.spin_translation_ready = False
            self.spin_yaw_trim = 0.
            self.spin_exit = None
            self.gimbal_target = None
            self.gimbal_target_yaw = None
            self.gimbal_yaw_rate_ref = 0.
            self.maneuver = Maneuver.NONE
            self.compensation.fill(0.)
            for request in self.request_history:
                request.fill(0.)

    def feedback(self, target, turn=0., lift=0.):
        d = self.data
        rot = d.xmat[self.root].reshape(3, 3)
        xyz = d.xpos[self.root]
        gravity = -rot[2]
        omega = d.qvel[3:6]  # The free joint stores angular velocity in the body frame.
        self.actual = float(rot[:, 0] @ d.qvel[:3])
        self.pitch = math.atan2(gravity[0], -gravity[2])
        self.roll = math.atan2(-gravity[1], -gravity[2])
        self.yaw = math.atan2(rot[1, 0], rot[0, 0])
        aim = d.xmat[self.gimbal_bodies[1], ::3]
        self.gimbal_yaw = math.atan2(aim[1], aim[0])
        self.check_balance_boundary(rot, xyz)
        if self.balance_stop:
            self.speed_ref = self.yaw_rate_ref = 0.
            # Keep the physical gas springs and let existing motor torque decay to zero.
            self.spring_torques(compensate=False)
            self.apply_drive(np.zeros(6))
            self.control_gimbal(rot @ omega)
            self.calls += 1
            return
        climb = self.climb20 if self.maneuver == Maneuver.CLIMB else None
        leg = ((d.site_xpos[self.wheel_sites] - xyz) @ rot)[:, XZ] - self.hip
        lengths = np.linalg.norm(leg, axis=1)
        self.leg_length = float(lengths.mean())
        self.yaw_rate = float(omega[2])
        current_dq, current_q = d.qvel[self.v], d.qpos[self.q]
        q, dq = current_q, current_dq  # Samples already passed through native transport.
        pairs = q[LEG].reshape(2, 2)
        jac, valid = self.map.jacobian(pairs)
        if not valid:
            self.vmc_invalid_ticks += 1
            if self.maneuver != Maneuver.MOVING_JUMP and not self.airborne:
                raise RuntimeError('The leg pose left the validated VMC domain')
        endpoint_rate = np.einsum('sij,sj->si', jac, dq[LEG].reshape(2, 2))
        radial = leg / lengths[:, None]
        tangent = leg[:, [1, 0]] * [-1, 1] / lengths[:, None]**2
        length_rate = np.sum(radial * endpoint_rate, axis=1)
        swing = self.pitch - np.arctan2(leg[:, 0], -leg[:, 1])
        swing_rate = omega[1] - np.sum(tangent * endpoint_rate, axis=1)
        self.leg_length_ref = float(np.clip(self.leg_length_ref + lift * LENGTH_RATE * FEEDBACK_DT,
                                           *LENGTH_RANGE))
        wheel_angle = q[WHEEL]
        angular_step = wheel_angle - self.previous_angle
        self.distance += float(np.arctan2(np.sin(angular_step), np.cos(angular_step)) @ self.wheel_sign
                               * self.wheel_radius / 2)
        self.previous_angle = wheel_angle
        support = self.wheel_support.mean()
        self.ever_supported |= support > 80.
        if climb and climb.stage == 'tuck':
            self.airborne = not np.any(climb.normals > 3.)
        else:
            self.airborne = self.ever_supported and (support <= 80. if self.airborne else support < 20.)
        if self.spin_preparing:
            height_ready = max(lengths) <= SPIN_MAX_LENGTH + SPIN_ENTRY_LENGTH_MARGIN
            speed_ready = np.linalg.norm(d.qvel[:2]) <= SPIN_ENTRY_SPEED
            self.spin_preparing = bool(self.spin_enabled and not (height_ready and speed_ready))
        if self.spin_preparing or climb:
            target = turn = 0.
        if climb:
            self.leg_length_ref = self.nominal_length
        if not self.spin_enabled and self.machine.mode in (Mode.SPIN_CONTROL, Mode.SPIN_STOP):
            # Differentiate the world heading of the chassis forward axis.
            yaw_rate_world = ((rot[2, 1] * omega[1] + rot[2, 2] * omega[2])
                              / (rot[0, 0] ** 2 + rot[1, 0] ** 2))
            if self.spin_exit is None:
                torque = float(-np.mean(d.ctrl[WHEEL] * self.wheel_sign * SIDE))
                self.spin_exit = SpinExit(self.yaw, yaw_rate_world, self.gimbal_target_yaw,
                                          torque, self.spin_translation_weight)
            supported = not self.airborne and bool(np.all(self.wheel_support > 3.))
            exit_rate_ref = self.spin_exit.update(self.yaw, yaw_rate_world, supported, FEEDBACK_DT)
            if self.spin_exit.aligned:
                self.spin_exit = None
        ref = self.maneuver_reference(target, turn, lengths, swing)
        spinning = ref.mode in (Mode.SPIN_CONTROL, Mode.SPIN_STOP)
        climbing = self.phase in (Phase.CLIMB_DETECT, Phase.CLIMB_EXTEND,
                                 Phase.CLIMB_CONTRACT, Phase.CLIMB_RESTAND)
        jumping = Phase.JUMP_CONTRACT <= self.phase <= Phase.JUMP_FINISH
        self.gain = ref.gain if spinning or climbing or jumping else 'normal'
        if jumping and self.machine.jump_lifted and self.phase >= Phase.JUMP_AIR_TUCK:
            self.jump_landed |= bool(np.any(self.wheel_support > 3.))
            if self.jump_landed:
                self.gain = 'normal'
                self.airborne = not np.any(self.wheel_support > 3.)
        previous_ref = self.speed_ref
        self.speed_ref += float(np.clip(ref.speed - self.speed_ref, -RAMP * FEEDBACK_DT, RAMP * FEEDBACK_DT))
        self.position_ref += (previous_ref + self.speed_ref) * FEEDBACK_DT / 2
        if spinning or climbing or jumping:
            limit = POSITION_LIMIT if climb else .25
            self.position_ref = self.distance + float(np.clip(self.position_ref - self.distance, -limit, limit))
        if self.spin_exit is not None:
            self.yaw_ref = self.yaw
            self.yaw_rate_ref = exit_rate_ref
        elif spinning:
            self.yaw_ref = self.yaw
            self.yaw_rate_ref = ref.yaw_rate
        elif climbing or jumping:
            self.yaw_ref = self.maneuver_heading
            self.yaw_rate_ref = 0.
        else:
            self.yaw_ref = ref.yaw
            self.yaw_rate_ref = 0.
            self.gimbal_target = None
            if self.gimbal_target_yaw is None:
                self.gimbal_target_yaw = self.gimbal_yaw
            previous_rate = self.gimbal_yaw_rate_ref
            self.gimbal_yaw_rate_ref += float(np.clip(turn - previous_rate,
                                                      -TURN_RAMP * FEEDBACK_DT, TURN_RAMP * FEEDBACK_DT))
            self.gimbal_target_yaw = math.remainder(
                self.gimbal_target_yaw + (previous_rate + self.gimbal_yaw_rate_ref) * FEEDBACK_DT / 2,
                math.tau)
        yaw_error = math.remainder(self.yaw - self.yaw_ref, math.tau)
        swing_error = swing + (ref.swing if climbing else 0.)
        pitch_ref = ref.pitch if (spinning or climbing) else 0.
        position_error = self.distance - self.position_ref
        if ref.mode == Mode.SPIN_CONTROL:
            self.spin_translation_ready |= abs(self.yaw_rate_ref) >= SPIN_MOVE_YAW_FRACTION * abs(SPIN_RATE)
            if self.spin_translation_ready:
                self.spin_translation(target, turn)
            moving_weight = self.spin_translation_weight
            phase = SPIN_STATIONARY_PHASE + moving_weight * (SPIN_MOVING_PHASE - SPIN_STATIONARY_PHASE)
            # Offset the projection to account for the response lag while the body is rotating.
            angle = self.yaw + phase
            projection = np.array([math.cos(angle), math.sin(angle)])
            position_gain = (SPIN_STATIONARY_POSITION_GAIN + moving_weight *
                             (SPIN_MOVING_POSITION_GAIN - SPIN_STATIONARY_POSITION_GAIN))
            velocity_mix = -math.expm1(-FEEDBACK_DT / SPIN_VELOCITY_FILTER_TIME_S)
            self.spin_xy_velocity += velocity_mix * (d.qvel[:2] - self.spin_xy_velocity)
            drift = xyz[:2] - self.spin_xy_position_ref
            drift += ((1. - moving_weight) * SPIN_STATIONARY_VELOCITY_TIME_S *
                      (self.spin_xy_velocity - self.spin_xy_velocity_ref))
            position_error = ((1. - moving_weight) * position_error +
                              float(np.clip(position_gain * (drift @ projection),
                                            -SPIN_POSITION_ERROR_LIMIT, SPIN_POSITION_ERROR_LIMIT)))
            self.speed_ref = ((1. - moving_weight) * self.speed_ref +
                              SPIN_TRANSLATION_PROJECTION_GAIN * float(self.spin_xy_velocity_ref @ projection))
            pitch_ref = SPIN_PITCH_REF
        elif ref.mode == Mode.SPIN_STOP:
            pitch_ref = SPIN_PITCH_REF
        error = np.array([position_error, self.actual - self.speed_ref,
                          np.clip(yaw_error, -1.5, 1.5), self.yaw_rate - self.yaw_rate_ref,
                          swing_error[0], swing_rate[0], swing_error[1], swing_rate[1],
                          self.pitch - pitch_ref, omega[1]])
        if climb is None and self.phase in (Phase.CLIMB_EXTEND, Phase.CLIMB_CONTRACT):
            error[2:4] = 0.
        if self.airborne:
            error[[0, 1, 2, 3, 8, 9]] = 0.
        gain_lengths = np.clip(lengths, *self.length_range)
        basis = np.prod(gain_lengths ** self.exponents, axis=1)
        scheduled_gain = self.gain
        lqr_output = (self.gains[scheduled_gain] @ basis) @ error
        if climb and self.phase == Phase.CLIMB_CONTRACT:
            # Both portions of the tuck trajectory use pitch, heading, and swing PD.
            self.gain = 'pd'
            self.gain_clamped = False
            lean = np.clip(-.50 * error[0] - .32 * error[1], -.12, .12)
            forward = 24. * (error[8] - lean) + 2.4 * error[9]
            steer = 2. * error[2] + .25 * error[3]
            wheel = -(forward + SIDE * steer)
            swing_effort = (climb.config.tuck_swing_k * error[[4, 6]]
                            + climb.config.tuck_swing_d * error[[5, 7]])
            output = np.r_[wheel, swing_effort]
        else:
            self.gain_clamped = bool(np.any(gain_lengths != lengths))
            output = lqr_output.copy()
        if climb is None and self.phase == Phase.CLIMB_EXTEND:
            output[:2] -= .95
        if ref.mode == Mode.SPIN_CONTROL and not self.airborne:
            # Trim the steady differential torque needed to keep rotating against wheel friction.
            yaw_rate_error = self.yaw_rate_ref - self.yaw_rate
            yaw_feedforward = SPIN_YAW_FEEDFORWARD_NM * self.yaw_rate_ref / abs(SPIN_RATE)
            output[:2] += (SPIN_YAW_PROPORTIONAL_GAIN * yaw_rate_error + yaw_feedforward) * SIDE
            trim_step = SPIN_YAW_INTEGRAL_GAIN * yaw_rate_error * FEEDBACK_DT
            candidate = float(np.clip(self.spin_yaw_trim + trim_step,
                                      -SPIN_YAW_INTEGRAL_LIMIT_NM, SPIN_YAW_INTEGRAL_LIMIT_NM))
            next_wheel = output[:2] + candidate * SIDE
            if np.all((abs(next_wheel) <= self.bounds[WHEEL]) | (next_wheel * trim_step * SIDE < 0.)):
                self.spin_yaw_trim = candidate
            output[:2] += self.spin_yaw_trim * SIDE
        else:
            self.spin_yaw_trim = 0.
        if self.spin_exit is not None and not self.airborne:
            # Preserve longitudinal wheel effort and reserve only the remaining torque for yaw.
            limit = float(self.bounds[WHEEL].min())
            common = float(np.clip(output[:2].mean(), -limit, limit))
            yaw_margin = limit - abs(common)
            differential = float(np.clip(self.spin_exit.torque, -yaw_margin, yaw_margin))
            output[:2] = common + differential * SIDE
            # Coordinate the leg moments with the differential wheel effort.
            output[2:] += SPIN_EXIT_LEG_YAW_GAIN * differential * SIDE
        wheel_effort = (-.6 * dq[WHEEL]).clip(-4., 4.) if self.airborne else -output[:2].clip(-5., 5.) * self.wheel_sign
        split_error = swing[1] - swing[0]
        split_rate = swing_rate[0] - swing_rate[1]
        if abs(split_rate) <= 2.22e-16:
            split_rate = (split_error - self.previous_split) / FEEDBACK_DT
        self.previous_split = split_error
        split = float(np.clip(360. * split_error + .005 * split_rate, -10., 10.))
        leg_pitch = (output[2:].clip(-15., 15.) - .3 * split * SIDE).clip(-50., 50.)
        roll_kp, roll_kd = 105., 9.
        if spinning:
            stationary_kp, stationary_kd = SPIN_STATIONARY_ROLL_GAINS
            moving_kp, moving_kd = SPIN_MOVING_ROLL_GAINS
            weight = self.spin_translation_weight
            roll_kp = stationary_kp + weight * (moving_kp - stationary_kp)
            roll_kd = stationary_kd + weight * (moving_kd - stationary_kd)
        roll_force = roll_kp * self.roll + roll_kd * omega[0]
        # Share the sprung weight across both legs and project it onto the extension axes.
        gravity_support = 0.
        if not self.airborne:
            gravity_body = np.array([0., 0., -9.81]) @ rot
            gravity_support = (self.supported_mass / 2.) * (radial @ gravity_body[XZ])
        drive_length = self.spin_length_reference(self.spin_enabled or spinning)
        self.commanded_length = ref.length if climbing or jumping else drive_length
        if self.phase == Phase.JUMP_LAND:
            self.commanded_length = self.nominal_length + LANDING_EXTENSION
        radial_feedforward = gravity_support - roll_force * SIDE
        if (climb and climbing) or spinning or self.spin_preparing:
            self.length_feedback.previous_length = None
            stiffness, damping = 1750., 65.
            if climb and climbing:
                stiffness, damping = climb.config.leg_k, climb.config.leg_d
                if self.phase == Phase.CLIMB_CONTRACT:
                    if climb.config.tuck_leg_k is not None:
                        stiffness = climb.config.tuck_leg_k
                    if climb.config.tuck_leg_d is not None:
                        damping = climb.config.tuck_leg_d
            radial_force = (stiffness * (self.commanded_length - lengths) - damping * length_rate
                            + radial_feedforward).clip(-160., 300.)
        else:
            wrapped = pairs - np.round(pairs.mean(axis=1, keepdims=True) / math.tau) * math.tau
            centers, feedback_valid = self.map.forward(wrapped)
            valid = valid and feedback_valid
            if valid:
                encoder_length = float(np.linalg.norm(centers[:, XZ] - self.hip, axis=1).mean())
                length_m, rate_mps = self.length_feedback.update(encoder_length, FEEDBACK_DT)
                if self.phase == Phase.JUMP_AIR_TUCK:
                    # Keep the drive gains once filtered length first reaches the tuck target.
                    self.jump_tuck_target_reached |= length_m <= self.commanded_length
                gains = PROFILES[DEFAULT_PROFILE].gains(
                    self.phase, tuck_target_reached=self.jump_tuck_target_reached)
                _, force = gains.force(self.commanded_length, length_m, rate_mps)
                radial_force = force + radial_feedforward
            else:
                self.length_feedback.previous_length = None
                radial_force = np.zeros(2)
        virtual = radial * radial_force[:, None] + tangent * leg_pitch[:, None]
        longitudinal_force = np.zeros(2)
        moment_mix = 1.
        if climb is None and climbing:
            lead = .018 if self.phase == Phase.CLIMB_EXTEND else 0.
            maintain_x = (420. * (self.nominal_leg_x + lead - leg[:, 0])
                          - 25. * endpoint_rate[:, 0]).clip(-100., 100.)
            longitudinal_force = maintain_x
            moment_mix = 1. - .82
            virtual[:, 0] += maintain_x
            virtual -= .82 * tangent * leg_pitch[:, None]
        vmc_effort = np.einsum('sij,si->sj', jac, virtual).ravel()
        self.spring_torques()
        request = np.empty(6)
        request[LEG] = vmc_effort + self.compensation
        request[WHEEL] = wheel_effort
        if valid:
            # Wheel overrides are already in signed joint coordinates.
            wheel_data = wheel_effort if self.airborne else output[:2] - lqr_output[:2]
            obs = np.concatenate((error, lengths, jac.ravel(), leg.ravel(), radial_force,
                                  [split], self.compensation, wheel_data,
                                  [GAINS.index(scheduled_gain), int(self.airborne)],
                                  output[2:] - lqr_output[2:], longitudinal_force, [moment_mix]))
            request = self.policy_effort(obs, request)
        else:
            request.fill(0.)
        self.clipped = bool(np.any(abs(request) > self.bounds))
        request = np.clip(request, -self.bounds, self.bounds)
        self.apply_drive(request)
        self.control_gimbal(rot @ omega)
        self.calls += 1

