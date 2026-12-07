"""Bind frozen feedback control to the Isaac Sim articulation."""
from collections import deque
import math
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from frozen_control import FEEDBACK_DT, LEG, WHEEL, XZ, R4, WheelMap
from h7_modes import Maneuver, ModeController, Phase
from leg_length_pd import LegLengthFeedback
from policy_abi import ROOT, read
from spring import SpringCompensation


class Controller(R4):
    def __init__(self, env, origin, climb, policy, backend):
        self.env = env
        self.backend = backend
        self.origin = origin
        self.climb20 = climb
        self.policy = policy
        self.map = WheelMap()
        self.spring = SpringCompensation(env)
        self.data = SimpleNamespace(time=0., qpos=np.zeros(6), qvel=np.zeros(6),
                                    xpos=np.zeros((2,3)), xmat=np.zeros((2,9)),
                                    site_xpos=np.zeros((2,3)), ctrl=np.zeros(6), mocap_pos=np.zeros((1,3)),
                                    mocap_quat=np.zeros((1,4)))
        self.root = self.step_mocap = 0
        self.gimbal_bodies = [0, 1]
        self.wheel_sites = [0, 1]
        self.q = self.v = np.arange(6)
        self.gains = {name: np.array(mode['csl']['coefficients'])
                      for name, mode in read(ROOT/'gain_schedules.json')['modes'].items()}
        schedule = read(ROOT/'gain_schedules.json')
        self.exponents = np.array(schedule['terms'])
        self.length_range = np.array(schedule['csl_lengths_m'])[[0, -1]]
        geometry = read(ROOT/'r4_controller_geometry.json')
        self.hip_body = np.array(geometry['hip_m'])
        self.hip = self.hip_body[:, XZ]
        self.wheel_radius = geometry['wheel_radius']
        receipt = read(ROOT/'vmc-verification.json')
        self.wheel_sign = np.array(receipt['wheel_forward_signs'])
        center = np.array(receipt['nominal_wheel_center_m'])[:, XZ]
        self.nominal_leg_x = (center - self.hip)[:, 0]
        self.nominal_length = np.linalg.norm(center - self.hip, axis=1).mean()
        self.bounds = np.array([40., 40., 4.5, 40., 40., 4.5])
        masses = env.body_mass[0].cpu().numpy()
        self.supported_mass = float(masses.sum() - masses[env.wheel_ids].sum())
        self.gimbal_joints_native = list(env.gimbal_disturbance.joint_ids)
        names = env.robot.body_names
        self.gimbal_links = [names.index(name) for name in ('M_link1', 'M_link2')]
        joints = {j['name']: j for j in env.model_spec['joints']}
        items = [joints[name] for name in ('M_joint1', 'M_joint2')]
        transforms = np.array([j['origin'] for j in items])
        self.gimbal_parents = [names.index(j['parent']) for j in items]
        self.gimbal_local_anchor = transforms[:, :3, 3]
        self.gimbal_local_axis = np.einsum('nij,nj->ni', transforms[:, :3, :3], [j['axis'] for j in items])
        self.gimbal_mass = masses[self.gimbal_links]
        self.compensation = np.zeros(4)
        self.request = np.zeros(6)
        self.gimbal_request = np.zeros(2)
        self.request_history = deque()
        self.fixed_gimbal = False
        self.reset()

    def reset(self):
        self.length_feedback = LegLengthFeedback()
        self.distance = self.position_ref = self.speed_ref = 0.
        self.yaw_ref = self.yaw_rate_ref = self.yaw_rate = 0.
        self.leg_length_ref = self.leg_length = self.commanded_length = self.nominal_length
        self.previous_angle = None
        self.previous_split = 0.
        self.balance_stop = self.balance_stop_time = self.domain_stop = None
        self.machine = ModeController(self.nominal_length, dt=FEEDBACK_DT)
        self.phase, self.gain = Phase.READY, 'normal'
        self.spin_enabled = self.spin_preparing = self.spin_translation_ready = False
        self.spin_heading = self.spin_translation_weight = self.spin_yaw_trim = 0.
        self.spin_xy_velocity_ref = np.zeros(2)
        self.spin_xy_velocity = np.zeros(2)
        self.spin_xy_position_ref = np.zeros(2)
        self.spin_height_override = self.gimbal_target = None
        self.spin_exit = None
        self.gimbal_aim_error = self.gimbal_yaw = self.gimbal_yaw_rate_ref = 0.
        self.gimbal_target_yaw = None
        self.maneuver = Maneuver.NONE
        self.maneuver_result = ''
        self.maneuver_since = self.maneuver_heading = 0.
        self.jump_speed = .12
        self.jump_landed = False
        self.jump_tuck_target_reached = False
        self.step_heading = None
        self.on_step = False
        self.actual = self.pitch = self.yaw = self.roll = 0.
        self.ever_supported = self.airborne = False
        self.calls = self.vmc_invalid_ticks = 0
        self.wheel_support = np.zeros(2)
        self.step_support = np.zeros(2)
        self.wheel_force = np.zeros((2,3))
        self.deck_hold = 0.
        self.contacts = {}
        self.request.fill(0.)
        self.obs = None
        self.error_nm = 0.
        self.effort_ns = 0
        if self.climb20:
            self.climb20.reset()

    def load_feedback(self, t, q, dq, root_pose, velocity, omega, wheels, poses, contacts):
        self.data.time = t
        self.data.ctrl[:] = self.env.torque[0].cpu().numpy()
        self.data.qpos = q
        self.data.qvel = np.concatenate((velocity, omega, dq))
        self.v = np.arange(6) + 6
        self.data.xpos[0] = root_pose[:3] - self.origin
        self.data.xmat[0] = Rotation.from_quat(root_pose[3:]).as_matrix().ravel()
        self.data.xmat[1] = Rotation.from_quat(poses[self.gimbal_links[1], 3:]).as_matrix().ravel()
        self.data.site_xpos[:] = wheels - self.origin
        self.yaw = math.atan2(self.data.xmat[0, 3], self.data.xmat[0, 0])
        self.gimbal_yaw = math.atan2(self.data.xmat[1, 3], self.data.xmat[1, 0])
        if self.previous_angle is None:
            self.previous_angle = q[WHEEL].copy()
        self.wheel_force.fill(0.)
        self.step_support.fill(0.)
        climb = self.climb20
        if climb is not None:
            climb.clear_contacts()
        for side, on_step, point, normal, magnitude in contacts:
            force = normal * magnitude
            self.wheel_force[side] += force
            if on_step:
                self.step_support[side] += max(0., force[2])
            if climb is not None:
                climb.observe_contact(side, on_step, point, normal, force, magnitude)
        self.wheel_support[:] = self.wheel_force[:, 2]
        if climb is not None:
            self.on_step = climb.on_deck
        if climb and climb.events:
            for region, label in enumerate(('floor', 'face', 'edge', 'deck')):
                if region and np.any(climb.normals[:, region] > 1.):
                    self.contacts.setdefault(label, t)
            if climb.on_deck:
                self.contacts.setdefault('both_on_deck', t)
                self.deck_hold += FEEDBACK_DT
            else:
                self.deck_hold = 0.
            if self.maneuver == Maneuver.CLIMB:
                climb.after_step(self, FEEDBACK_DT)

    def spring_torques(self, compensate=True):
        if not compensate:
            self.compensation.fill(0.)
            return
        data = self.env.robot.data
        poses = data.body_link_pose_w.torch
        spring = self.env.spring_pressure_element.evaluate(poses, data.body_com_pose_w.torch[..., :3],
                                                          self.env.spring_strength)
        self.compensation[:] = self.spring(poses[0].cpu().numpy(),
                                           spring.mount_positions_world[0].cpu().numpy(),
                                           spring.forces_world[0].cpu().numpy())

    def apply_drive(self, request):
        self.request[:] = request

    def policy_effort(self, obs, reference):
        self.obs = obs
        start = perf_counter_ns()
        candidate = self.policy(obs)[0]
        self.effort_ns = perf_counter_ns() - start
        self.error_nm = float(np.max(np.abs(candidate - reference)))
        if self.error_nm > 1e-4:
            raise RuntimeError(f'ONNX differs by {self.error_nm} N m in {self.gain}/{self.phase.name}')
        return candidate if self.backend == 'onnx' else reference

    def control_gimbal(self, base_omega_world):
        data = self.env.robot.data
        poses = data.body_link_pose_w.torch[0].cpu().numpy()
        com = data.body_com_pose_w.torch[0, self.gimbal_links, :3].cpu().numpy()
        speed = data.joint_vel.torch[0, self.gimbal_joints_native].cpu().numpy()
        pitch = float(data.joint_pos.torch[0, self.gimbal_joints_native[1]])
        rotation = Rotation.from_quat(poses[self.gimbal_parents, 3:]).as_matrix()
        axes = np.einsum('nij,nj->ni', rotation, self.gimbal_local_axis)
        anchors = poses[self.gimbal_parents, :3] + np.einsum('nij,nj->ni', rotation, self.gimbal_local_anchor)
        aim = self.data.xmat[1, ::3]
        self.gimbal_yaw = math.atan2(aim[1], aim[0])
        gravity = np.array([0., 0., -9.81])
        pitch_gravity = -np.cross(com[1] - anchors[1], self.gimbal_mass[1] * gravity) @ axes[1]
        if self.gimbal_target is None:
            self.gimbal_aim_error = 0.
            yaw_effort = -2. * speed[0]
            if self.gimbal_target_yaw is not None:
                yaw_error = math.remainder(self.gimbal_target_yaw - self.gimbal_yaw, math.tau)
                self.gimbal_aim_error = abs(yaw_error)
                yaw_rate = (base_omega_world + speed @ axes)[2]
                yaw_moment = np.cross(com - anchors[0], self.gimbal_mass[:, None] * gravity).sum(0)
                yaw_effort = (25. * yaw_error + 2. * (self.gimbal_yaw_rate_ref - yaw_rate)
                              - yaw_moment @ axes[0])
            torque = [yaw_effort, -20. * pitch - .75 * speed[1] + pitch_gravity]
        else:
            error = np.cross(aim, self.gimbal_target)
            self.gimbal_aim_error = math.atan2(np.linalg.norm(error), aim @ self.gimbal_target)
            omega = base_omega_world + speed @ axes
            aim_omega = omega - (omega @ aim) * aim
            yaw_moment = np.cross(com - anchors[0], self.gimbal_mass[:, None] * gravity).sum(0)
            torque = np.array([25., 20.]) * (axes @ error) - np.array([2., .75]) * (axes @ aim_omega)
            torque += [-yaw_moment @ axes[0], pitch_gravity]
        self.gimbal_request[:] = np.clip(torque, -2., 2.)
