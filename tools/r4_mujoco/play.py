"""Interactive MuJoCo R4 play, with real-time pacing and held-key controls."""

import json
import math
import os
from pathlib import Path
import time

import glfw
import mujoco as mj

from build_model import ROOT, read
from climb20 import Climb20Config
from h7_modes import Maneuver, Mode
from r4_sim import DRIVE_SPEED, FEEDBACK_DT, LENGTH_RANGE, R4, SUBSTEPS, TURN_RATE


TITLE = 'CSL R4 | MuJoCo | 1 ms Baseline'
FORWARD = (glfw.KEY_W, glfw.KEY_UP)
REVERSE = (glfw.KEY_S, glfw.KEY_DOWN)
LEFT = (glfw.KEY_A, glfw.KEY_LEFT)
RIGHT = (glfw.KEY_D, glfw.KEY_RIGHT)


def play(sim, status):
    if not glfw.init():
        raise RuntimeError('Unable to initialize GLFW on the desktop display')
    window = None
    context = None
    try:
        window = glfw.create_window(1056, 704, TITLE, None, None)
        if not window:
            raise RuntimeError('Unable to create the MuJoCo window')
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        model, data = sim.model, sim.data
        camera, options, perturb = mj.MjvCamera(), mj.MjvOption(), mj.MjvPerturb()
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        camera.distance = 1.24
        camera.azimuth, camera.elevation = 133., -12.
        options.geomgroup[3] = 0
        scene = mj.MjvScene(model, maxgeom=1000)
        # Avoid flickering OpenGL shadow-map artifacts on the step surface.
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        paused, fault, brake = True, None, False
        reset_count, native_total = 0, 0
        cursor = glfw.get_cursor_pos(window)
        accumulator = 0.

        def key_callback(win, key, _scancode, action, _mods):
            nonlocal paused, brake, accumulator, reset_count, fault
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_P and fault is None:
                paused = not paused
                accumulator = 0.
            elif key == glfw.KEY_SPACE:
                brake = True
                sim.stop_maneuvers()
            elif key == glfw.KEY_F and not paused:
                sim.toggle_spin()
            elif key == glfw.KEY_J and not paused:
                direction = (int(any(glfw.get_key(win, k) == glfw.PRESS for k in FORWARD))
                             - int(any(glfw.get_key(win, k) == glfw.PRESS for k in REVERSE)))
                sim.start_maneuver(Maneuver.MOVING_JUMP, direction)
            elif key == glfw.KEY_C and not paused:
                sim.start_maneuver(Maneuver.CLIMB)
            elif key == glfw.KEY_R:
                sim.reset()
                reset_count += 1
                paused, fault, brake = True, None, False
                accumulator = 0.

        def on_mouse(win, x, y):
            nonlocal cursor
            previous_x, previous_y = cursor
            cursor = x, y
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
                camera.azimuth -= (x - previous_x) * .4
                camera.elevation = min(5., max(-85., camera.elevation + (y - previous_y) * .4))

        def on_scroll(_win, _x, y):
            camera.distance = min(4., max(.55, camera.distance * math.exp(-.12 * y)))

        glfw.set_key_callback(window, key_callback)
        glfw.set_cursor_pos_callback(window, on_mouse)
        glfw.set_scroll_callback(window, on_scroll)
        print(f'R4 keyboard ready, MuJoCo {mj.__version__}, PID {os.getpid()}', flush=True)
        last_frame = time.perf_counter()
        last_status = 0.
        climb_key_hint = 'C  Climb 20 cm step' if sim.climb20 else 'C  Climb 2 cm step'
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.perf_counter()
            dt = min(now - last_frame, .10)
            last_frame = now
            focused = glfw.get_window_attrib(window, glfw.FOCUSED)
            forward, reverse, left, right, raise_leg, lower_leg = (
                bool(focused) and any(glfw.get_key(window, key) == glfw.PRESS for key in keys)
                for keys in (FORWARD, REVERSE, LEFT, RIGHT, (glfw.KEY_E,), (glfw.KEY_Q,))
            )
            if not (forward or reverse or left or right):
                brake = False
            driving = not (brake or paused or sim.balance_stop)
            target = (int(forward) - int(reverse)) * DRIVE_SPEED if driving else 0.
            turn = (int(left) - int(right)) * TURN_RATE if driving else 0.
            lift = int(raise_leg) - int(lower_leg) if not paused and not sim.balance_stop else 0
            compute = 0.
            frames = 0
            if not paused:
                accumulator = min(accumulator + dt, .10)
                start = time.perf_counter()
                while accumulator >= FEEDBACK_DT:
                    try:
                        sim.advance(target, turn, lift)
                    except RuntimeError as error:
                        fault = str(error)
                        paused = True
                        print(fault, flush=True)
                        break
                    accumulator -= FEEDBACK_DT
                    frames += 1
                compute = time.perf_counter() - start
                native_total += frames * SUBSTEPS

            world_speed = math.hypot(*data.qvel[:2])
            world_speed_ref = (math.hypot(*sim.spin_xy_velocity_ref)
                               if sim.machine.mode == Mode.SPIN_CONTROL else 0.)
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                camera.lookat[:] = data.xpos[sim.root]
                camera.lookat[2] -= .045
                viewport = mj.MjrRect(0, 0, width, height)
                mj.mjv_updateScene(model, data, options, perturb, camera,
                                   mj.mjtCatBit.mjCAT_ALL, scene)
                mj.mjr_render(viewport, scene, context)
                if sim.spin_preparing:
                    mode = 'Preparing for 90 rpm spin'
                elif sim.machine.mode == Mode.SPIN_CONTROL:
                    mode = 'Spin'
                elif sim.machine.mode == Mode.SPIN_STOP:
                    mode = 'Aligning chassis to gimbal'
                else:
                    mode = sim.phase.name.replace('_', ' ').title() if sim.phase.value else 'Drive'
                if sim.climb20 and sim.maneuver == Maneuver.CLIMB:
                    mode = 'Climb 20 cm | ' + sim.climb20.stage.replace('_', ' ').title()
                if paused:
                    mode = 'Paused | ' + mode
                speed_label = f'Forward ref / actual  {sim.speed_ref:+.2f} / {sim.actual:+.2f} m/s'
                if sim.machine.mode == Mode.SPIN_CONTROL:
                    speed_label = f'Planar ref / actual  {world_speed_ref:.2f} / {world_speed:.2f} m/s'
                telemetry = (
                    f'{mode}\n'
                    f'{speed_label}\n'
                    f'Chassis yaw rate ref / actual  {sim.yaw_rate_ref * 60 / math.tau:+.1f} / '
                    f'{sim.yaw_rate * 60 / math.tau:+.1f} rpm\n'
                    f'Leg ref / actual  {sim.commanded_length * 100:.1f} / {sim.leg_length * 100:.1f} cm'
                    f'  [{LENGTH_RANGE[0] * 100:g}-{LENGTH_RANGE[1] * 100:g}]\n'
                    f'{sim.maneuver_result}'
                )
                if sim.gimbal_target_yaw is not None:
                    telemetry += (
                        f'\nGimbal world yaw  {math.degrees(sim.gimbal_yaw):+.1f} deg'
                        f'  |  target  {math.degrees(sim.gimbal_target_yaw):+.1f} deg'
                        f'  |  chassis offset  {math.degrees(math.remainder(sim.gimbal_yaw - sim.yaw, math.tau)):+.1f} deg'
                    )
                if sim.balance_stop:
                    telemetry = f'Balance stopped | {sim.balance_stop}\nPress R to reset'
                mj.mjr_overlay(mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT,
                               viewport, fault or telemetry, '', context)
                mj.mjr_overlay(mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_BOTTOMLEFT, viewport,
                               'W/S or Up/Down  Drive      A/D or Left/Right  Aim / spin strafe\n'
                               'E/Q  Raise / lower      F  Spin + gimbal lock\n'
                               f'J  Jump      {climb_key_hint}\n'
                               'P  Run / pause      Space  Stop drive / turn      R  Reset      Esc  Exit', '', context)
                glfw.swap_buffers(window)

            if now - last_status >= .10:
                last_status = now
                snapshot = dict(pid=os.getpid(), paused=paused, fault=fault, reset_count=reset_count,
                    native_steps=native_total, episode_seconds=data.time, speed_setting_mps=DRIVE_SPEED,
                    balance_stop=sim.balance_stop, balance_stop_time_s=sim.balance_stop_time,
                    spin_preparing=sim.spin_preparing,
                    feedback_ticks=sim.calls, phase=sim.phase.name, mode=sim.machine.mode.name,
                    gain=sim.gain, maneuver_result=sim.maneuver_result, both_wheels_on_step=sim.on_step,
                    climb_stage=sim.climb20.stage if sim.climb20 else None,
                    motion_key_mps=target, reference_mps=sim.speed_ref, actual_mps=sim.actual,
                    turn_command_rad_s=turn, turn_ref_rad_s=sim.yaw_rate_ref, yaw_rate_rad_s=sim.yaw_rate,
                    yaw_deg=math.degrees(sim.yaw), lift_command=lift,
                    spin_exit_error_deg=(None if sim.spin_exit is None else math.degrees(sim.spin_exit.error)),
                    yaw_target_rpm=sim.yaw_rate_ref * 60 / math.tau,
                    yaw_actual_rpm=sim.yaw_rate * 60 / math.tau,
                    planar_actual_mps=world_speed, spin_planar_target_mps=world_speed_ref,
                    leg_applied_ref_m=sim.commanded_length,
                    gimbal_locked=sim.gimbal_target is not None, gimbal_yaw_deg=math.degrees(sim.gimbal_yaw),
                    gimbal_target_yaw_deg=(None if sim.gimbal_target_yaw is None
                                           else math.degrees(sim.gimbal_target_yaw)),
                    gimbal_aim_error_deg=math.degrees(sim.gimbal_aim_error),
                    leg_ref_m=sim.commanded_length, leg_actual_m=sim.leg_length,
                    pitch_deg=math.degrees(sim.pitch), encoder_distance_m=sim.distance,
                    peak_closure_mm=sim.peak_closure * 1000., last_frame_ms=dt * 1000.,
                    feedback_and_integration_ms=(compute * 1000. / frames if frames else None))
                temporary = status.with_suffix('.tmp')
                temporary.write_text(json.dumps(snapshot, allow_nan=False) + '\n')
                temporary.replace(status)
            if paused or frames == 0:
                time.sleep(.003)
    finally:
        if context is not None:
            context.free()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', type=Path, required=True)
    parser.add_argument('--legacy-step', action='store_true', help='Use the 2 cm step controller')
    args = parser.parse_args()
    config = None if args.legacy_step else Climb20Config(**read(ROOT / 'climb20.json'))
    play(R4(climb20_config=config), args.status)
