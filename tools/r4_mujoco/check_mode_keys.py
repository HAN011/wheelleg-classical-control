import ctypes as c
import json
import math
from pathlib import Path
import subprocess
import sys
import time

status_path, window, worker = Path(sys.argv[1]), int(sys.argv[2], 16), int(sys.argv[3])
win_pid = subprocess.check_output(["xprop", "-id", hex(window), "_NET_WM_PID"], text=True)
assert int(win_pid.split("=")[-1]) == worker, win_pid
active = subprocess.check_output(["xprop", "-root", "_NET_ACTIVE_WINDOW"], text=True)
if "window id #" in active:
    active_window = int(active.split()[-1], 0)
    assert active_window in (0, window), active

xlib = c.CDLL("libX11.so.6")
xtst = c.CDLL("libXtst.so.6")
xlib.XOpenDisplay.argtypes, xlib.XOpenDisplay.restype = [c.c_char_p], c.c_void_p
xlib.XSetInputFocus.argtypes = [c.c_void_p, c.c_ulong, c.c_int, c.c_ulong]
xlib.XGetInputFocus.argtypes = [c.c_void_p, c.POINTER(c.c_ulong), c.POINTER(c.c_int)]
xlib.XSync.argtypes = [c.c_void_p, c.c_int]
xlib.XStringToKeysym.argtypes, xlib.XStringToKeysym.restype = [c.c_char_p], c.c_ulong
xlib.XKeysymToKeycode.argtypes, xlib.XKeysymToKeycode.restype = [c.c_void_p, c.c_ulong], c.c_uint
xtst.XTestFakeKeyEvent.argtypes = [c.c_void_p, c.c_uint, c.c_int, c.c_ulong]
display = xlib.XOpenDisplay(None)
assert display, "X11 unavailable"

def snapshot():
    return json.loads(status_path.read_text())

def wait_for(check, label, timeout=7):
    end = time.monotonic() + timeout
    state = snapshot()
    while not check(state):
        if state["fault"] or state["balance_stop"] or time.monotonic() >= end:
            raise RuntimeError(f"{label}: {state}")
        time.sleep(.06)
        state = snapshot()
    print(label, state, flush=True)
    return state

def key(name, down):
    focus, revert = c.c_ulong(), c.c_int()
    xlib.XGetInputFocus(display, c.byref(focus), c.byref(revert))
    assert focus.value == window, f"Focus changed to {hex(focus.value)}"
    code = xlib.XKeysymToKeycode(display, xlib.XStringToKeysym(name.encode()))
    assert code and xtst.XTestFakeKeyEvent(display, code, down, 0)
    xlib.XSync(display, False)

def tap(name):
    key(name, True)
    time.sleep(.1)
    key(name, False)

initial = snapshot()
assert initial["paused"] and initial["speed_setting_mps"] == 3.0, initial
xlib.XSetInputFocus(display, window, 1, 0)
xlib.XSync(display, False)
tap("1")
assert snapshot()["speed_setting_mps"] == 3.0

def start():
    tap("p")
    wait_for(lambda s: not s["paused"] and s["episode_seconds"] > 1.2, "grounded")

def reset():
    tap("r")
    wait_for(lambda s: s["paused"] and s["episode_seconds"] == 0. and s["fault"] is None, "reset")

start()
for name, sign in (("w", 1), ("Down", -1)):
    key(name, True)
    try:
        wait_for(lambda s: s["motion_key_mps"] == sign * 3 and s["actual_mps"] * sign > .13,
                 f"{name} fixed speed")
    finally:
        key(name, False)
    wait_for(lambda s: abs(s["reference_mps"]) < .01, "released")
reset()
start()
key("q", True)
try:
    wait_for(lambda s: s["leg_ref_m"] == .175 and .175 < s["leg_actual_m"] < .180,
             "17.5 cm lower limit")
finally:
    key("q", False)
reset()
start()
tap("j")
wait_for(lambda s: s["maneuver_result"] == "Jump complete", "jump")
reset()
start()
tap("c")
wait_for(lambda s: s["maneuver_result"] == "Climb complete" and s["both_wheels_on_step"], "climb", timeout=24)
reset()
start()
key("q", True)
try:
    wait_for(lambda s: s["leg_actual_m"] < .235, "lower before spin")
finally:
    key("q", False)
tap("f")
locked = wait_for(lambda s: s["mode"] == "SPIN_CONTROL" and s["gimbal_locked"], "spin locks aim")
target_yaw = locked["gimbal_target_yaw_deg"]
key("w", True)
key("e", True)
try:
    wait_for(lambda s: s["motion_key_mps"] == 3.0 and s["planar_actual_mps"] > .11
             and abs(s["yaw_actual_rpm"] + 90.) < 3. and s["leg_actual_m"] > .25
             and s["gimbal_locked"] and s["gimbal_target_yaw_deg"] == target_yaw
             and s["gimbal_aim_error_deg"] < 1.,
             "spin drive and raise", timeout=24)
finally:
    key("e", False)
    key("w", False)
key("q", True)
try:
    wait_for(lambda s: s["leg_actual_m"] < .238 and s["mode"] == "SPIN_CONTROL", "spin lower", timeout=24)
finally:
    key("q", False)
tap("f")
wait_for(lambda s: s["mode"] == "FOLLOW" and abs(s["yaw_rate_rad_s"]) < .25
         and not s["gimbal_locked"] and s["gimbal_target_yaw_deg"] == target_yaw
         and abs(math.remainder(s["yaw_deg"] - s["gimbal_yaw_deg"], 360.)) < 2.,
         "spin exit aligns chassis to held aim", timeout=24)
key("a", True)
try:
    wait_for(lambda s: math.remainder(s["gimbal_target_yaw_deg"] - target_yaw, 360.) > 25.,
             "follow key moves gimbal target")
finally:
    key("a", False)
wait_for(lambda s: abs(s["turn_command_rad_s"]) < .01
         and abs(math.remainder(s["gimbal_target_yaw_deg"] - s["gimbal_yaw_deg"], 360.)) < 1.
         and abs(math.remainder(s["yaw_deg"] - s["gimbal_yaw_deg"], 360.)) < 2.,
         "chassis follows the new gimbal aim")
reset()
