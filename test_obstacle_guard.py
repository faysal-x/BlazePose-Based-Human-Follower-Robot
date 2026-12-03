#!/usr/bin/env python3
"""
UGV 2026-10-16 - reactive obstacle ranging and forward-motion guard tests
(run with menv/bin/python).

The main file has no __main__ guard, so (established pattern) behaviour is
verified two ways: the guard policy is exercised directly through
obstacle_guard.py, and the integration is audited as source, because the
tracker can only be imported by running the whole vehicle.

Covered:
  1. Datagram parsing - R:<cm> accepted, BTN_PRESS and malformed payloads
     rejected without raising.
  2. UltrasonicRangeSource staleness - a wired but silent sensor reports
     None (unknown), never a stale number.
  3. Guard policy matrix - clear / ramp / immediate brake / debounced latch /
     hysteresis release / dropout, built from the tracker's SHIPPED
     constants rather than copies.
  4. Standoff rule - the followed person is not an obstacle: the same
     reading is clear while a lock stands and an obstacle once the lock is
     lost. This is the rule that keeps the guard from fighting the follow
     loop, so it is tested on its own.
  5. scale_forward_pwm - zero stays zero, the stall floor holds, output
     never exceeds the demand.
  6. Monocular proximity cue - an empty band reads far, a busy band reads
     near, monotone in between.
  7. Integration audit (human_tracker.py) - flags, objects,
     the uplink receive path, the standoff edge, forward-only scaling before
     the smoothers, the blocked STOP override, HUD, and reset_target_state.
  8. Firmware audit (esp32_ugv_firmware.ino) - pins, telemetry format,
     independent local stop, and the call site in loop().
"""
import ast
import io
import math
import sys
import contextlib

import numpy as np

import obstacle_guard as og

TRACKER = "human_tracker.py"
FIRMWARE = "esp32_ugv_firmware.ino"

tracker_src = open(TRACKER, encoding="utf-8").read()
firmware_src = open(FIRMWARE, encoding="utf-8").read()
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


# Tracker constants, read from the shipped source (AST, not regex, so a
# commented-out line can never satisfy a test).
constants = {}
for node in ast.parse(tracker_src).body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                try:
                    constants[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass


def C(name):
    if name not in constants:
        raise AssertionError(f"constant {name} not found at module level")
    return constants[name]


def make_guard():
    """Build the guard exactly as the tracker configures it."""
    return og.ObstacleGuard(
        stop_cm=C("OBSTACLE_STOP_CM"), slow_cm=C("OBSTACLE_SLOW_CM"),
        min_scale=C("OBSTACLE_MIN_SCALE"),
        block_confirm_frames=C("OBSTACLE_BLOCK_CONFIRM_FRAMES"),
        clear_release_frames=C("OBSTACLE_CLEAR_RELEASE_FRAMES"),
        dropout_scale=C("OBSTACLE_DROPOUT_SCALE"),
        standoff_margin_cm=C("OBSTACLE_STANDOFF_MARGIN_CM"))


def reading(cm, t=0.0):
    return og.RangeReading(float(cm), t, "ultrasonic")


print("=" * 62)
print("1. datagram parsing")
print("=" * 62)
check("R:118 -> 118.0", og.parse_range_datagram("R:118") == 118.0)
check("R:0 -> 0.0", og.parse_range_datagram("R:0") == 0.0)
check("whitespace tolerated", og.parse_range_datagram("  R:42 \n") == 42.0)
check("comma-suffixed payload tolerated",
      og.parse_range_datagram("R:37,extra") == 37.0)
check("BTN_PRESS rejected", og.parse_range_datagram("BTN_PRESS") is None)
check("empty rejected", og.parse_range_datagram("") is None)
check("R:abc rejected", og.parse_range_datagram("R:abc") is None)
check("R:-5 rejected (non-negative only)",
      og.parse_range_datagram("R:-5") is None)
check("R:nan rejected", og.parse_range_datagram("R:nan") is None)
check("STOP rejected", og.parse_range_datagram("STOP") is None)

print()
print("=" * 62)
print("2. ultrasonic source + staleness")
print("=" * 62)
src = og.UltrasonicRangeSource(timeout_s=C("OBSTACLE_SENSOR_TIMEOUT_S"))
check("no reading before any datagram", src.read(now=0.0) is None)
check("feed returns True for a range", src.feed("R:88", 10.0) is True)
check("feed returns False for BTN_PRESS", src.feed("BTN_PRESS", 10.0) is False)
got = src.read(now=10.5)
check("fresh reading returned", got is not None and got.distance_cm == 88.0)
check("reading carries its source", got is not None and got.source == "ultrasonic")
check("stale reading reports unknown",
      src.read(now=10.0 + C("OBSTACLE_SENSOR_TIMEOUT_S") + 0.01) is None)
check("describe reports the last value", "88" in src.describe())

print()
print("=" * 62)
print("3. guard policy matrix (shipped constants)")
print("=" * 62)
check("guard default-off in the shipped config",
      C("USE_OBSTACLE_GUARD") is False)

g = make_guard()
out = g.step(reading(300.0), 0.0)
check("clear -> full scale", out.speed_scale == 1.0)
check("clear -> not blocked", out.blocked is False)
check("clear -> zone clear", out.zone == og.ZONE_CLEAR)

slow_cm = C("OBSTACLE_SLOW_CM")
stop_cm = C("OBSTACLE_STOP_CM")
mid = (stop_cm + slow_cm) / 2.0
g = make_guard()
out = g.step(reading(mid), 0.0)
check("ramp zone -> throttled but not blocked",
      C("OBSTACLE_MIN_SCALE") < out.speed_scale < 1.0 and not out.blocked,
      f"scale={out.speed_scale:.3f} at {mid:.0f}cm")
check("ramp zone -> zone slow", out.zone == og.ZONE_SLOW)

g = make_guard()
out = g.step(reading(stop_cm - 5.0), 0.0)
check("first close reading brakes immediately (latch not yet confirmed)",
      out.speed_scale == 0.0 and out.blocked is False)
g = make_guard()
for _ in range(C("OBSTACLE_BLOCK_CONFIRM_FRAMES")):
    out = g.step(reading(stop_cm - 5.0), 0.0)
check("latch sets after the confirm streak", out.blocked is True)
check("blocked -> hard zero", out.speed_scale == 0.0)
check("blocked -> zone stop", out.zone == og.ZONE_STOP)

release = C("OBSTACLE_CLEAR_RELEASE_FRAMES")
for i in range(release - 1):
    out = g.step(reading(300.0), 0.0)
check("latch holds until the release streak completes", out.blocked is True)
out = g.step(reading(300.0), 0.0)
check("latch releases after the release streak", out.blocked is False)
check("scale restored after release", out.speed_scale == 1.0)

g = make_guard()
out = g.step(None, 0.0)
check("dropout -> degraded flag", out.degraded is True)
check("dropout -> throttles, does not stop",
      out.speed_scale == C("OBSTACLE_DROPOUT_SCALE"))
check("dropout -> zone dropout", out.zone == og.ZONE_DROPOUT)
for _ in range(C("OBSTACLE_BLOCK_CONFIRM_FRAMES")):
    g.step(reading(10.0), 0.0)
out = g.step(None, 0.0)
check("dropout never releases an established latch",
      out.blocked is True and out.speed_scale == 0.0)

print()
print("=" * 62)
print("4. standoff rule: the followed person is not an obstacle")
print("=" * 62)
standoff = 100.0
person_distance = 95.0
g = make_guard()
g.set_standoff(standoff)
out = g.step(reading(person_distance), 0.0)
check("locked: a return at the person's standoff is clear",
      out.zone == og.ZONE_CLEAR and out.speed_scale == 1.0,
      f"{person_distance:.0f}cm while following at {standoff:.0f}cm")
g2 = make_guard()
g2.clear_standoff()
out_unlocked = g2.step(reading(person_distance), 0.0)
check("unlocked: the same return is treated as an obstacle",
      out_unlocked.zone != og.ZONE_CLEAR and out_unlocked.speed_scale < 1.0,
      f"{person_distance:.0f}cm with no lock")
g3 = make_guard()
g3.set_standoff(standoff)
out_close = g3.step(reading(30.0), 0.0)
check("locked: something between car and person still stops",
      out_close.zone == og.ZONE_STOP and out_close.speed_scale == 0.0)
check("set_standoff(None) is ignored, not stored",
      (lambda gg: (gg.set_standoff(None), gg.standoff_cm is None)[1])(make_guard()))

print()
print("=" * 62)
print("5. forward-PWM scaling")
print("=" * 62)
clear = og.GuardOutput(1.0, False, False, og.ZONE_CLEAR, 300.0)
half = og.GuardOutput(0.5, False, False, og.ZONE_SLOW, 60.0)
zero = og.GuardOutput(0.0, True, False, og.ZONE_STOP, 20.0)
check("clear passes the demand through",
      og.scale_forward_pwm(170, clear) == 170)
check("ramp scales the demand", og.scale_forward_pwm(170, half) == 85)
check("stop zeroes the demand", og.scale_forward_pwm(170, zero) == 0)
check("zero demand stays zero", og.scale_forward_pwm(0, clear) == 0)
check("never exceeds the demand", og.scale_forward_pwm(40, clear) == 40)
check("sub-stall result becomes a stop, not a creep",
      og.scale_forward_pwm(170, og.GuardOutput(0.1, False, False,
                                               og.ZONE_SLOW, 40.0),
                           min_running_pwm=C("MIN_CREEP_SPEED")) == 0)
check("result above the stall floor is kept",
      og.scale_forward_pwm(170, og.GuardOutput(0.6, False, False,
                                               og.ZONE_SLOW, 80.0),
                           min_running_pwm=C("MIN_CREEP_SPEED")) == 102)

print()
print("=" * 62)
print("6. monocular proximity cue")
print("=" * 62)
vision = og.VisionProximitySource(
    roi_top=C("VISION_OBSTACLE_ROI_TOP"),
    full_fraction=C("VISION_OBSTACLE_FULL_FRACTION"),
    far_cm=C("OBSTACLE_SLOW_CM"))
flat = np.full((360, 480, 3), 110, dtype=np.uint8)
tile = np.zeros((360, 480, 3), dtype=np.uint8)
tile[::6, :] = 255
tile[:, ::6] = 255
far = vision.measure(flat, 0.0)
near = vision.measure(tile, 0.0)
check("empty band reads far", far is not None and
      far.distance_cm >= C("OBSTACLE_SLOW_CM") * 0.8,
      f"{far.distance_cm:.0f}cm")
check("busy band reads near", near is not None and
      near.distance_cm < C("OBSTACLE_SLOW_CM") * 0.5,
      f"{near.distance_cm:.0f}cm")
check("cue is monotone (busy is closer than empty)",
      near.distance_cm < far.distance_cm)
check("cue labels itself as vision", near.source == "vision")
check("None frame is rejected", vision.measure(None, 0.0) is None)

print()
print("=" * 62)
print("7. integration audit - tracker")
print("=" * 62)
for flag in ("USE_OBSTACLE_GUARD", "USE_ULTRASONIC_OBSTACLE",
             "USE_VISION_OBSTACLE", "OBSTACLE_UDP_LISTEN_PORT",
             "OBSTACLE_STOP_CM", "OBSTACLE_SLOW_CM", "OBSTACLE_MIN_SCALE",
             "OBSTACLE_BLOCK_CONFIRM_FRAMES",
             "OBSTACLE_CLEAR_RELEASE_FRAMES", "OBSTACLE_SENSOR_TIMEOUT_S",
             "OBSTACLE_DROPOUT_SCALE", "OBSTACLE_STANDOFF_MARGIN_CM",
             "VISION_OBSTACLE_ROI_TOP", "VISION_OBSTACLE_FULL_FRACTION"):
    check(f"flag defined: {flag}", f"\n{flag} = " in tracker_src)

check("obstacle_guard imported behind an ImportError guard",
      "from obstacle_guard import" in tracker_src and
      "ObstacleGuard = UltrasonicRangeSource" in tracker_src)
check("guard object constructed", "obstacle_guard = (ObstacleGuard(" in tracker_src)
check("sonar source constructed", "_ultrasonic = (UltrasonicRangeSource(" in tracker_src)
check("vision cue constructed", "_vision_proximity = (VisionProximitySource(" in tracker_src)
check("uplink socket is bound and non-blocking",
      '_telemetry_sock.bind(("", OBSTACLE_UDP_LISTEN_PORT))' in tracker_src and
      "_telemetry_sock.setblocking(False)" in tracker_src)
check("uplink poll reads datagrams", "def poll_obstacle_telemetry(now):" in tracker_src and
      "_telemetry_sock.recvfrom(64)" in tracker_src)
check("BTN_PRESS is handled on the uplink (previously unread)",
      'if text == "BTN_PRESS":' in tracker_src)
check("uplink feeds the sonar with the loop clock",
      "_ultrasonic.feed(text, now)" in tracker_src)
check("guard is stepped once per frame", "obstacle_guard.step(_obstacle_reading, now)" in tracker_src)
check("standoff is set only on the lock edge",
      "if (person_locked and not _obstacle_prev_locked and" in tracker_src and
      "obstacle_guard.set_standoff(_obstacle_reading.distance_cm)" in tracker_src)
check("standoff clears whenever the target is not locked",
      "obstacle_guard.clear_standoff()" in tracker_src)
check("standoff and latch cleared in reset_target_state",
      tracker_src.split("def reset_target_state")[1]
      .split("# MAIN LOOP")[0].count("obstacle_guard") >= 2)

scale_idx = tracker_src.index("straight_pwm = scale_forward_pwm(")
check("guard scales FORWARD drive only (turn_pwm untouched)",
      "scale_forward_pwm(\n                    straight_pwm, obstacle_output," in tracker_src and
      "scale_forward_pwm(\n                    turn_pwm" not in tracker_src)
check("scaling happens before the command smoothers",
      scale_idx < tracker_src.index("if USE_COMMAND_SMOOTHING:"))
check("scaling happens before the commanded value is recorded",
      scale_idx < tracker_src.index("_prev_pwm_for_motor = straight_pwm"))
check("scaling uses the stall floor",
      "min_running_pwm=MIN_CREEP_SPEED" in tracker_src)
check("rotation is never blocked (no guard branch in the search arm)",
      "obstacle_guard" not in tracker_src.split("# ---------------- CONTROL ----------------")[1]
      .split("# ---------------- COMMAND DISPATCH ----------------")[0]
      .split("if USE_OBSTACLE_GUARD and obstacle_output is not None and\n"
             "                obstacle_output.blocked")[0])
check("confirmed latch forces STOP in dispatch",
      'desired_message = "STOP"\n            straight_pwm = 0\n'
      '            command_text = (f"OBSTACLE "' in tracker_src)
check("HUD reports the guard", "obstacle_guard.last_output.hud()" in tracker_src)

print()
print("=" * 62)
print("8. integration audit - firmware")
print("=" * 62)
check("sonar pins declared",
      "RANGE_TRIG_PIN = 4" in firmware_src and "RANGE_ECHO_PIN = 34" in firmware_src)
check("pins driven in setup()",
      "pinMode(RANGE_TRIG_PIN, OUTPUT);" in firmware_src and
      "pinMode(RANGE_ECHO_PIN, INPUT);" in firmware_src)
check("telemetry uses the R:<cm> format the host parses",
      'snprintf(payload, sizeof(payload), "R:%.0f", rangeLastCm)' in firmware_src)
check("telemetry goes to the existing uplink port",
      "udp.beginPacket(PYTHON_PC_IP, PYTHON_PC_PORT);" in firmware_src)
check("rangefinder serviced from loop()",
      "serviceRangeSensor();" in firmware_src)
check("local hard stop is independent of the host",
      "if (rangeStopActive) {" in firmware_src and
      "stopAll();" in firmware_src.split("if (rangeStopActive) {")[1])
check("local stop clears with hysteresis",
      "FIRMWARE_CLEAR_CM" in firmware_src and
      "rangeStopActive = false;" in firmware_src)
check("no-echo is unknown, not clear",
      "RANGE_INVALID_CM" in firmware_src and
      "rangeLastCm <= FIRMWARE_STOP_CM" in firmware_src)

print()
if failures:
    print(f"FAILED: {len(failures)} check(s)")
    for name in failures:
        print(f"  - {name}")
    sys.exit(1)
print("ALL CHECKS PASSED")
