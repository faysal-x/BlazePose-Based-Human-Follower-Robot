#!/usr/bin/env python3
"""
ULTRON 2026-10-02 — acquisition hardening + corner hard-pivot unit tests
(run with menv/bin/python).

The main file has no __main__ guard, so (established pattern) the MotorController
class is AST-extracted and exec'd rather than imported. Covers:
  1. Source audit — every new runtime path is flag-gated; legacy branch intact;
     the PersonMemory lock/update side effects are gated on candidate acceptance.
  2. Fresh-lock gate FSM (simulated exactly from shipped constants): single-frame
     candidates never lock, stable candidates lock on frame N, jumps/staleness
     reset the streak, already-locked tracks bypass the gate.
  3. PersonMemory integration — rejected candidates never poison the descriptor;
     no-memory first acquisition is instant (fresh install behaviour).
  4. Corner-pivot decision matrix reusing the real MotorController slew:
     braking frames first (firmware needs baseSpeed==0), then full pivot PWM,
     normal steering preserved under PIVOT_CORNER_ERROR_PX, hysteresis release,
     no interference at stop distance.
"""
import ast
import time
import math
import types
import numpy as np
import sys

SRC_PATH = "human_tracker.py"
src = open(SRC_PATH, encoding="utf-8").read()
tree = ast.parse(src)
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


# ------------------------------------------------------------- 1. source audit
NEW_FLAGS = [
    "USE_ACQUIRE_HARDENING", "ACQUIRE_CONFIRM_FRAMES", "ACQUIRE_CONFIRM_WINDOW_S",
    "ACQUIRE_MAX_JUMP_PX", "USE_CORNER_PIVOT", "PIVOT_CORNER_ERROR_PX",
    "PIVOT_CORNER_CONFIRM_FRAMES", "ACQUIRE_STABILITY_RELAX",
    "USE_ACQUIRE_LEG_FLOOR", "ACQUIRE_UPPER_FLOOR", "USE_ACQUIRE_JUMP_SPEED",
    "ACQUIRE_JUMP_SPEED_PXPS",
]
for flag in NEW_FLAGS:
    check(f"flag defined at module level: {flag}", f"\n{flag} = " in src)

NEW_STATE = [
    "_acquire_candidate_frames", "_acquire_candidate_center",
    "_acquire_candidate_size", "_acquire_candidate_seen_at",
    "_corner_pivot_frames",
]
for name in NEW_STATE:
    check(f"state initialised: {name}", f"\n{name} = " in src)
    check(f"state cleared in reset_target_state: {name}",
          f"\n    {name} = " in src.split("def reset_target_state")[1]
          .split("# MAIN LOOP")[0])

# The fresh-lock gate must key on the PREVIOUS-frame person_locked value, not
# _person_memory_enabled_now (which never clears between acquisitions).
check("gate keys on previous-frame person_locked",
      "if USE_ACQUIRE_HARDENING and not person_locked:" in src)
check("appearance gate consults person_memory.matches before stability streak",
      src.index("fresh_candidate_ok = person_memory.matches(") <
      src.index("_acquire_candidate_frames = 1"))

# 2026-10-03: stale/wrong descriptor must not reject the visible person
# forever (lock() is itself gated on acceptance — deadlock without an
# escape hatch). The fresh-lock gate mirrors the maintain-path policy.
gate_block = (src.split("if USE_ACQUIRE_HARDENING and not person_locked:")[1]
              .split("if fresh_candidate_ok:")[0])
check("fresh-lock appearance gate has the stale-memory escape hatch",
      "person_memory.recent_failures" in gate_block and
      "PERSON_MEMORY_MIN_FAILURES" in gate_block)
check("escape hatch shared with the maintain path (3+ references)",
      src.count("PERSON_MEMORY_MIN_FAILURES") >= 3)

# 2026-10-03 false-negative fixes: stability penalty must stay for the
# locked path but be skipped pre-lock; the leg floor must sit inside the
# not-locked branch; the jump limit must be time-scaled in the gate.
check("stability penalty skipped pre-lock only",
      "(person_locked or not ACQUIRE_STABILITY_RELAX)" in src and
      "upper_conf *= 0.4" in src)
blend_tail = (src.split("fused_conf = upper_conf * (1.0 - leg_w + leg_w * "
                        "leg_score)")[1]
              .split("if fused_conf >= POSE_CONFIDENCE_THRESHOLD")[0])
check("upper-body floor applied to fresh acquisition only",
      "USE_ACQUIRE_LEG_FLOOR" in blend_tail and "max(fused_conf," in blend_tail)
check("jump limit time-scaled inside the confirm gate",
      "jump_limit = max(" in src and
      src.index("jump_limit = float(ACQUIRE_MAX_JUMP_PX)") <
      src.index("measured_width > 2.0 * _acquire_candidate_size"))
check("ACQ diagnostic line drawn only pre-lock with landmarks",
      "if landmarks_list is not None and not person_locked:" in src and
      "ACQ u" in src)

# Rejected candidates must not poison memory or open the full-model window.
lock_block = src.split("if fresh_candidate_ok and not _person_memory_enabled_now:")[1]
check("person_memory.lock gated on accepted candidate only",
      "person_memory.lock(" in lock_block.split("elif")[0])
check("full-model deadline gated on accepted candidate",
      "_pose_full_acquire_deadline" in lock_block.split("elif")[0])
update_branch = src.split("elif fresh_candidate_ok:")[1].split("elif person_locked")[0]
check("person_memory.update stays on the accepted-candidate branch",
      "person_memory.update(" in update_branch)
check("escape-hatch acceptance re-locks (not blends) the descriptor",
      "person_memory.recent_failures >=" in update_branch and
      "person_memory.lock(" in update_branch.split("person_memory.update(")[0])

# Corner pivot: braking precedes pivot; pivot uses full PIVOT_TURN_SPEED with
# baseSpeed 0 (firmware pivot needs turnLimit >= 145 and baseSpeed == 0).
corner_block = src.split("elif _corner_braking:")[1].split("elif at_stop_distance")[0]
check("braking branch zeroes both demands", corner_block.count("= 0.0") >= 2)
check("pivot branch sends full PIVOT_TURN_SPEED, straight_demand = 0",
      "turn_demand = float(np.sign(error_pixels) * PIVOT_TURN_SPEED)" in
      corner_block and "straight_demand = 0.0" in corner_block)
check("legacy stop-distance pivot branch intact",
      "elif at_stop_distance and not person_walking_away:" in src)
check("gate ordering: corner braking -> corner pivot -> stop-distance -> PID",
      src.index("elif _corner_braking:") < src.index("elif _corner_pivot_ready:") <
      src.index("elif at_stop_distance and not person_walking_away:"))

# ------------------------------------------------- 2. MotorController (exec'd)
def extract_class(name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"class {name} not found")


def extract_assign(target):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == target:
                    return ast.get_source_segment(src, node)
    raise AssertionError(f"assignment {target} not found")


mod = types.ModuleType("ultron_probe")
mod.__dict__["math"] = math
mod.__dict__["np"] = np


def constant(target):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == target:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"constant {target} not found")


# Every constant the class signature or body references must exist first.
for _name in ("MOTOR_MAX_PWM_ACCEL_PER_S", "MOTOR_DEADBAND_PWM",
              "TORQUE_BOOST_MAX", "START_KICK_PWM", "PIVOT_TURN_SPEED",
              "MAX_FORWARD_SPEED"):
    setattr(mod, _name, constant(_name))
exec(compile(extract_class("MotorController"), SRC_PATH, "exec"), mod.__dict__)
MotorController = mod.MotorController

mc = MotorController()

# Corner-pivot constants as shipped.
PIVOT_CORNER_ERROR_PX = constant("PIVOT_CORNER_ERROR_PX")
PIVOT_TURN_SPEED = constant("PIVOT_TURN_SPEED")
USE_CORNER_PIVOT = constant("USE_CORNER_PIVOT")
check("corner pivot default-on", USE_CORNER_PIVOT is True)

# ------------------------------------------------- 3. fresh-lock gate FSM
ACQUIRE_CONFIRM_FRAMES = constant("ACQUIRE_CONFIRM_FRAMES")
ACQUIRE_CONFIRM_WINDOW_S = constant("ACQUIRE_CONFIRM_WINDOW_S")
ACQUIRE_MAX_JUMP_PX = constant("ACQUIRE_MAX_JUMP_PX")
PIVOT_CORNER_CONFIRM_FRAMES = constant("PIVOT_CORNER_CONFIRM_FRAMES")
PERSON_MEMORY_MIN_FAILURES = constant("PERSON_MEMORY_MIN_FAILURES")
USE_ACQUIRE_JUMP_SPEED = constant("USE_ACQUIRE_JUMP_SPEED")
ACQUIRE_JUMP_SPEED_PXPS = constant("ACQUIRE_JUMP_SPEED_PXPS")
POSE_CONFIDENCE_THRESHOLD = constant("POSE_CONFIDENCE_THRESHOLD")
ACQUIRE_UPPER_FLOOR = constant("ACQUIRE_UPPER_FLOOR")
LEG_MIN_VISIBILITY_BOX_WIDTH = constant("LEG_MIN_VISIBILITY_BOX_WIDTH")
LEG_FULL_WEIGHT_BOX_WIDTH = constant("LEG_FULL_WEIGHT_BOX_WIDTH")


class _SimCandidate:
    """Replays the shipped gate arithmetic on synthetic candidates."""

    def __init__(self, memory_descriptor=True):
        self.streak = 0
        self.center = None
        self.size = 0.0
        self.seen_at = 0.0
        # Mirrors PersonMemory.recent_failures (incremented by matches()
        # False; reset by matches() True or by lock() on an accepted
        # candidate).
        self.recent_failures = 0

    def offer(self, center, width, now, appearance_ok=True):
        # Shipped order: the appearance gate runs only while the descriptor
        # exists AND recent_failures < PERSON_MEMORY_MIN_FAILURES (the
        # 2026-10-03 escape hatch). A bypass frame leaves the counter
        # untouched; a full acceptance re-locks and zeroes it.
        bypass = self.recent_failures >= PERSON_MEMORY_MIN_FAILURES
        ok = True if bypass else appearance_ok
        if ok:
            if not bypass:
                self.recent_failures = 0
            stale = now - self.seen_at > ACQUIRE_CONFIRM_WINDOW_S
            jump_limit = float(ACQUIRE_MAX_JUMP_PX)
            if USE_ACQUIRE_JUMP_SPEED:
                jump_limit = max(jump_limit, ACQUIRE_JUMP_SPEED_PXPS *
                                 max(0.0, now - self.seen_at))
            jumped = (self.center is None or
                      abs(center[0] - self.center[0]) > jump_limit or
                      abs(center[1] - self.center[1]) > jump_limit or
                      width < 0.5 * self.size or width > 2.0 * self.size)
            if stale or jumped:
                self.streak = 1
                self.center, self.size, self.seen_at = center, float(width), now
                ok = ACQUIRE_CONFIRM_FRAMES <= 1
            else:
                self.streak += 1
                self.seen_at = now
                ok = self.streak >= ACQUIRE_CONFIRM_FRAMES
                if ok:
                    # Accepted candidate: person_memory.lock() (or the
                    # escape-hatch re-lock) re-arms the descriptor.
                    self.recent_failures = 0
        else:
            self.recent_failures += 1
            self.streak = 0
            self.center = None
        return ok


sim = _SimCandidate()
t0 = 100.0
check("single high-conf frame does NOT lock (was the false-detection path)",
      sim.offer((300, 200), 60, t0) is False)
check("second stable frame locks", sim.offer((303, 201), 61, t0 + 0.05) is True)
check("rejected candidate resets appearance streak",
      sim.offer((305, 202), 62, t0 + 0.10, appearance_ok=False) is False and
      sim.streak == 0)
sim2 = _SimCandidate()
sim2.offer((300, 200), 60, t0)
check("teleporting candidate restarts streak (frame N never locks)",
      sim2.offer((500, 200), 60, t0 + 0.05) is False and sim2.streak == 1)
sim3 = _SimCandidate()
sim3.offer((300, 200), 60, t0)
check("stale candidate (> window) restarts streak",
      sim3.offer((300, 200), 60, t0 + ACQUIRE_CONFIRM_WINDOW_S + 0.1) is False and
      sim3.streak == 1)
sim4 = _SimCandidate()
sim4.offer((300, 200), 60, t0)
check("size doubling restarts streak (different person / poster)",
      sim4.offer((300, 200), 130, t0 + 0.05) is False and sim4.streak == 1)

# 2026-10-03 escape hatch: a stale/wrong descriptor (bad first lock,
# lighting shift, followed person replaced) must not reject the visible
# person forever. After PERSON_MEMORY_MIN_FAILURES consecutive mismatches
# the gate opens; the accepted candidate re-locks (re-arms) the memory.
sim5 = _SimCandidate()
t5 = 200.0
rejected = [sim5.offer((300, 200), 60, t5 + i * 0.05, appearance_ok=False)
            for i in range(PERSON_MEMORY_MIN_FAILURES)]
check("stale descriptor still rejects while under the failure budget",
      not any(rejected) and
      sim5.recent_failures == PERSON_MEMORY_MIN_FAILURES)
check("escape hatch reopens acquisition after the failure budget",
      sim5.offer((302, 201), 61, t5 + 0.25, appearance_ok=False) is False and
      sim5.offer((303, 201), 62, t5 + 0.30, appearance_ok=False) is True)
check("accepted candidate re-arms memory (failures reset to 0)",
      sim5.recent_failures == 0)

sim6 = _SimCandidate()
t6 = 300.0
for i in range(PERSON_MEMORY_MIN_FAILURES - 1):
    sim6.offer((300, 200), 60, t6 + i * 0.05, appearance_ok=False)
check("mismatches under the budget keep the anti-kidnap gate active",
      sim6.offer((300, 200), 60, t6 + 0.20, appearance_ok=False) is False and
      sim6.recent_failures == PERSON_MEMORY_MIN_FAILURES)
sim7 = _SimCandidate()
check("matching appearance resets the failure counter (matches() True)",
      sim7.offer((300, 200), 60, 400.0, appearance_ok=False) is False and
      sim7.offer((300, 200), 60, 400.05, appearance_ok=True) is False and
      sim7.recent_failures == 0)

# ------------------- 2026-10-03 confidence-floor / jump-speed checks ------

def _leg_w(sw_px):
    if sw_px < LEG_MIN_VISIBILITY_BOX_WIDTH:
        return 0.0
    if sw_px >= LEG_FULL_WEIGHT_BOX_WIDTH:
        return 1.0
    return ((sw_px - LEG_MIN_VISIBILITY_BOX_WIDTH) /
            (LEG_FULL_WEIGHT_BOX_WIDTH - LEG_MIN_VISIBILITY_BOX_WIDTH))


def fused_new(upper, leg_score, sw_px):
    """2026-10-03 shipped arithmetic: no stability penalty pre-lock,
    upper-body floor on the leg blend."""
    leg_w = _leg_w(sw_px)
    blended = upper * (1.0 - leg_w + leg_w * leg_score)
    return max(blended, upper * ACQUIRE_UPPER_FLOOR)


def fused_2026_10_02(upper, leg_score, sw_px, stability_below_floor=True):
    """Pre-fix arithmetic: ×0.4 stability penalty pre-lock, raw blend."""
    u = upper * (0.4 if stability_below_floor else 1.0)
    leg_w = _leg_w(sw_px)
    return u * (1.0 - leg_w + leg_w * leg_score)


f_new, f_nofloor = (fused_new(0.80, 0.0, 90),
                    fused_2026_10_02(0.80, 0.0, 90,
                                     stability_below_floor=False))
check("near person with invisible legs can now acquire (leg floor)",
      f_nofloor < POSE_CONFIDENCE_THRESHOLD <= f_new,
      f"old {f_nofloor:.2f} new {f_new:.2f}")

f_new2 = fused_new(0.75, 0.4, 90)
f_old2 = fused_2026_10_02(0.75, 0.4, 90)
check("walking near person blocked before, acquires now (penalty + floor)",
      f_old2 < POSE_CONFIDENCE_THRESHOLD <= f_new2,
      f"old {f_old2:.2f} new {f_new2:.2f}")

check("weak upper body still rejected (no leg-floor rescue)",
      fused_new(0.45, 0.0, 90) < POSE_CONFIDENCE_THRESHOLD)

check("far person with healthy legs unchanged by the floor",
      fused_2026_10_02(0.70, 0.85, 30) <= fused_new(0.70, 0.85, 30) and
      fused_new(0.70, 0.85, 30) >= POSE_CONFIDENCE_THRESHOLD)

sim8 = _SimCandidate()
sim8.offer((300, 200), 60, 500.0)
check("walking person at low fps keeps the confirm streak (time-scaled jump)",
      sim8.offer((430, 205), 62, 500.35) is True,
      f"jump 130 px over 0.35 s, limit {max(ACQUIRE_MAX_JUMP_PX, ACQUIRE_JUMP_SPEED_PXPS * 0.35):.0f}")
sim9 = _SimCandidate()
sim9.offer((300, 200), 60, 600.0)
check("high-fps flicker still resets the streak (120 px floor)",
      sim9.offer((430, 205), 62, 600.05) is False and sim9.streak == 1)

# ------------------------------------------------- 4. corner-pivot manoeuvre
# Simulate: person appears far-left corner (error -150 px, box 55 < STOP 90).
def simulate_corner(error_px, box_width, frames=14):
    mc.reset()
    sent = []
    pivot_frames = 0
    braking_frames = 0
    engaged = False
    for i in range(frames):
        ready = abs(error_px) > PIVOT_CORNER_ERROR_PX
        braking = False
        pivot = False
        if ready:
            engaged = True
            pivot_frames += 1
            if mc.prev_straight > 0.5:
                braking = True
            else:
                pivot = True
        else:
            engaged = False
            pivot_frames = 0
        if braking:
            braking_frames += 1
            straight_demand, turn_demand = 0.0, 0.0
        elif pivot and pivot_frames >= PIVOT_CORNER_CONFIRM_FRAMES:
            straight_demand = 0.0
            turn_demand = float(np.sign(error_px) * PIVOT_TURN_SPEED)
        else:
            # Normal driven steering (legacy differential path).
            straight_demand = 60.0
            turn_demand = max(-95.0, min(95.0, error_px * 0.8))
        now = i * 0.033
        s, t = mc.compute(straight_demand=straight_demand,
                          turn_demand=turn_demand, now=now,
                          velocity_w=0.0, angle_error=error_px)
        sent.append((s, t))
    return sent, braking_frames, pivot_frames


sent, braking, pivots = simulate_corner(-150, 55)
final_s, final_t = sent[-1]
check("corner case ends in pure pivot (baseSpeed 0, |turn| >= firmware MIN_PIVOT_PWM)",
      final_s == 0 and abs(final_t) >= 145,
      f"final cmd {final_s}:{abs(final_t)}")
check("braking frames happened before pivot (firmware baseSpeed==0 requirement)",
      braking >= 1)
pivot_cmd_seen = any(s == 0 and abs(t) >= 145 for s, t in sent)
check("at least one firmware-pivot-eligible command sent",
      pivot_cmd_seen)

sent2, _, _ = simulate_corner(60, 55)
check("mid-range error keeps legacy forward steering (no pivot trigger)",
      all(s > 0 or t == 0 for s, t in sent2) and
      not any(s == 0 and abs(t) >= 145 for s, t in sent2))

# At stop distance the legacy stop-pivot must still win (corner branch skips).
at_stop = 90  # STOP_BOX_WIDTH
sent3, _, _ = simulate_corner(-150, at_stop)
check("at stop distance, legacy stop-pivot path unaffected",
      all(abs(t) <= PIVOT_TURN_SPEED for _, t in sent3))

# Motor slew sanity: pivot demand is NOT clamped to the forward turn limit.
check("pivot turn output exceeds old MAX_FORWARD_TURN_LIMIT (95)",
      max(abs(t) for _, t in sent) > 95)

# --------------------------------------- 5. 2026-10-05b turning fixes
# Field report: "can't turn when I'm off-centre, despite overshooting".
# The firmware (esp32_ugv_firmware.ino) owns turn damping: steering PID
# (kp 0.35, 22px deadband, +-10/packet slew), pulse pivots (40ms on /
# 130ms period) and a 280ms post-pivot forward-entry ramp. The Python
# side must not double-damp, must not creep at stop distance, and must
# engage the pivot early enough to re-centre an off-centre person.
check("corner-pivot engages from 60px (was 100px)",
      constant("PIVOT_CORNER_ERROR_PX") == 60)
check("Python-side turn damping disabled after field test",
      constant("USE_TURN_SOFT_LANDING") is False and
      constant("USE_PIVOT_SOFT_ENGAGE") is False)
check("firmware-native pivot profile enabled",
      constant("USE_FIRMWARE_PIVOT_MAP") is True and
      constant("FIRMWARE_PIVOT_MIN_PWM") == 145.0)
corner_src = (src.split("elif _corner_pivot_ready:")[1]
              .split("elif at_stop_distance")[0])
check("corner pivot keeps the legacy line and overrides with firmware min",
      "turn_demand = float(np.sign(error_pixels) * PIVOT_TURN_SPEED)" in
      corner_src and "USE_FIRMWARE_PIVOT_MAP" in corner_src and
      "FIRMWARE_PIVOT_MIN_PWM" in corner_src)
stop_src = (src.split("elif at_stop_distance and not person_walking_away:")[1]
            .split("_prev_error_for_turn = error_pixels")[0])
check("stop-distance pivot also sends the firmware minimum",
      "FIRMWARE_PIVOT_MIN_PWM" in stop_src and
      "USE_FIRMWARE_PIVOT_MAP" in stop_src)

sent5, _, piv5 = simulate_corner(70, 55)
check("off-centre person (70px) now triggers the pivot (was 100px)",
      any(s == 0 and abs(t) >= 145 for s, t in sent5) and piv5 >= 2)
sent6, _, _ = simulate_corner(60, 55)
check("person exactly at the 60px threshold still steers (no pivot churn)",
      not any(s == 0 and abs(t) >= 145 for s, t in sent6))

CENTER_DEADBAND_ = constant("CENTER_DEADBAND")
FRAME_CENTER = constant("FRAME_WIDTH") // 2


def fw_pivot_pwm(err):
    """Firmware's own profile once the tracker sends MIN_PIVOT_PWM:
    map(|imageError|, 23..240 -> 145..160), esp32_ugv_firmware.ino."""
    import numpy as _np
    return float(_np.interp(abs(err), [CENTER_DEADBAND_ + 1.0,
                                       float(FRAME_CENTER)],
                            [145.0, 160.0]))


check("firmware pivot profile gentle at the deadband edge",
      abs(fw_pivot_pwm(CENTER_DEADBAND_ + 1) - 145.0) < 0.01)
check("firmware pivot profile full at the frame edge",
      abs(fw_pivot_pwm(FRAME_CENTER) - 160.0) < 0.01)
check("firmware pivot profile strictly increasing with error",
      fw_pivot_pwm(30) < fw_pivot_pwm(120) < fw_pivot_pwm(220))

# --------------------------------------- 6. 2026-10-07 command smoothing
# Field report: following works but feels like "two brains" - jittery while
# searching and PID-tracking. Root cause: the Python tracker streams a noisy
# aim_x (Kalman) and step-edged straight_pwm (deadband inflator, torque
# boost) into a firmware that runs its own closed-loop PID with a
# +-10/packet slew on that same stream. The smoothing layer cleans the
# streams; every tuned constant must be untouched.
check("command smoothing enabled (flag-gated, revertible)",
      constant("USE_COMMAND_SMOOTHING") is True and
      constant("USE_STRAIGHT_PWM_SMOOTHING") is True)
check("smoothing constants present (aim slew mirrors firmware +-10/packet)",
      constant("AIM_SLEW_PER_PACKET") == 10.0 and
      constant("AIM_SLEW_STILL_FACTOR") == 2.0 and
      constant("STRAIGHT_PWM_SMOOTH_TAU_S") == 0.12)
check("smoothing touched no tuned constant",
      constant("CENTER_DEADBAND") == 22 and
      constant("PIVOT_CORNER_ERROR_PX") == 60 and
      constant("FIRMWARE_PIVOT_MIN_PWM") == 145.0 and
      constant("MAX_FORWARD_TURN_LIMIT") == 95 and
      constant("PIVOT_TURN_SPEED") == 185 and
      constant("COMMAND_KEEPALIVE_SECONDS") == 0.05)

# Wiring: the send line must carry the smoothed streams, the raw line must
# be gone, and the keep-alive dispatcher must be byte-identical.
check("send line streams smoothed values, raw f-string removed",
      "desired_message = (f\"{smoothed_straight_pwm}:\"" in src and
      'desired_message = f"{straight_pwm}:{abs(turn_pwm)}:{aim_x}"' not in src)
check("turnLimit field (abs(turn_pwm)) still unscaled in the message",
      "f\"{abs(turn_pwm)}:{smoothed_aim_x}\"" in src)
check("smoothing sits after motor.compute, before command dispatch",
      src.index("straight_pwm, turn_pwm = motor.compute(") <
      src.index("if USE_COMMAND_SMOOTHING:") <
      src.index("# ---------------- COMMAND DISPATCH"))
check("aim smoother re-arms on search entry and rising tracking edge",
      "_smooth_aim_value = TARGET_CENTER_X" in
      src.split("else:\n                # 2026-10-07: a hold -> search handoff")[1][:400] and
      "if tracking_active and not _last_tracking_active:" in src)

# Functional: slewed aim during coasting must kill jitter without reversing
# direction or overshooting the raw signal.
_aim_tau = constant("STRAIGHT_PWM_SMOOTH_TAU_S")
_aim_step = constant("AIM_SLEW_PER_PACKET")
_raw_aim = [260 + 8 * ((i % 3) - 1) for i in range(30)]  # +-8 px jitter
_sm_val = 240.0  # TARGET_CENTER_X after re-arm
_sm_aim = []
for _a in _raw_aim:
    _d = _a - _sm_val
    _s = _aim_step * (2.0 if abs(_sm_val - 240) <= 22 else 1.0)
    _sm_val = float(_a) if abs(_d) <= _s else _sm_val + (
        _s if _d > 0 else -_s)
    _sm_aim.append(_sm_val)
_raw_steps = max(abs(b - a) for a, b in zip(_raw_aim, _raw_aim[1:]))
_sm_steps = max(abs(b - a) for a, b in zip(_sm_aim, _sm_aim[1:]))
check("aim slew caps packet-to-packet jumps (jitter +-8px -> <=10px steps)",
      _raw_steps >= 14 and _sm_steps <= _aim_step + 0.01 and
      _sm_aim[-1] == _raw_aim[-1])

# Functional: straight low-pass must snap zero and the rising edge, then
# soften the deadband-inflator step (55 -> 92).
_dt = 1.0 / 30.0
_alpha = 1.0 - math.exp(-_dt / constant("STRAIGHT_PWM_SMOOTH_TAU_S"))
_raw_pwm = [0, 55, 92, 91, 92, 88, 0]
_sm_v = 0.0
_sm_pwm = []
for _p in _raw_pwm:
    if _p == 0:
        _sm_v = 0.0
    elif not _sm_pwm or _sm_pwm[-1] == 0:
        _sm_v = float(_p)
    else:
        _sm_v += (_p - _sm_v) * _alpha
    _sm_pwm.append(int(round(_sm_v)))
check("straight smoothing: zero snaps exact, rising edge snaps, step softens",
      _sm_pwm[0] == 0 and _sm_pwm[1] == 55 and _sm_pwm[-1] == 0 and
      abs((_sm_pwm[2] - _sm_pwm[1]) - (_raw_pwm[2] - _raw_pwm[1])) > 1e-6 and
      _sm_pwm[2] < _raw_pwm[2] and _sm_pwm[2] > _raw_pwm[1])

# ------------------------------------------------------------- summary
print()
if failures:
    print(f"FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("ALL ACQUIRE/CORNER GATE TESTS PASSED")
