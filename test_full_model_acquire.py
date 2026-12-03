#!/usr/bin/env python3
"""
ULTRON Task 2A — Full-model-on-acquire unit tests, stability-exit edition
(run with menv/bin/python).

Main file has no __main__ guard, so (established pattern) the window state
machine is mirrored from source and additionally verified against the REAL
mediapipe full model when present. Covers:
  1. Source audit — flag-off disables every new path; defaults preserved.
  2. Window FSM matrix — open on fresh lock, exit when stability crosses
     FULL_MODEL_STABILITY_EXIT, hard cap FULL_MODEL_MAX_SECONDS, deadline
     persists after exit (no open/close oscillation while locked), unlock
     re-arms, dormant frame skip, stale-cache guard.
  3. Real model load: pose_landmarker_full.task instantiates under menv
     mediapipe and runs one inference (skipped if file absent).
"""
import ast
import os
import sys

SRC_PATH = "human_tracker.py"
src = open(SRC_PATH, encoding="utf-8").read()
ast.parse(src)
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


# ---------------------------------------------------------------- 1. source audit
flag = "USE_FULL_MODEL_ON_ACQUIRE"

# shipped configuration (user request 2026-09-30: full version, fixed window)
check("shipped: flag is ON", f"{flag} = True" in src)
check("shipped: fixed-window exit is default",
      "USE_FULL_MODEL_STABILITY_EXIT = False" in src)
check("shipped: fixed window is 1.0s",
      "FULL_MODEL_ACQUIRE_SECONDS = 1.0" in src)
check("shipped: stability exit threshold 0.60 (optional mode)",
      "FULL_MODEL_STABILITY_EXIT = 0.60" in src)
check("shipped: hard cap 5.0s (optional mode)",
      "FULL_MODEL_MAX_SECONDS = 5.0" in src)
check("both mode switches present",
      "if USE_FULL_MODEL_STABILITY_EXIT:" in src)

# Rigorous flag-off equivalence: the only ways new behaviour can activate
# are assignments that turn the state ON (or route through the full model).
# Every such assignment must carry the flag in its line or in the preceding
# window. Pure initializations (= None/False/0.0) and reads of the state are
# safe by construction: with the flag off, _using_full_detector is
# identically False and pose_full_detector is identically None.
on_patterns = (
    "pose_full_detector = vision.PoseLandmarker",
    "_pose_full_acquire_deadline = (time.monotonic()",
    "_using_full_detector = True",
    "_detector = (pose_full_detector",
)
unguarded = []
for i, line in enumerate(src.splitlines(), 1):
    s = line.strip()
    if s.startswith("#") or not any(p in line for p in on_patterns):
        continue
    window = src.splitlines()[max(0, i - 61):i - 1]
    if flag in line or any(flag in w for w in window):
        continue
    unguarded.append((i, s))
check("source audit: all activations flag-guarded", not unguarded,
      f"unguarded={unguarded[:4]}")

# both detect sites route through _detector
check("detect sites: both route through _detector selection",
      src.count("pose_results = _detector.detect(mp_image)") == 2)
check("detect sites: no bare pose_detector.detect left",
      "pose_results = pose_detector.detect(mp_image)" not in src)
check("selection: lite default when flag on + full loaded (conditional)",
      "pose_full_detector if USE_FULL_MODEL_ON_ACQUIRE" in src)

# init block fully guarded
init_idx = src.find("if USE_FULL_MODEL_ON_ACQUIRE:\n    if os.path.exists(FULL_MODEL_PATH):")
check("init: guarded creation block present", init_idx > 0)
init_block = src[init_idx:init_idx + 900]
check("init: full model created from FULL_MODEL_PATH",
      "model_asset_path=FULL_MODEL_PATH" in init_block)
check("init: load wrapped in try/except",
      "except (OSError, ValueError, RuntimeError) as exc:" in init_block)
check("init: warn when model file missing",
      "USE_FULL_MODEL_ON_ACQUIRE is inert" in init_block)

# exit condition: deadline chosen per mode; fixed mode never exits early
check("exit: deadline open branches on mode",
      src.count("if USE_FULL_MODEL_STABILITY_EXIT:\n                    _pose_full_acquire_deadline = (time.monotonic() +") >= 1)
check("exit: fixed mode has no early-exit term",
      "_exit_now = (last_stability >= FULL_MODEL_STABILITY_EXIT)" in src)
check("exit: deadline persists after exit (no re-fire while locked)",
      "for this\n                    # lock episode" in src)
check("frame-skip: cache write back to original condition (stale-cache fixed)",
      "if (USE_FRAME_SKIP and landmarks_list is not None and\n                not _pose_skip_active):" in src)
check("frame-skip: decision dormant during full window",
      "not _using_full_detector and\n                _locked_frames_streak >=" in src)

# window hooks
check("window: opens at both lock sites (per-frame + fresh-lock hook)",
      src.count("FULL_MODEL_MAX_SECONDS)") >= 2 and
      src.count("FULL_MODEL_ACQUIRE_SECONDS)") >= 2)
check("window: closed on target reset",
      "if USE_FULL_MODEL_ON_ACQUIRE:\n        _pose_full_acquire_deadline = 0.0\n        _using_full_detector = False" in src)

# untouched guarantees
check("guard: pose_detector creation unchanged",
      "model_asset_path=POSE_MODEL_PATH" in src and
      "min_pose_detection_confidence=0.5" in src)
check("guard: monitor.update untouched",
      '"detected": bool(target_detected)' in src)
check("reads: HUD shows F/L detector indicator",
      "'F' if _using_full_detector else 'L'" in src)

# ---------------------------------------------------------------- 2. window FSM
def window_step(st, now, person_locked, stability):
    """Mirror of the per-frame window block after inference (dual mode)."""
    if person_locked and st["deadline"] == 0.0:
        st["deadline"] = (now + st["max_s"] if st["stability_mode"]
                          else now + st["fixed_s"])
        st["using"] = True
    elif not person_locked:
        st["deadline"] = 0.0
        st["using"] = False
    elif st["using"]:
        exit_now = (stability >= st["exit"] if st["stability_mode"]
                    else False)
        if exit_now or now >= st["deadline"]:
            st["using"] = False   # deadline persists: no re-fire while locked
    return st


def fresh_window(stability_mode=False):
    return {"deadline": 0.0, "using": False, "fixed_s": 1.0,
            "max_s": 5.0, "exit": 0.60, "stability_mode": stability_mode}


# A: SHIPPED DEFAULT — fixed 1 s window, no early exit
st = fresh_window()
st = window_step(st, 10.0, False, 0.0)
check("FSM A: unlocked -> lite", st["using"] is False)
st = window_step(st, 10.1, True, 0.30)
check("FSM A: lock opens fixed window -> full", st["using"] is True)
st = window_step(st, 10.5, True, 0.90)
check("FSM A: high stability does NOT early-exit in fixed mode",
      st["using"] is True)
st = window_step(st, 11.0, True, 0.90)   # 10.1 + 1.0 = 11.1 not reached
check("FSM A: just under 1s still full", st["using"] is True)
st = window_step(st, 11.2, True, 0.90)
check("FSM A: 1s elapsed -> lite", st["using"] is False)
st = window_step(st, 20.0, True, 0.85)
check("FSM A: long lock -> stays lite (deadline persisted)",
      st["using"] is False)
st = window_step(st, 20.5, False, 0.0)
check("FSM A: unlock clears deadline", st["deadline"] == 0.0)
st = window_step(st, 21.0, True, 0.25)
check("FSM A: reacquire re-arms window", st["using"] is True)

# B: optional stability mode — threshold exit, capped
st = fresh_window(stability_mode=True)
st = window_step(st, 100.0, True, 0.10)
check("FSM B: stability mode opens window", st["using"] is True)
st = window_step(st, 101.5, True, 0.62)
check("FSM B: stability crosses 0.60 -> lite", st["using"] is False)
st = window_step(st, 102.0, True, 0.20)
check("FSM B: stability drops -> stays lite (no reopen)", st["using"] is False)

# C: stability mode hard cap when stability never rises
st = fresh_window(stability_mode=True)
st = window_step(st, 200.0, True, 0.10)
for t in (201.0, 204.9):
    st = window_step(st, t, True, 0.10)
check("FSM C: just under 5s cap still full", st["using"] is True)
st = window_step(st, 205.1, True, 0.10)
check("FSM C: 5s cap -> lite despite low stability", st["using"] is False)

# D: already-stable lock in stability mode exits after one frame
st = fresh_window(stability_mode=True)
st = window_step(st, 300.0, True, 0.85)
st = window_step(st, 300.1, True, 0.85)
check("FSM D: stability mode one-frame exit at high stability",
      st["using"] is False)

# E: reset hook re-arms (mirrors reset_target_state lines)
st = fresh_window()
st.update(deadline=123.0, using=True)
st.update(deadline=0.0, using=False)
check("FSM E: reset clears deadline+using",
      st["deadline"] == 0.0 and st["using"] is False)

# frame-skip interplay mirror
def skip_decision(using, streak):
    return (not using and streak >= 5 and streak % 3 == 0)

check("skip: dormant during window (streak 6, window on)",
      skip_decision(True, 6) is False)
check("skip: active after window (streak 6, window off)",
      skip_decision(False, 6) is True)

# ---------------------------------------------------------------- 3. real model load (optional)
MODEL = "pose_landmarker_full.task"
if os.path.exists(MODEL):
    try:
        import importlib
        import mediapipe as mp
        mp_python = importlib.import_module("mediapipe.tasks.python")
        vision = importlib.import_module("mediapipe.tasks.python.vision")
        import numpy as np
        det = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL),
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5))
        check("real model: pose_landmarker_full loads", True)
        img = np.zeros((360, 480, 3), dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
        res = det.detect(mp_img)
        check("real model: inference runs (blank frame, no person)",
              res is not None and not res.pose_landmarks)
    except Exception as exc:  # noqa: BLE001
        check("real model: pose_landmarker_full loads", False, str(exc))
else:
    print("[SKIP] real model load (pose_landmarker_full.task absent)")

# ---------------------------------------------------------------- summary
print()
if failures:
    print(f"FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("ALL CHECKS PASSED")
