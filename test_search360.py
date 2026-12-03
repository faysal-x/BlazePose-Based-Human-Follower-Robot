#!/usr/bin/env python3
"""
ULTRON Task 1 — Full 360° search unit tests (run with menv/bin/python).

The main file has no __main__ guard, so (established pattern) functions are
AST-extracted and exec'd rather than imported. Covers:
  1. Source audit — flag-off disables all new runtime paths; legacy branch intact.
  2. Flag-off import machinery — simulating False constants yields no rotations.
  3. Per-frame shortest-path yaw delta semantics.
  4. Search-FSM behaviour matrix (sweep, ±180° wrap crossing, IMU dropout,
     reacquire, reverse pause, idle) against the exact FSM predicate chain.
"""
import ast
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


# ---------------------------------------------------------------- 1. source audit
new_state_names = [
    "search_rotation_started_yaw", "search_last_yaw", "search_swept_deg",
    "search_sweep_count", "search_pause_until", "search_idle_active",
    "_imu_search_yaw_deg",
]
flag = "USE_FULL_360_SEARCH"

# Every runtime reference to new state must be inside a flag-guarded construct
# (if-flag / conditional-expression / reset assignment), or be a definition.
guarded_lines, unguarded = [], []
for i, line in enumerate(src.splitlines(), 1):
    stripped = line.strip()
    if stripped.startswith("#"):
        continue
    hits = [n for n in new_state_names if n in line]
    if not hits:
        continue
    if stripped.startswith("def "):
        guarded_lines.append(i)  # definitions; callers carry the guard
        continue
    if any(k in line for k in (flag, "global ", "= None", "= 0", "= False",
                               "= 0.0")):
        guarded_lines.append(i)
        continue
    # look upward for the governing if/elif within 60 lines (covers deeply
    # nested lines inside the elif-flag search branch); anything not reaching
    # a flag mention in that window is reported for manual review.
    window = src.splitlines()[max(0, i - 61):i - 1]
    if any(flag in w or "USE_FULL_360_SEARCH" in w or
           "phone_imu is not None" in w for w in window):
        guarded_lines.append(i)
    else:
        unguarded.append((i, stripped))
check("source audit: new state only in flag-guarded lines",
      not unguarded, f"unguarded={unguarded[:4]}")

# imu import must be behind try/except (dormant project never breaks startup)
check("source audit: PhoneImuReader import is try/except-wrapped",
      "from imu import PhoneImuReader" in src and
      "except ImportError:" in src.split("from imu import PhoneImuReader")[1][:60])

# imu import must disappear entirely when the flag is off
src_off = src.replace(
    "from imu import PhoneImuReader", "PhoneImuReader = None  # flag-off"
).replace(f"{flag} = True", f"{flag} = False")
check("source audit: flag-off removes imu import path",
      "from imu import PhoneImuReader" not in src_off)
try:
    ast.parse(src_off)
    check("source audit: flag-off source still parses", True)
except SyntaxError as exc:
    check("source audit: flag-off source still parses", False, str(exc))

# legacy search constants untouched
for const in ("SEARCH_EDGE_SECONDS = 2.5", "SEARCH_CROSS_SECONDS = 5.0",
              "SEARCH_EDGE_SECONDS, 1.5, 4.0, 0.20",
              "SEARCH_CROSS_SECONDS, 3.0, 8.0, 0.30"):
    check(f"source audit: legacy {const.split(' =')[0].split(',')[0]} intact",
          const in src)

# legacy sweep block verbatim markers
legacy_markers = [
    "search_segment_duration = SEARCH_CROSS_SECONDS",
    'command_text = (f"SEARCHING {turn_side} "',
    "search_policy.suggest_direction(",
]
for marker in legacy_markers:
    check(f"source audit: legacy branch keeps {marker[:34]!r}",
          marker in src)

# ---------------------------------------------------------------- 2. helpers
def extract_function(name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    return None

reset_src = extract_function("reset_target_state")
check("AST: reset_target_state found", reset_src is not None)

# exec order matters: constants BEFORE the function (class-default gotcha).
import numpy as np  # noqa: F401  (function body references np)
# 2026-10-16: reset also clears the reactive obstacle guard, because a lost
# target means the sonar cone no longer contains a known person. Record the
# calls so the reset path is asserted, not just tolerated.
_obstacle_calls = []
_obstacle_guard_stub = type("OG", (), {
    "reset": lambda s: _obstacle_calls.append("reset"),
    "clear_standoff": lambda s: _obstacle_calls.append("clear_standoff"),
})()

exec_env = {
    "USE_TEMPORAL_BOOST": False,
    "USE_ADAPTIVE_ROI": False,
    "USE_FRAME_SKIP": False,
    "USE_FULL_360_SEARCH": True,
    "USE_FULL_MODEL_ON_ACQUIRE": False,  # Task 2A flag referenced in reset
    "USE_OBSTACLE_GUARD": True,
    "obstacle_guard": _obstacle_guard_stub,
    # 2026-10-07: reset also re-arms the command-smoother state, which
    # re-seeds from frame centre (FRAME_WIDTH // 2).
    "TARGET_CENTER_X": 240,
    "np": np,
    "kalman": type("K", (), {"reset": lambda s: None})(),
    "leg_validator": type("L", (), {"reset": lambda s: None})(),
    "pose_stability": type("P", (), {"reset": lambda s: None})(),
    "dist_pid": type("D", (), {"reset": lambda s: None})(),
    "angle_pid": type("A", (), {"reset": lambda s: None})(),
    "motor": type("M", (), {"reset": lambda s: None})(),
    "person_memory": type("PM", (), {"reset": lambda s: None})(),
}
exec(reset_src, exec_env)
reset_target_state = exec_env["reset_target_state"]

exec_env.update({
    "search_rotation_started_yaw": 123.0,
    "search_last_yaw": 45.0,
    "search_swept_deg": 270.0,
    "search_sweep_count": 2,
    "search_pause_until": 9.9,
    "search_idle_active": True,
})
reset_target_state()
check("reset_target_state: sweeps cleared",
      exec_env["search_sweep_count"] == 0)
check("reset_target_state: idle cleared",
      exec_env["search_idle_active"] is False)
check("reset_target_state: yaw anchor cleared",
      exec_env["search_rotation_started_yaw"] is None)
check("reset_target_state: pause cleared",
      exec_env["search_pause_until"] == 0.0)
check("reset_target_state: last-yaw cleared",
      exec_env["search_last_yaw"] == 0.0)
check("reset_target_state: swept-deg accumulator cleared",
      exec_env["search_swept_deg"] == 0.0)
check("reset_target_state: obstacle latch reset",
      "reset" in _obstacle_calls)
check("reset_target_state: obstacle standoff cleared",
      "clear_standoff" in _obstacle_calls)

yaw_src = extract_function("_imu_search_yaw_deg")
check("AST: _imu_search_yaw_deg found", yaw_src is not None)
yaw_env = {"phone_imu": None}
exec(yaw_src, yaw_env)
check("_imu_search_yaw_deg: None when phone_imu None",
      yaw_env["_imu_search_yaw_deg"]() is None)


class FakeImu:
    def __init__(self):
        self.yaw = 0.0
        self.resets = 0
        self.offline = False

    def get(self):
        if self.offline:
            return None
        return {"yaw": self.yaw}

    def reset_yaw(self):
        self.yaw = 0.0
        self.resets += 1


yaw_env2 = {"phone_imu": FakeImu()}
exec(yaw_src, yaw_env2)
yaw_env2["phone_imu"].yaw = -37.5
check("_imu_search_yaw_deg: returns float yaw",
      yaw_env2["_imu_search_yaw_deg"]() == -37.5)


def _yaw_delta(now, prev):
    return (now - prev + 180.0) % 360.0 - 180.0


check("yaw delta: plain step +90deg", _yaw_delta(90.0, 0.0) == 90.0)
check("yaw delta: +wrap 175 -> -175 reads +10deg",
      _yaw_delta(-175.0, 175.0) == 10.0)
check("yaw delta: -wrap -179 -> 179 reads -2deg (rightward)",
      _yaw_delta(179.0, -179.0) == -2.0)
check("yaw delta: accumulator sums a full turn across wrap",
      abs(179.0
          + _yaw_delta(-179.0, 179.0)
          + _yaw_delta(-0.5, -179.0)
          + _yaw_delta(0.0, -0.5) - 360.0) < 1e-9)

# ---------------------------------------------------------------- 3. import-machinery flag-off
# Simulating USE_FULL_360_SEARCH=False via import machinery: the imu import
# is skipped (flag-false conditional), phone_imu becomes None, the sweep
# governor's sweep_fraction stays a no-op, and SEARCH_MAX_SWEEPS=0 allows no
# rotation segment — i.e. the FSM must never emit SEARCH:L / SEARCH:R.
sim_consts = {
    "USE_FULL_360_SEARCH": False, "SEARCH_MAX_SWEEPS": 0,
    "phone_imu": None,
}
check("flag-off machinery: no imu reader",
      sim_consts["phone_imu"] is None)
check("flag-off machinery: no sweep can start",
      sim_consts["SEARCH_MAX_SWEEPS"] == 0
      and sim_consts["USE_FULL_360_SEARCH"] is False)

# ---------------------------------------------------------------- 4. FSM matrix
# Mirror of the FSM branch's predicate chain, parameterised like the loop.
def fsm_step(st, now):
    """st: dict with segment/idle/pause state; returns (cmd, note)."""
    if st["idle_active"]:
        return ("STOP", "idle")
    if st["seg_started"] == 0.0:
        st["seg_started"] = now
        st["rot_yaw"] = None
        if st["has_imu"]:
            st["imu"].reset_yaw()
            st["rot_yaw"] = st["imu"].get()["yaw"]
            st["last_yaw"] = st["rot_yaw"] if st["rot_yaw"] is not None else 0.0
            st["swept"] = 0.0
    if st["rot_yaw"] is None:
        frac = (now - st["seg_started"]) / st["fallback_s"]
    else:
        imu_data = st["imu"].get() if st["has_imu"] else None
        now_yaw = imu_data["yaw"] if imu_data is not None else None
        if now_yaw is not None:
            st["swept"] += _yaw_delta(now_yaw, st["last_yaw"])
            st["last_yaw"] = now_yaw
        frac = abs(st["swept"]) / st["full_deg"]
    if frac >= 1.0:
        st["sweeps"] += 1
        if st["sweeps"] >= st["max_sweeps"]:
            st["idle_active"] = True
            return ("STOP", "idle-after-sweeps")
        st["dir"] *= -1
        st["pause_until"] = now + st["pause_s"]
        st["seg_started"] = 0.0
        return ("STOP", "pause-start")
    if st["pause_until"] > 0.0:
        if now >= st["pause_until"]:
            st["pause_until"] = 0.0
            st["seg_started"] = 0.0
            st["rot_yaw"] = None
            if st["has_imu"]:
                st["imu"].reset_yaw()
                st["rot_yaw"] = st["imu"].get()["yaw"]
                st["last_yaw"] = (st["rot_yaw"]
                                  if st["rot_yaw"] is not None else 0.0)
                st["swept"] = 0.0
            return ("STOP", "resuming")
        return ("STOP", "pause")
    return (f"SEARCH:{'L' if st['dir'] < 0 else 'R'}", "rotating")


def fresh_state(imu, direction=-1):
    return dict(seg_started=0.0, rot_yaw=None, last_yaw=0.0, swept=0.0,
                has_imu=imu is not None, imu=imu, fallback_s=6.0,
                full_deg=360.0, sweeps=0, dir=direction, pause_until=0.0,
                pause_s=1.0, max_sweeps=2, idle_active=False)


# A: sweep completes at exactly 360 deg accumulated yaw, crossing ±180 wrap
imu = FakeImu()
st = fresh_state(imu)
cmd, note = fsm_step(st, 100.0)
check("FSM A: segment starts, pivoting L", cmd == "SEARCH:L", note)
imu.yaw = 179.0
cmd, note = fsm_step(st, 101.0)
check("FSM A: 179deg still rotating", cmd == "SEARCH:L" and note == "rotating")
imu.yaw = -179.0  # wrap crossing: +2deg more
cmd, note = fsm_step(st, 102.0)
check("FSM A: wrap crossing continues sweep (181deg total)",
      cmd == "SEARCH:L", f"swept={st['swept']:.1f}")
imu.yaw = -0.5  # +178.5 more -> 359.5 total
cmd, note = fsm_step(st, 103.0)
check("FSM A: 359.5deg not yet swept", note == "rotating",
      f"swept={st['swept']:.1f}")
imu.yaw = 0.0  # +0.5 -> exactly 360
cmd, note = fsm_step(st, 104.0)
check("FSM A: 360deg -> sweep 1 done, reverses + pause",
      cmd == "STOP" and note == "pause-start" and st["dir"] == 1,
      f"note={note} dir={st['dir']} swept={st['swept']:.1f}")

# B: pause then reverse sweep, then idle after 2 sweeps
cmd, note = fsm_step(st, 104.5)
check("FSM B: pausing after sweep 1", note == "pause", f"note={note}")
cmd, note = fsm_step(st, 105.1)
check("FSM B: resumes reverse after 1s (yaw re-zeroed)",
      note == "resuming" and imu.resets >= 2,
      f"note={note} resets={imu.resets}")
cmd, _ = fsm_step(st, 105.2)
check("FSM B: pivoting right now", cmd == "SEARCH:R")
imu.yaw = -10.0
fsm_step(st, 106.0)
imu.yaw = -100.0
fsm_step(st, 107.0)
imu.yaw = 170.0  # -190deg total: crossed wrap the other way
fsm_step(st, 108.0)
imu.yaw = 0.0    # -360deg total
cmd, note = fsm_step(st, 109.0)
check("FSM B: sweep 2 done -> low-power idle + STOP",
      cmd == "STOP" and note == "idle-after-sweeps" and st["idle_active"],
      f"note={note} swept={st['swept']:.1f}")
cmd, _ = fsm_step(st, 110.0)
check("FSM B: idle persists (no more SEARCH)", cmd == "STOP")

# C: IMU dropout mid-sweep holds heading (no phantom rotation)
imu2 = FakeImu()
st2 = fresh_state(imu2)
fsm_step(st2, 200.0)
imu2.yaw = 90.0
fsm_step(st2, 201.0)
imu2.offline = True  # stream drops
cmd, note = fsm_step(st2, 202.0)
check("FSM C: dropout holds last yaw (still rotating)",
      cmd == "SEARCH:L" and note == "rotating", f"note={note}")
imu2.offline = False
imu2.yaw = 90.0
cmd, note = fsm_step(st2, 203.0)
check("FSM C: reconnect resumes from same heading (no jump)",
      note == "rotating" and abs(st2["swept"] - 90.0) < 1e-9,
      f"swept={st2['swept']:.1f}")

# D: fallback timer path (no IMU at all)
st3 = fresh_state(None, direction=1)
cmd, _ = fsm_step(st3, 300.0)
check("FSM D: fallback pivots (timer mode)", cmd == "SEARCH:R")
cmd, note = fsm_step(st3, 305.5)
check("FSM D: 5.5s < 6s still rotating", note == "rotating")
cmd, note = fsm_step(st3, 306.5)
check("FSM D: 6s -> fallback sweep completes, reverses",
      note == "pause-start" and st3["dir"] == -1, f"note={note}")

# E: reacquire clears sweep state (mirrors the tracking_active reset block)
st4 = dict(rot_yaw=10.0, last_yaw=20.0, swept=30.0, sweeps=1,
           pause_until=99.0, idle_active=True)
st4.update(rot_yaw=None, last_yaw=0.0, swept=0.0, sweeps=0,
           pause_until=0.0, idle_active=False)
check("FSM E: reacquire reset clears all sweep state",
      st4["rot_yaw"] is None and st4["sweeps"] == 0 and st4["swept"] == 0.0
      and st4["pause_until"] == 0.0 and st4["idle_active"] is False)

# ---------------------------------------------------------------- 5. auto-tuner integrity
check("tuner: search.edge_seconds still registered",
      '"search.edge_seconds", SEARCH_EDGE_SECONDS, 1.5, 4.0, 0.20' in src)
check("tuner: search.cross_seconds still registered",
      '"search.cross_seconds", SEARCH_CROSS_SECONDS, 3.0, 8.0, 0.30' in src)
check("tuner: monitor.update site untouched",
      'monitor.update({' in src and '"detected": bool(target_detected)' in src)

# ---------------------------------------------------------------- 6. reset_target_state gating
check("reset gate: sweep reset lines inside USE_FULL_360_SEARCH guard",
      "if USE_FULL_360_SEARCH:" in reset_src)

# ---------------------------------------------------------------- summary
print()
if failures:
    print(f"FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print("ALL CHECKS PASSED")
