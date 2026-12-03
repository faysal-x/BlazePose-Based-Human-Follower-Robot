# auto_tuner.py
"""
Online parameter auto-tuner for the MediaPipe human tracker.
Coordinate-descent hill climbing, persistent to disk.
"""

import json
import os
import time
from collections import deque


class ParameterStore:
    """Persistent store of learned values."""

    def __init__(self, path):
        self.path = path
        self.entries = {}
        self._load()

    def register(self, name, default, min_val, max_val, step, frozen=False):
        if name in self.entries:
            e = self.entries[name]
            e["min"] = float(min_val)
            e["max"] = float(max_val)
            if e.get("step", 0.0) <= 0.0:
                e["step"] = float(step)
            e["frozen"] = bool(frozen)
            return float(e["value"])

        self.entries[name] = {
            "value": float(default),
            "best": float(default),
            "best_score": -1e9,
            "step": float(step),
            "min": float(min_val),
            "max": float(max_val),
            "frozen": bool(frozen),
            "updates": 0,
            "reverts": 0,
        }
        return float(default)

    def get(self, name):
        return float(self.entries[name]["value"])

    def set(self, name, value):
        e = self.entries[name]
        v = max(e["min"], min(e["max"], float(value)))
        e["value"] = v
        return v

    def nudge(self, name, direction):
        e = self.entries[name]
        new_v = e["value"] + e["step"] * direction
        if new_v < e["min"] or new_v > e["max"]:
            return None
        e["value"] = new_v
        return new_v

    def record_outcome(self, name, score, reverted):
        e = self.entries[name]
        if not reverted:
            if score > e["best_score"]:
                e["best_score"] = score
                e["best"] = e["value"]
                e["updates"] += 1
        else:
            e["reverts"] += 1

    def freeze(self, name):
        self.entries[name]["frozen"] = True

    def save(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, indent=2)
            os.replace(tmp, self.path)
        except OSError as err:
            print(f"[TUNER] save failed: {err}")

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.entries = loaded
                print(f"[TUNER] Loaded {len(loaded)} learned parameters.")
        except (OSError, json.JSONDecodeError):
            pass

    def summary(self):
        rows = []
        for name, e in sorted(self.entries.items()):
            tag = "FROZEN" if e["frozen"] else "      "
            rows.append(
                f"{tag} {name:38s} "
                f"v={e['value']:8.3f} step={e['step']:6.3f} "
                f"upd={e['updates']:3d} rev={e['reverts']:3d}"
            )
        return "\n".join(rows)


class PerformanceMonitor:
    """Rolling score of tracker quality; higher = better, in [0, 1]."""

    def __init__(self, window_seconds=12.0):
        self.window = float(window_seconds)
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def update(self, m):
        now = time.monotonic()
        self.samples.append((now, m))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()

    def ready(self, min_samples=60):
        return len(self.samples) >= min_samples

    def score(self):
        if not self.samples:
            return 0.0

        total = len(self.samples)
        det = 0
        c_err = 0.0; c_n = 0
        s_err = 0.0; s_n = 0
        breaks = 0
        stalls = 0
        reacq_ms = 0.0; reacq_n = 0

        for _, m in self.samples:
            if m.get("detected"):
                det += 1
            ce = m.get("center_err")
            if ce is not None:
                c_err += abs(ce); c_n += 1
            se = m.get("stop_err")
            if se is not None:
                s_err += abs(se); s_n += 1
            if m.get("lock_broken"):
                breaks += 1
            if m.get("stalled"):
                stalls += 1
            ra = m.get("reacquired_ms")
            if ra is not None:
                reacq_ms += ra; reacq_n += 1

        det_rate = det / total
        mean_c = (c_err / c_n) if c_n else 0.0
        mean_s = (s_err / s_n) if s_n else 0.0
        mean_r = (reacq_ms / reacq_n) if reacq_n else 0.0

        s_det = det_rate
        s_center = max(0.0, 1.0 - mean_c / 120.0)
        s_stop = max(0.0, 1.0 - mean_s / 40.0)
        s_break = max(0.0, 1.0 - breaks / 3.0)
        s_stall = max(0.0, 1.0 - stalls / 10.0)
        s_reacq = max(0.0, 1.0 - mean_r / 5000.0) if reacq_n else 1.0

        return float(
            0.35 * s_det +
            0.25 * s_center +
            0.15 * s_stop +
            0.10 * s_break +
            0.08 * s_stall +
            0.07 * s_reacq
        )


class AutoTuner:
    PHASE_IDLE = "idle"
    PHASE_BASELINE = "baseline"
    PHASE_TRIAL = "trial"

    def __init__(self,
                 store,
                 monitor,
                 phase_seconds=12.0,
                 min_step_fraction=0.25,
                 improvement_epsilon=0.006,
                 start_delay_seconds=25.0):
        self.store = store
        self.monitor = monitor
        self.phase_seconds = float(phase_seconds)
        self.min_step_fraction = float(min_step_fraction)
        self.improvement_epsilon = float(improvement_epsilon)
        self.start_delay = float(start_delay_seconds)

        self.queue = []
        self.initial_step = {}
        self.index = 0
        self.direction = 1
        self.phase = self.PHASE_IDLE
        self.phase_started = 0.0
        self.baseline_value = 0.0
        self.baseline_score = 0.0
        self.trial_value = None
        self.current_name = None
        self.active = True
        self.enabled_at = time.monotonic() + self.start_delay

    def register_tunable(self, name, initial_step):
        self.queue.append(name)
        self.initial_step[name] = float(initial_step)
        if name in self.store.entries:
            self.store.entries[name]["step"] = float(initial_step)

    def status_text(self):
        if not self.active:
            return "TUNER:DONE"
        if self.current_name is None:
            remaining = max(0, self.enabled_at - time.monotonic())
            return f"TUNER:wait {remaining:.0f}s"
        tag = "base" if self.phase == self.PHASE_BASELINE else "trial"
        return f"TUNER:{self.current_name.split('.')[-1]}:{tag}"

    def update(self, now):
        if not self.active:
            return
        if now < self.enabled_at:
            return

        if self.current_name is None:
            if not self.monitor.ready(min_samples=int(self.phase_seconds * 8)):
                return
            self._start_next()
            if self.current_name is None:
                return

        elapsed = now - self.phase_started
        if elapsed < self.phase_seconds:
            return

        if self.phase == self.PHASE_BASELINE:
            self.baseline_score = self.monitor.score()
            self.monitor.reset()

            nv = self.store.nudge(self.current_name, self.direction)
            if nv is None:
                self.direction *= -1
                nv = self.store.nudge(self.current_name, self.direction)
                if nv is None:
                    self._freeze_current()
                    return
            self.trial_value = nv
            self.phase = self.PHASE_TRIAL
            self.phase_started = now
            print(f"[TUNER] {self.current_name} "
                  f"try {self.trial_value:.4f} "
                  f"(baseline {self.baseline_value:.4f})")

        else:
            trial_score = self.monitor.score()
            self.monitor.reset()
            delta = trial_score - self.baseline_score

            if delta > self.improvement_epsilon:
                self.store.record_outcome(
                    self.current_name, trial_score, reverted=False)
                self.store.save()
                e = self.store.entries[self.current_name]
                e["step"] = min(e["step"] * 1.15,
                                self.initial_step[self.current_name] * 3.0)
                print(f"[TUNER] {self.current_name} IMPROVED "
                      f"{self.baseline_score:.3f} -> {trial_score:.3f} "
                      f"value={self.trial_value:.4f}")
                self.baseline_score = trial_score
                self.baseline_value = self.store.get(self.current_name)
                nv = self.store.nudge(self.current_name, self.direction)
                if nv is None:
                    self._freeze_current()
                    return
                self.trial_value = nv
                self.phase = self.PHASE_TRIAL
                self.phase_started = now
            else:
                self.store.set(self.current_name, self.baseline_value)
                self.store.record_outcome(
                    self.current_name, self.baseline_score, reverted=True)
                e = self.store.entries[self.current_name]
                e["step"] *= 0.5

                if e["step"] < (self.initial_step[self.current_name] *
                                self.min_step_fraction):
                    self._freeze_current()
                    return

                self.direction *= -1
                nv = self.store.nudge(self.current_name, self.direction)
                if nv is None:
                    self.direction *= -1
                    nv = self.store.nudge(self.current_name, self.direction)
                    if nv is None:
                        self._freeze_current()
                        return
                self.trial_value = nv
                self.phase = self.PHASE_TRIAL
                self.phase_started = now
                print(f"[TUNER] {self.current_name} reverted, "
                      f"trying other direction (step {e['step']:.4f})")

    def _start_next(self):
        while self.index < len(self.queue):
            name = self.queue[self.index]
            if not self.store.entries[name]["frozen"]:
                self.current_name = name
                self.baseline_value = self.store.get(name)
                self.baseline_score = 0.0
                self.direction = 1
                self.phase = self.PHASE_BASELINE
                self.phase_started = time.monotonic()
                self.monitor.reset()
                print(f"[TUNER] Tuning {name} "
                      f"(start {self.baseline_value:.4f})")
                return
            self.index += 1
        self.active = False
        self.current_name = None
        print("[TUNER] All parameters converged.")
        print(self.store.summary())

    def _freeze_current(self):
        print(f"[TUNER] Frozen {self.current_name} at "
              f"{self.store.get(self.current_name):.4f}")
        self.store.freeze(self.current_name)
        self.store.save()
        self.index += 1
        self.current_name = None
        self.phase = self.PHASE_IDLE


class LightTuner:
    def __init__(self, store, window=300):
        self.store = store
        self.samples = deque(maxlen=window)
        self._last_adjust = time.monotonic()
        self._adjust_interval = 8.0

    def update(self, brightness, detected):
        self.samples.append((float(brightness), 1 if detected else 0))

    def tune(self):
        if len(self.samples) < 120:
            return
        now = time.monotonic()
        if now - self._last_adjust < self._adjust_interval:
            return
        self._last_adjust = now

        dark = [d for b, d in self.samples if b < 100]
        mid = [d for b, d in self.samples if 100 <= b <= 180]
        bright = [d for b, d in self.samples if b > 180]

        dr = sum(dark) / len(dark) if len(dark) >= 20 else None
        mr = sum(mid) / len(mid) if len(mid) >= 20 else 0.0
        br = sum(bright) / len(bright) if len(bright) >= 20 else None

        strength = self.store.get("lighting.gamma_strength")

        if dr is not None and dr < 0.4 and mr > 0.55:
            self.store.set("lighting.gamma_strength",
                           min(1.5, strength * 1.04))
            print(f"[LIGHT] boosting gamma (dark det rate {dr:.2f})")
        elif br is not None and br < 0.4 and mr > 0.55:
            self.store.set("lighting.gamma_strength",
                           max(0.5, strength * 0.96))
            print(f"[LIGHT] reducing gamma (bright det rate {br:.2f})")


class DeadbandTuner:
    def __init__(self, store, window=400):
        self.store = store
        self.samples = deque(maxlen=window)
        self._last_adjust = time.monotonic()
        self._adjust_interval = 6.0

    def update(self, commanded_pwm, moved):
        if commanded_pwm < 5:
            return
        self.samples.append((int(commanded_pwm), 1 if moved else 0))

    def tune(self):
        if len(self.samples) < 80:
            return
        now = time.monotonic()
        if now - self._last_adjust < self._adjust_interval:
            return
        self._last_adjust = now

        by_pwm = {}
        for pwm, moved in self.samples:
            by_pwm.setdefault(pwm, []).append(moved)

        estimate = None
        for pwm in sorted(by_pwm.keys()):
            bucket = by_pwm[pwm]
            if len(bucket) >= 4 and sum(bucket) / len(bucket) >= 0.5:
                estimate = pwm
                break

        if estimate is None:
            return

        current = self.store.get("motor.deadband_pwm")
        new_val = 0.85 * current + 0.15 * estimate
        self.store.set("motor.deadband_pwm", new_val)
        print(f"[MOTOR] deadband estimate -> {new_val:.1f} "
              f"(raw {estimate}, was {current:.1f})")