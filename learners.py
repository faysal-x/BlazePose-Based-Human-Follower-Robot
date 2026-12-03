# learners.py
"""
Online learners for the MediaPipe human tracker.
Adds: per-environment profiles, motor response model,
person appearance memory, learned search policy.
"""

import json
import os
import time
from collections import defaultdict, deque

import cv2
import numpy as np


# ============================================================
# PROFILE MANAGER
# ============================================================

class ProfileManager:
    """
    Keeps one parameter profile per environment.
    Signature = (brightness, motion, clutter), each in [0, 1].
    On startup, picks the closest existing profile or creates one.
    """

    SIG_DIMS = 3
    MATCH_THRESHOLD = 0.30

    def __init__(self, base_dir, prefix="learned_parameters"):
        self.base_dir = base_dir
        self.prefix = prefix
        self.profiles = {}
        self.active_id = None
        self.sample_buffer = deque(maxlen=200)
        self._load_index()

    def _index_path(self):
        return os.path.join(self.base_dir, f"{self.prefix}_profiles.json")

    def _profile_path(self, pid):
        return os.path.join(self.base_dir, f"{self.prefix}_{pid}.json")

    def _load_index(self):
        try:
            with open(self._index_path(), "r", encoding="utf-8") as f:
                data = json.load(f)
            for pid, sig in data.get("profiles", {}).items():
                self.profiles[pid] = np.asarray(sig, dtype=np.float64)
            self.active_id = data.get("active")
        except (OSError, json.JSONDecodeError):
            pass

    def _save_index(self):
        try:
            with open(self._index_path(), "w", encoding="utf-8") as f:
                json.dump({
                    "profiles": {k: v.tolist()
                                 for k, v in self.profiles.items()},
                    "active": self.active_id,
                }, f, indent=2)
        except OSError as err:
            print(f"[PROFILE] save failed: {err}")

    @staticmethod
    def compute_signature(brightness, motion, clutter):
        return np.array([
            float(brightness) / 255.0,
            float(np.clip(motion, 0.0, 1.0)),
            float(np.clip(clutter, 0.0, 1.0)),
        ], dtype=np.float64)

    def observe_frame(self, brightness, motion, clutter):
        self.sample_buffer.append(
            self.compute_signature(brightness, motion, clutter))

    def is_ready(self, min_samples=60):
        return len(self.sample_buffer) >= min_samples

    def _signature_from_buffer(self):
        if not self.sample_buffer:
            return np.zeros(self.SIG_DIMS)
        arr = np.asarray(self.sample_buffer)
        return np.median(arr, axis=0)

    def resolve_active_profile(self):
        sig = self._signature_from_buffer()
        best_id = None
        best_dist = 1e9
        for pid, existing in self.profiles.items():
            d = float(np.linalg.norm(sig - existing))
            if d < best_dist:
                best_dist = d
                best_id = pid

        if best_id is not None and best_dist < self.MATCH_THRESHOLD:
            self.active_id = best_id
            alpha = 0.15
            self.profiles[best_id] = (
                (1 - alpha) * self.profiles[best_id] + alpha * sig)
            print(f"[PROFILE] Matched '{best_id}' (dist {best_dist:.3f})")
        else:
            new_id = f"env{len(self.profiles) + 1:02d}"
            self.profiles[new_id] = sig
            self.active_id = new_id
            print(f"[PROFILE] Created new profile '{new_id}'")

        self._save_index()
        return self.active_id

    def profile_parameter_path(self):
        if self.active_id is None:
            return os.path.join(self.base_dir, f"{self.prefix}.json")
        return self._profile_path(self.active_id)


# ============================================================
# MOTOR RESPONSE MODEL
# ============================================================

class MotorResponseModel:
    """
    Discrete grid: (pwm_bin, turn_bin, vw_bin) -> expected dvw/dt.
    Learns how the chassis actually responds to commands.
    """

    def __init__(self, pwm_bins=8, turn_bins=4, vw_bins=4,
                 pwm_max=200.0, turn_max=200.0, vw_max=300.0,
                 alpha=0.15):
        self.pwm_bins = pwm_bins
        self.turn_bins = turn_bins
        self.vw_bins = vw_bins
        self.pwm_max = pwm_max
        self.turn_max = turn_max
        self.vw_max = vw_max
        self.alpha = alpha
        shape = (pwm_bins, turn_bins, vw_bins)
        self.mean = np.zeros(shape, dtype=np.float64)
        self.count = np.zeros(shape, dtype=np.int32)

    def _bin(self, value, max_val, n_bins):
        v = max(0.0, min(abs(value), max_val))
        idx = int(v / max_val * n_bins)
        return min(idx, n_bins - 1)

    def _cell(self, pwm, turn, vw):
        return (self._bin(pwm, self.pwm_max, self.pwm_bins),
                self._bin(turn, self.turn_max, self.turn_bins),
                self._bin(vw, self.vw_max, self.vw_bins))

    def observe(self, pwm, turn, vw_before, vw_after, dt):
        if dt <= 0:
            return
        dv = (vw_after - vw_before) / dt
        cell = self._cell(pwm, turn, vw_before)
        c = self.count[cell]
        if c == 0:
            self.mean[cell] = dv
        else:
            self.mean[cell] = (1 - self.alpha) * self.mean[cell] + \
                              self.alpha * dv
        self.count[cell] = min(c + 1, 10000)

    def predict(self, pwm, turn, vw):
        cell = self._cell(pwm, turn, vw)
        if self.count[cell] < 3:
            return None, 0
        return float(self.mean[cell]), int(self.count[cell])

    def anomaly(self, pwm, turn, vw_before, vw_after, dt):
        pred, _ = self.predict(pwm, turn, vw_before)
        if pred is None or dt <= 0:
            return 0.0
        actual = (vw_after - vw_before) / dt
        denom = max(abs(pred), 20.0)
        return float(min(1.0, abs(actual - pred) / denom))

    def save(self, path):
        try:
            np.savez_compressed(path, mean=self.mean, count=self.count)
        except OSError as err:
            print(f"[MOTOR] save failed: {err}")

    def load(self, path):
        if not os.path.exists(path):
            return
        try:
            data = np.load(path)
            self.mean = data["mean"]
            self.count = data["count"]
            print(f"[MOTOR] Loaded response model "
                  f"({int(self.count.sum())} samples)")
        except Exception as err:
            print(f"[MOTOR] load failed: {err}")


# ============================================================
# PERSON APPEARANCE MEMORY
# ============================================================

class PersonMemory:
    """
    Compact HSV histogram descriptor of the locked person's torso.
    Rejects reacquisitions whose descriptor is too different.
    """

    def __init__(self, descriptor_size=48, similarity_threshold=0.72):
        self.descriptor_size = descriptor_size
        self.similarity_threshold = similarity_threshold
        self.locked_descriptor = None
        self.recent_failures = 0

    def extract(self, frame, cx, cy, box_w, box_h):
        if box_w < 10 or box_h < 10:
            return None
        x1 = max(0, int(cx - box_w * 0.5))
        x2 = min(frame.shape[1], int(cx + box_w * 0.5))
        y1 = max(0, int(cy - box_h * 0.5))
        y2 = min(frame.shape[0], int(cy + box_h * 0.1))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None,
            [8, 4, 4],
            [0, 180, 0, 256, 0, 256])
        hist = hist.flatten()
        s = hist.sum()
        if s > 0:
            hist = hist / s

        if hist.size < self.descriptor_size:
            hist = np.pad(hist, (0, self.descriptor_size - hist.size))
        else:
            hist = hist[:self.descriptor_size]

        return hist.astype(np.float32)

    def lock(self, frame, cx, cy, box_w, box_h):
        d = self.extract(frame, cx, cy, box_w, box_h)
        if d is not None:
            self.locked_descriptor = d
            self.recent_failures = 0

    def update(self, frame, cx, cy, box_w, box_h, alpha=0.10):
        if self.locked_descriptor is None:
            self.lock(frame, cx, cy, box_w, box_h)
            return
        d = self.extract(frame, cx, cy, box_w, box_h)
        if d is not None:
            self.locked_descriptor = (
                (1 - alpha) * self.locked_descriptor + alpha * d)

    def matches(self, frame, cx, cy, box_w, box_h):
        if self.locked_descriptor is None:
            return True
        d = self.extract(frame, cx, cy, box_w, box_h)
        if d is None:
            return True
        sim = float(np.dot(self.locked_descriptor, d))
        if sim >= self.similarity_threshold:
            self.recent_failures = 0
            return True
        self.recent_failures += 1
        return False

    def reset(self):
        self.locked_descriptor = None
        self.recent_failures = 0


# ============================================================
# SEARCH POLICY
# ============================================================

class SearchPolicy:
    """
    Table: (offset_bucket, vx_bucket) -> preferred sweep direction.
    Learned from where the person was actually found after each loss.
    """

    def __init__(self, min_observations=3):
        self.table = defaultdict(lambda: {"left": 0, "right": 0})
        self.last_context = None
        self.min_observations = min_observations

    @staticmethod
    def _ctx(offset, vx):
        if offset < -60:
            ob = "L"
        elif offset < -20:
            ob = "l"
        elif offset <= 20:
            ob = "c"
        elif offset <= 60:
            ob = "r"
        else:
            ob = "R"

        if vx < -30:
            vb = "L"
        elif vx < -5:
            vb = "l"
        elif vx <= 5:
            vb = "c"
        elif vx <= 30:
            vb = "r"
        else:
            vb = "R"
        return (ob, vb)

    def observe_loss(self, last_offset, last_vx):
        self.last_context = self._ctx(last_offset, last_vx)

    def observe_reacquired(self, found_offset):
        if self.last_context is None:
            return
        entry = self.table[self.last_context]
        if found_offset < 0:
            entry["left"] += 1
        else:
            entry["right"] += 1
        self.last_context = None

    def suggest_direction(self, last_offset, last_vx):
        ctx = self._ctx(last_offset, last_vx)
        entry = self.table.get(ctx)
        if entry is None:
            return None
        total = entry["left"] + entry["right"]
        if total < self.min_observations:
            return None
        if entry["left"] > entry["right"]:
            return -1
        if entry["right"] > entry["left"]:
            return 1
        return None

    def save(self, path):
        try:
            with open(path, "w", encoding="utf-8") as f:
                serial = {f"{k[0]}|{k[1]}": v for k, v in self.table.items()}
                json.dump(serial, f, indent=2)
        except OSError as err:
            print(f"[SEARCH] save failed: {err}")

    def load(self, path):
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                ob, vb = k.split("|")
                self.table[(ob, vb)] = {"left": v["left"], "right": v["right"]}
            print(f"[SEARCH] Loaded {len(self.table)} contexts")
        except (OSError, json.JSONDecodeError) as err:
            print(f"[SEARCH] load failed: {err}")


# ============================================================
# ENVIRONMENT PROBES (helpers for ProfileManager signature)
# ============================================================

def probe_brightness(frame):
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))


def probe_motion(frame, prev_frame):
    if prev_frame is None:
        return 0.5
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    small_prev = cv2.resize(prev_frame, (80, 60), interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(small, small_prev)
    return float(np.mean(diff)) / 255.0


def probe_clutter(frame):
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    return float(np.count_nonzero(edges)) / float(edges.size)
