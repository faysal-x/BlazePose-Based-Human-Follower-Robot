import os
import time
import math
import json
import socket
import threading
import collections
import urllib.request
import importlib


import multiprocessing as _multiprocessing
try:
    _multiprocessing.set_start_method("fork", force=True)
except (RuntimeError, ValueError, AttributeError):
    pass

import cv2

# 2026-09-29 (ULTRON): IMU reader for 360° search yaw measurement.
# Wrapped so a missing imu.py file can never break startup.
try:
    from imu import PhoneImuReader
except ImportError:
    PhoneImuReader = None

# 2026-09-29 (ULTRON Task 0): project identity for window/HUD/banner.
ULTRON_TITLE = "ULTRON"
ULTRON_VERSION = "ULTRON v1.0"
import numpy as np
import mediapipe as mp

mp_python = importlib.import_module("mediapipe.tasks.python")
vision = importlib.import_module("mediapipe.tasks.python.vision")

from auto_tuner import (
    ParameterStore, PerformanceMonitor, AutoTuner,
    LightTuner, DeadbandTuner,
)
from learners import (
    ProfileManager, MotorResponseModel, PersonMemory, SearchPolicy,
    probe_brightness, probe_motion, probe_clutter,
)

# 2026-10-16: reactive obstacle ranging + forward-motion guard.
# Wrapped like imu.py so a missing module can never break startup.
try:
    from obstacle_guard import (
        ObstacleGuard, UltrasonicRangeSource, VisionProximitySource,
        scale_forward_pwm,
    )
except ImportError:                                   # pragma: no cover
    ObstacleGuard = UltrasonicRangeSource = VisionProximitySource = None
    scale_forward_pwm = None


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CAMERA_URL = "http://10.108.118.113:8080/video"
ESP32_IP = "10.108.118.23"
ESP32_PORT = 4210

HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker.task")

FRAME_WIDTH = 480
FRAME_HEIGHT = 360

USE_ADAPTIVE_CLAHE = True
SHOW_WINDOW = True
HAND_DETECTION_INTERVAL = 3
COMMAND_KEEPALIVE_SECONDS = 0.05

LIGHTING_REFRESH_INTERVAL = 4

ROI_ENABLE = True
ROI_MARGIN = 0.35
ROI_MIN_SIDE = 160
ROI_MAX_SIDE = 480

LEG_VALIDATE_INTERVAL = 3
LEG_VALIDATE_DECAY = 0.985

TARGET_CENTER_X = FRAME_WIDTH // 2
CENTER_OFFSET_X = 0
CENTER_DEADBAND = 22
PIVOT_ERROR_PIXELS = 70
TURN_LOOKAHEAD_SECONDS = 0.22

STOP_DISTANCE_METERS = 1.0
DEFAULT_STOP_BOX_WIDTH = 90
STOP_BOX_WIDTH = DEFAULT_STOP_BOX_WIDTH
SLOW_BOX_WIDTH = 65
FAR_BOX_WIDTH = 30
MIN_STOP_BOX_WIDTH = FAR_BOX_WIDTH + 10

MAX_FORWARD_SPEED = 170
SLOW_FORWARD_SPEED = 135
MIN_FORWARD_SPEED = 135
MIN_CREEP_SPEED = 82

MAX_FORWARD_TURN_LIMIT = 95
PIVOT_TURN_SPEED = 185

DIST_KP = 2.6
DIST_KI = 0.35
DIST_KD = 0.55
ANGLE_KP = 1.70
ANGLE_KI = 0.08
ANGLE_KD = 0.35

MOTOR_MAX_PWM_ACCEL_PER_S = 1400.0
MOTOR_DEADBAND_PWM = 52.0
TORQUE_BOOST_MAX = 1.42
START_KICK_PWM = 70.0

KALMAN_PROCESS_NOISE = 0.08
KALMAN_MEASUREMENT_NOISE = 18.0
KALMAN_INITIAL_VARIANCE = 500.0

SEARCH_START_AFTER_FRAMES = 3
SEARCH_HOLD_SECONDS = 2.0
SEARCH_EDGE_SECONDS = 2.5
SEARCH_CROSS_SECONDS = 5.0

# 2026-09-29 (ULTRON Task 1): full 360° rotational search (additive,
# default on per handoff). Legacy edge/cross constants above are kept
# untouched for USE_FULL_360_SEARCH = False revert.
USE_FULL_360_SEARCH = True
SEARCH_FULL_ROTATION_DEG = 360.0   # yaw span per sweep
SEARCH_ROTATION_SPEED = 150        # PWM for search pivot
SEARCH_MAX_SWEEPS = 2              # stop after this many full rotations
SEARCH_FALLBACK_SECONDS = 6.0      # fixed timer per sweep if IMU unavailable
SEARCH_PAUSE_SECONDS = 1.0         # stop-and-wait between sweeps (spec)
SEARCH_IDLE_KEY = "any key"        # key press resumes after low-power idle

POSE_CONFIDENCE_THRESHOLD = 0.52
POSE_MAINTAIN_THRESHOLD = 0.38
LOCK_GRACE_FRAMES = 10
POSE_CONFIDENCE_SMOOTHING_ALPHA = 0.65

POSE_MIN_KEY_VISIBILITY = 0.55
POSE_MIN_KEY_PRESENCE = 0.50
POSE_TORSO_RATIO_MIN = 0.35
POSE_TORSO_RATIO_MAX = 2.50
POSE_BAD_GEOMETRY_DAMPING = 0.35

POSE_STABILITY_WINDOW = 12
POSE_STABILITY_MIN_SAMPLES = 5
POSE_STABILITY_WIDTH_MAX_CV = 0.55
POSE_STABILITY_CENTER_MAX_PX = 55.0
POSE_STABILITY_SCORE_FLOOR = 0.35

LEG_MIN_KEY_VISIBILITY = 0.62
LEG_MIN_KEY_PRESENCE = 0.55
LEG_KNEE_DEVIATION_MAX = 55.0
LEG_SYMMETRY_MAX_ASYMMETRY = 0.30
LEG_TORSO_RATIO_MIN = 0.40
LEG_TORSO_RATIO_MAX = 0.95
LEG_KNEE_MIDWAY_MAX_OFFSET = 0.30
LEG_FOOT_RATIO_MIN = 0.06
LEG_FOOT_RATIO_MAX = 0.28
LEG_FOOT_RATIO_IDEAL = 0.17

LEG_HARD_REJECT_FLOOR = 0.18

LEG_MIN_VISIBILITY_BOX_WIDTH = 35
LEG_FULL_WEIGHT_BOX_WIDTH = 80

FUSED_DROP_THRESHOLD = 0.34

FORWARD_TURN_FLOOR = 0.32
PERSON_AWAY_VW_THRESHOLD = -20.0
HARD_TURN_ERROR_PX = 110
HARD_TURN_BOOST = 1.25

# Person memory gating.
PERSON_MEMORY_ENABLE = True
PERSON_MEMORY_MIN_FAILURES = 4

# 2026-10-02: acquisition hardening (additive, default on; set
# USE_ACQUIRE_HARDENING = False for legacy instant-lock behaviour).
# A fresh lock now requires (1) the candidate to match the remembered
# person's appearance when memory exists, and (2) position+size stability
# across consecutive frames. Kills poster/reflection/second-person locks
# without touching the maintain path.
USE_ACQUIRE_HARDENING = True
ACQUIRE_CONFIRM_FRAMES = 2
ACQUIRE_CONFIRM_WINDOW_S = 0.4
ACQUIRE_MAX_JUMP_PX = 120

# 2026-10-03: false-negative fixes for "detected a human but didn't
# follow". All additive and flag-gated; set each USE_* flag False to
# restore the 2026-10-02 behaviour exactly.
# - ACQUIRE_STABILITY_RELAX: the ×0.4 pose-stability jitter penalty also
#   hit FRESH acquisition, so any person whose motion kept the 12-frame
#   center window spread (walking, turning) stayed below the acquire
#   threshold forever: skeleton drawn, car never moved. Pre-lock now
#   skips the penalty — the confirm-streak gate below is the jitter
#   guard for fresh locks. The locked path keeps ×0.4 (tuned maintain
#   behaviour).
# - USE_ACQUIRE_LEG_FLOOR: the leg blend starves fresh locks at mid/near
#   range when legs walk, bend or crop out of frame (leg_score ~0 →
#   fused << threshold). A strong upper body alone can now acquire;
#   mirrors the 2026-09-28 locked-path fix. Locked path is already
#   leg-free.
# - USE_ACQUIRE_JUMP_SPEED: the fixed 120 px jump limit reset the
#   confirm streak every frame for a walking person at low frame rates;
#   the limit now scales with the time since the last candidate, keeping
#   120 px as the floor at high fps.
ACQUIRE_STABILITY_RELAX = True
USE_ACQUIRE_LEG_FLOOR = True
ACQUIRE_UPPER_FLOOR = 0.85
USE_ACQUIRE_JUMP_SPEED = True
ACQUIRE_JUMP_SPEED_PXPS = 450.0

# 2026-10-02: corner hard-pivot (additive, default on). When the person is
# more than PIVOT_CORNER_ERROR_PX off-center, stop and pivot in place
# instead of steering while driving (the ±MAX_FORWARD_TURN_LIMIT
# differential cannot slew the car around at that angle). The firmware
# pivots only at baseSpeed == 0, so a few braking frames precede the pivot.
# 2026-10-05b: engage from 60px (was 100). Between 60-100px the car used
# to rely on differential arcs while driving, which on this chassis and
# firmware barely yaws (inner wheel near/below its own deadband) - the
# "will not turn when I am off-centre" report. The firmware's pulsed
# proportional pivot is the reliable re-centring primitive, so it now
# engages from 60px. Release hysteresis stays 0.7x -> 42px.
USE_CORNER_PIVOT = True
PIVOT_CORNER_ERROR_PX = 60

# 2026-10-04: OpenVINO pose runtime (additive, default on). Loads the same
# BlazePose detector + landmark weights as OpenVINO IR and runs inference
# through the OpenVINO CPU plugin. Benchmarked on this i3-1005G1:
# tracking 25.4ms -> ~13ms (INT8), acquisition 30.5ms -> ~15ms; landmark
# parity vs MediaPipe ~2.6px median (lite) / ~2.5px (full). Only the model
# load and the two inference call sites change; PID, LegValidator,
# auto-tuner, UDP dispatch, adaptive lighting and all state tracking are
# untouched. Set False for the exact MediaPipe/TFLite behaviour.
USE_OPENVINO_POSE = True
OPENVINO_POSE_DIR_INT8 = os.path.join(BASE_DIR, "ov_models_int8")
OPENVINO_POSE_DIR_FP32 = os.path.join(BASE_DIR, "ov_models")
PIVOT_CORNER_CONFIRM_FRAMES = 2

# 2026-10-05: following-quality tuning (additive, default on; set False for
# the exact 2026-10-04 behaviour).
# - USE_DEADBAND_CLAMP: the DeadbandTuner learned deadband_pwm 83-94 in
#   env01/env02 while hand testing measured ~52 (best recorded 52). Any
#   straight_demand inside 52..94 was inflated to ~94 -> the car blew
#   through the stop distance (creep at 94+ PWM) and overshot. The value
#   is clamped back to MOTOR_DEADBAND_PWM while the auto-tuner may still
#   re-learn inside the sane band.
USE_DEADBAND_CLAMP = True
DEADBAND_PWM_MAX = 56.0
# - USE_TURN_SOFT_LANDING / USE_PIVOT_SOFT_ENGAGE: DISABLED after the
#   2026-10-05b field test ("sees me off-centre but will not turn").
#   The flashed firmware (esp32_ugv_firmware.ino) owns the damping:
#   its own steering PID (kp 0.35, 22px deadband, +-10/packet slew),
#   pulse pivots (40ms on / 130ms period with braking between), and a
#   post-pivot forward-entry ramp (280ms). The Python-side damping cut
#   the turn commands the firmware needed, and the stop-distance creep
#   drove forward instead of pivoting -> overshoot. Code kept for
#   revert; defaults are False.
USE_TURN_SOFT_LANDING = False
TURN_SOFT_LANDING_FULL_ERR_PX = 44.0
TURN_SOFT_LANDING_MIN_KEEP = 0.40
TURN_SOFT_LANDING_WALKER_VX = 120.0
TURN_SOFT_LANDING_SELF_TURN_REF = 40.0
USE_PIVOT_SOFT_ENGAGE = False
PIVOT_SOFT_ENGAGE_PX = 60.0
# - USE_FIRMWARE_PIVOT_MAP: pivot branches send the firmware's minimum
#   pivot PWM (145) instead of 185. The firmware clamps 185 -> 160 and
#   then uses max(MIN_PIVOT_PWM, turnLimit) as the floor of its own
#   proportional map, which degenerates map(|imageError|, 23..240 ->
#   145..160) into a constant 160. Sending 145 lets the firmware apply
#   its intended profile: 145 PWM at small angles, 160 at the frame
#   edge, pulsed 40/130ms - the gentle landing the Python side was
#   trying to hand-roll. PIVOT_TURN_SPEED stays for the legacy line.
USE_FIRMWARE_PIVOT_MAP = True
FIRMWARE_PIVOT_MIN_PWM = 145.0

# 2026-10-07: command-stream smoothing (additive, flag-gated; set False for
# the exact 2026-10-05c behaviour). The car felt like it had "two brains":
# the Python tracker computes a full error->PWM policy and the flashed
# firmware runs its OWN closed-loop steering PID (kp 0.35, 22 px deadband,
# +-10/packet slew) on the aim_x we stream. The firmware brain is the good
# one (it slews, filters and pulses by design); the jitter came from the
# noisy streams feeding it, so this block smooths the streams and NEVER
# retunes any constant:
# - USE_COMMAND_SMOOTHING: one-pole low-pass on the aim_x the tracker
#   streams (command format field 3). The firmware PID's kd = 0.020 with a
#   0.2/0.8 filter still reacts to measurement noise at 30-50 ms cadence;
#   cutting aim_x delta to <= AIM_SLEW_PER_PACKET px/packet (firmware's own
#   +-10 correction step expressed in its input domain) makes the firmware
#   slew limiter idle and its output follow a smooth ramp instead of
#   step-and-settle. Full-travel worst case 240 px in ~0.2 s - faster than
#   the car can physically yaw.
# - USE_STRAIGHT_PWM_SMOOTHING: a short low-pass (0.12 s) on the nonzero
#   straight_pwm stream removes the deadband inflator's step edges
#   (e.g. 55 -> 92) and the torque-boost ripple while keeping the onset
#   under ~0.2 s. Zero crossings snap (raw 0 -> send 0), so stop/brake
#   and firmware pivot engage happen exactly when they did before.
USE_COMMAND_SMOOTHING = True
AIM_SLEW_PER_PACKET = 10.0
AIM_SLEW_STILL_FACTOR = 2.0
AIM_SLEW_RELEASE_AFTER_S = 0.60
USE_STRAIGHT_PWM_SMOOTHING = True
STRAIGHT_PWM_SMOOTH_TAU_S = 0.12

# Motor feed-forward assist.
MOTOR_FF_ENABLE = True
MOTOR_FF_WEIGHT = 0.35

# 2026-09-29: Temporal consistency boost (additive, default off).
# Rewards tracks whose recent positions follow a smooth straight-line
# prediction (×1.15) and damps erratic ones (×0.85). Neutral (×1.0)
# until 3 recorded positions exist.
USE_TEMPORAL_BOOST = False
TEMPORAL_BOOST_WINDOW = 5
TEMPORAL_BOOST_MATCH_PX = 40.0
TEMPORAL_BOOST_GAIN = 1.15
TEMPORAL_BOOST_DAMP = 0.85

# 2026-09-29: Adaptive ROI tightening (additive, default off).
# Shrinks the pose crop when pose stability is high, expands back when it
# drops. NOTE: the legacy side formula has a hard box_w*2.0 floor that a
# margin <= 0.5 can never beat, so tight mode relaxes that floor to
# ROI_MIN_SIDE (see _compute_roi). Gains are largest up close, where the
# crop is biggest.
USE_ADAPTIVE_ROI = False
ROI_MARGIN_TIGHT = 0.15           # margin when stability is high
ROI_STABILITY_HIGH = 0.70         # stability >= this -> fully tight
ROI_STABILITY_LOW = 0.45          # stability <= this -> fully loose
ROI_MARGIN_SLEW_PER_FRAME = 0.05  # max margin change per frame (no pops)

# 2026-09-29: Pose frame skipping (additive, default off).
# Every Nth frame reuses the last accepted landmarks and lets the Kalman
# filter run predict-only instead of running MediaPipe. Only active while
# the person has been locked steadily. The auto-tuner monitor still samples
# these frames as detections (cached landmarks pass maintain), so the
# hill-climber never sees a fake quality drop.
USE_FRAME_SKIP = False
FRAME_SKIP_EVERY = 3             # run pose on N-1 of every N frames
FRAME_SKIP_MIN_LOCK_FRAMES = 5   # consecutive locked frames before skipping

# 2026-09-30 (ULTRON Task 2A): full pose model on acquisition (additive).
# After a fresh lock the heavier pose_landmarker_full runs for a short
# window, then tracking switches back to lite so steady-state FPS is
# unchanged. DEFAULT exit is the FIXED FULL_MODEL_ACQUIRE_SECONDS window —
# the configuration verified good on the car. Set
# USE_FULL_MODEL_STABILITY_EXIT = True to hand off to lite as soon as pose
# stability crosses FULL_MODEL_STABILITY_EXIT instead (FULL_MODEL_MAX_SECONDS
# caps that mode). Requires pose_landmarker_full.task in this folder —
# flag is inert without it.
USE_FULL_MODEL_ON_ACQUIRE = True
USE_FULL_MODEL_STABILITY_EXIT = False
FULL_MODEL_ACQUIRE_SECONDS = 1.0   # fixed window length after each lock
FULL_MODEL_STABILITY_EXIT = 0.60   # stability mode: last_stability >= -> lite
FULL_MODEL_MAX_SECONDS = 5.0       # stability mode: hard cap on the window
FULL_MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker_full.task")

# 2026-10-16: reactive obstacle ranging + guard (additive, default off).
# Until this change the vehicle had no perception between itself and the
# person it follows -- the followed person was the only path plan, and the
# report's own limitations section called that the largest gap against
# every commercially deployed system. The layer is REACTIVE: it scales
# forward speed down and stops short. There is no map, no path, no re-route.
#
# Ranging comes from an HC-SR04 sonar on the ESP32, which posts `R:<cm>`
# telemetry to the host on the same uplink port the mode button already
# uses (4211). With no sonar wired, USE_VISION_OBSTACLE supplies a
# monocular proximity cue from the existing camera -- a proxy with real
# uncertainty, hence its own flag and default-off state.
USE_OBSTACLE_GUARD = False
USE_ULTRASONIC_OBSTACLE = False    # inert without a wired HC-SR04
USE_VISION_OBSTACLE = False        # monocular cue, lower trust, off by default
OBSTACLE_UDP_LISTEN_PORT = 4211    # ESP32 -> host telemetry (BTN_PRESS, R:)
OBSTACLE_STOP_CM = 35.0            # hard zero of forward drive at/below this
OBSTACLE_SLOW_CM = 120.0           # begin ramping speed down at this
OBSTACLE_MIN_SCALE = 0.45          # floor of the slow-zone ramp
OBSTACLE_BLOCK_CONFIRM_FRAMES = 3  # close readings needed to latch BLOCKED
OBSTACLE_CLEAR_RELEASE_FRAMES = 4  # clear readings needed to release the latch
OBSTACLE_SENSOR_TIMEOUT_S = 1.0    # silence longer than this = degraded
OBSTACLE_DROPOUT_SCALE = 0.6       # throttle, never stop, on a silent sensor
OBSTACLE_STANDOFF_MARGIN_CM = 25.0  # the followed person is not an obstacle
VISION_OBSTACLE_ROI_TOP = 0.55     # proximity band = lower 45% of the frame
VISION_OBSTACLE_FULL_FRACTION = 0.42  # edge fraction read as "at the bumper"

POSE_IDX_NOSE = 0
POSE_IDX_L_SHOULDER = 11
POSE_IDX_R_SHOULDER = 12
POSE_IDX_L_HIP = 23
POSE_IDX_R_HIP = 24
POSE_IDX_L_KNEE = 25
POSE_IDX_R_KNEE = 26
POSE_IDX_L_ANKLE = 27
POSE_IDX_R_ANKLE = 28
POSE_IDX_L_HEEL = 29
POSE_IDX_R_HEEL = 30
POSE_IDX_L_FOOT = 31
POSE_IDX_R_FOOT = 32

DISTANCE_CALIBRATION_PATH = os.path.join(
    BASE_DIR, "human_tracker_mediapipe_calibration.json"
)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


# ============================================================
# CALIBRATION
# ============================================================

def load_stop_box_width():
    try:
        with open(DISTANCE_CALIBRATION_PATH, "r", encoding="utf-8") as file:
            calibration = json.load(file)
        width = int(calibration["stop_box_width"])
        if width >= MIN_STOP_BOX_WIDTH:
            print(f"[INFO] Loaded {STOP_DISTANCE_METERS:.1f} m stop "
                  f"calibration: {width}px")
            return width
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        pass
    return DEFAULT_STOP_BOX_WIDTH


def save_stop_box_width(width):
    calibration = {
        "stop_distance_meters": STOP_DISTANCE_METERS,
        "stop_box_width": int(width),
    }
    try:
        with open(DISTANCE_CALIBRATION_PATH, "w", encoding="utf-8") as file:
            json.dump(calibration, file, indent=2)
        print(f"[INFO] Saved {STOP_DISTANCE_METERS:.1f} m stop "
              f"calibration: {width}px")
    except OSError as error:
        print(f"[WARN] Could not save distance calibration: {error}")


STOP_BOX_WIDTH = load_stop_box_width()


def send_command(message):
    try:
        sock.sendto(message.encode("ascii"), (ESP32_IP, ESP32_PORT))
    except Exception:
        pass


# ============================================================
# CAMERA
# ============================================================

class FreshFrameReader:
    def __init__(self, stream_url):
        self.stream_url = stream_url
        self.cap_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.cap = None
        self.frame = None
        self.ret = False
        self.running = True
        # 2026-09-29: stream health tracking (fail counter + stall detector).
        self._fail_count = 0
        self._last_frame_sig = None
        self._last_progress = time.monotonic()
        self._open_camera()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _open_camera(self):
        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.stream_url)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

    def _update(self):
        while self.running:
            with self.cap_lock:
                cap = self.cap
                if cap is None or not cap.isOpened():
                    need_reopen = True
                    ret = False
                    frame = None
                else:
                    need_reopen = False
                    ret, frame = cap.read()
            if need_reopen:
                time.sleep(0.25)
                self._open_camera()
            elif ret and frame is not None:
                with self.frame_lock:
                    self.ret = True
                    self.frame = frame
                self._fail_count = 0
                # 2026-09-29: stalled-stream guard — identical frames for
                # more than 2 s means the stream is frozen: reconnect.
                sig = (frame.shape, int(frame[::16, ::16, 0].sum()))
                now = time.monotonic()
                if sig == self._last_frame_sig:
                    if now - self._last_progress > 2.0:
                        print("[CAMERA] Stream stalled — reconnecting")
                        self._last_progress = now
                        self._open_camera()
                else:
                    self._last_frame_sig = sig
                    self._last_progress = now
            else:
                # 2026-09-29: 30 consecutive failed reads → reconnect.
                self._fail_count += 1
                if self._fail_count >= 30:
                    print("[CAMERA] 30 consecutive read failures — reconnecting")
                    self._fail_count = 0
                    self._open_camera()
                time.sleep(0.005)

    def read(self):
        with self.frame_lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self):
        self.running = False
        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


# ============================================================
# ADAPTIVE LIGHTING
# ============================================================

_lut_cache = {"gamma": None, "lut": None}
_lut_frame_counter = 0
LIGHTING_GAMMA_STRENGTH = 1.00

# 2026-09-29: Lighting-mode selection (camera preprocessing only).
FILTER_MODE_HYSTERESIS_FRAMES = 3   # consecutive frames to confirm a mode switch
FILTER_BLUR_LAPLACIAN_MIN = 30.0    # Laplacian variance below this = blurred
FILTER_DOWNSCALE_LUM_MAX = 60.0     # mean lum below this -> MediaPipe gets 320x240


def _build_gamma_lut(gamma):
    inv_gamma = 1.0 / gamma
    return np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8
    )


# 2026-09-29: Lighting-mode state (camera preprocessing only).
_filter_mode = "NORMAL"
_filter_mode_pending = "NORMAL"
_filter_mode_pending_count = 0
_last_enhance_stats = {"mode": "NORMAL", "mean_lum": 0.0, "l_std": 0.0}
_frame_blurred = False


def select_filter_mode(frame):
    """Classify lighting: BRIGHT / NORMAL / DIM / BACKLIT / GAMMA-ONLY.

    Hysteresis: a new mode must win FILTER_MODE_HYSTERESIS_FRAMES consecutive
    frames before the active mode switches (no per-frame flicker).
    """
    global _filter_mode, _filter_mode_pending, _filter_mode_pending_count

    small = cv2.resize(
        frame,
        (max(1, frame.shape[1] // 8), max(1, frame.shape[0] // 8)),
        interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    l_std = float(np.std(gray))
    _last_enhance_stats["mean_lum"] = mean_lum
    _last_enhance_stats["l_std"] = l_std

    if l_std > 55.0:
        mode = "BACKLIT"
    elif mean_lum > 175.0 and l_std < 35.0:
        mode = "BRIGHT"
    elif mean_lum < 90.0 and l_std < 40.0:
        mode = "DIM"
    elif 90.0 <= mean_lum <= 175.0:
        mode = "NORMAL"
    else:
        mode = "GAMMA-ONLY"

    if mode == _filter_mode:
        _filter_mode_pending_count = 0
    elif mode == _filter_mode_pending:
        _filter_mode_pending_count += 1
        if _filter_mode_pending_count >= FILTER_MODE_HYSTERESIS_FRAMES:
            _filter_mode = mode
            _filter_mode_pending_count = 0
    else:
        _filter_mode_pending = mode
        _filter_mode_pending_count = 1

    _last_enhance_stats["mode"] = _filter_mode
    return _filter_mode


def _apply_filter_chain(frame, mode):
    """Per-mode filter chain. Gamma LUT comes from _lut_cache (never rebuilt
    per frame); CLAHE clip/tile per the lighting-mode table."""
    if mode == "BRIGHT":
        # Mild denoise, no gamma, mild CLAHE: stops over-amplification.
        # The cached LUT is identity at gamma 1.0; for very hot scenes it
        # is a mild down-map toward the 100-180 sweet spot (spec).
        out = cv2.LUT(frame, _lut_cache["lut"])
        out = cv2.bilateralFilter(out, 5, 40, 40)
        clip, tile = 1.3, (8, 8)
    elif mode == "DIM":
        # Bilateral denoise first, then strong gamma, then CLAHE.
        out = cv2.bilateralFilter(frame, 5, 40, 40)
        out = cv2.LUT(out, _lut_cache["lut"])
        clip, tile = 2.5, (8, 8)
    elif mode == "BACKLIT":
        # Denoise, mild gamma, strong CLAHE with larger tiles to lift shadows.
        out = cv2.bilateralFilter(frame, 5, 40, 40)
        out = cv2.LUT(out, _lut_cache["lut"])
        clip, tile = 3.0, (4, 4)
    elif mode == "GAMMA-ONLY":
        return cv2.LUT(frame, _lut_cache["lut"])
    else:  # NORMAL
        out = cv2.LUT(frame, _lut_cache["lut"])
        clip, tile = 2.0, (8, 8)

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def enhance_for_detection(frame):
    global _lut_frame_counter, _frame_blurred
    if not USE_ADAPTIVE_CLAHE:
        return cv2.convertScaleAbs(frame, alpha=1.15, beta=10)

    _lut_frame_counter += 1
    mode = select_filter_mode(frame)

    # Motion-blur guard: Laplacian variance on a small grayscale.
    # Re-check every frame while blurred, else on the refresh cadence.
    if (_lut_frame_counter % LIGHTING_REFRESH_INTERVAL == 0 or
            _frame_blurred):
        blur_small = cv2.resize(frame, (160, 120),
                                interpolation=cv2.INTER_AREA)
        _frame_blurred = (
            float(cv2.Laplacian(blur_small, cv2.CV_64F).var()) <
            FILTER_BLUR_LAPLACIAN_MIN)

    if (_lut_cache["lut"] is None or
            _lut_frame_counter % LIGHTING_REFRESH_INTERVAL == 0):
        mean_lum = _last_enhance_stats["mean_lum"]

        if _filter_mode == "BRIGHT":
            # No brightening. If the scene is very hot (flat bright room),
            # map its mean down to ~172 with a mild gamma so MediaPipe
            # stays in its 100-180 sweet spot (spec assertion).
            if mean_lum > 190.0:
                base_gamma = (math.log(max(1.0, mean_lum) / 255.0) /
                              math.log(172.0 / 255.0))
                base_gamma = max(0.60, min(1.0, base_gamma))
            else:
                base_gamma = 1.0
        elif _filter_mode == "BACKLIT":
            base_gamma = 1.15           # mild lift for the shadow side
        elif _filter_mode == "DIM":
            # Strong gamma: pull the whole frame toward the sweet spot.
            base_gamma = 1.0 + (100.0 - mean_lum) / 100.0 * 1.40
        elif mean_lum < 100.0:
            base_gamma = 1.0 + (100.0 - mean_lum) / 100.0 * 0.55
        elif mean_lum > 180.0:
            base_gamma = 1.0 - (mean_lum - 180.0) / 75.0 * 0.40
        else:
            base_gamma = 1.0
        base_gamma = max(0.60, min(1.60, base_gamma))

        gamma = 1.0 + (base_gamma - 1.0) * LIGHTING_GAMMA_STRENGTH
        gamma = max(0.55, min(1.70, gamma))

        if gamma != _lut_cache["gamma"]:
            _lut_cache["gamma"] = gamma
            _lut_cache["lut"] = _build_gamma_lut(gamma)

    return _apply_filter_chain(frame, _filter_mode)


# ============================================================
# KALMAN
# ============================================================

class KalmanTracker2D:
    def __init__(self,
                 process_noise=KALMAN_PROCESS_NOISE,
                 measurement_noise=KALMAN_MEASUREMENT_NOISE,
                 initial_variance=KALMAN_INITIAL_VARIANCE):
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.initial_variance = float(initial_variance)
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * self.initial_variance
        self.F = np.eye(6, dtype=np.float64)
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.Q = np.eye(6, dtype=np.float64) * self.q
        self.R = np.eye(3, dtype=np.float64) * self.r
        self.initialized = False
        self.last_dt = 1.0 / 30.0

    def set_dt(self, dt):
        dt = max(0.005, min(0.20, float(dt)))
        self.last_dt = dt
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state()

    def update(self, z):
        z = np.asarray(z, dtype=np.float64).reshape(3, 1)
        if not self.initialized:
            self.x[0:3, 0] = z[:, 0]
            self.x[3:6, 0] = 0.0
            self.initialized = True
            return self.state()
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return self.state()
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return self.state()

    def state(self):
        return self.x.flatten()

    def predict_ahead(self, seconds):
        s = self.x.flatten()
        return (s[0] + s[3] * seconds,
                s[1] + s[4] * seconds,
                s[2] + s[5] * seconds)

    def reset(self):
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * self.initial_variance
        self.initialized = False


# ============================================================
# PID
# ============================================================

class PID:
    def __init__(self, kp, ki, kd, out_min, out_max,
                 integral_limit=None, derivative_filter=0.65):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.integral_limit = (integral_limit if integral_limit is not None
                               else (out_max - out_min))
        self.derivative_filter = derivative_filter
        self.integral = 0.0
        self.last_error = 0.0
        self.last_deriv = 0.0
        self.last_time = None

    def update(self, error, now):
        dt = (1.0 / 30.0) if self.last_time is None else max(
            0.005, min(0.20, now - self.last_time))
        self.last_time = now
        self.integral += error * dt
        self.integral = float(np.clip(self.integral,
                                      -self.integral_limit,
                                      self.integral_limit))
        raw_deriv = (error - self.last_error) / dt
        self.last_error = error
        self.last_deriv = (self.derivative_filter * self.last_deriv +
                           (1.0 - self.derivative_filter) * raw_deriv)
        out = (self.kp * error + self.ki * self.integral +
               self.kd * self.last_deriv)
        return float(np.clip(out, self.out_min, self.out_max))

    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0
        self.last_deriv = 0.0
        self.last_time = None


# ============================================================
# MOTOR CONTROLLER
# ============================================================

class MotorController:
    def __init__(self,
                 max_pwm_accel_per_s=MOTOR_MAX_PWM_ACCEL_PER_S,
                 deadband_pwm=MOTOR_DEADBAND_PWM,
                 boost_max=TORQUE_BOOST_MAX,
                 start_kick_pwm=START_KICK_PWM):
        self.max_pwm_accel_per_s = max_pwm_accel_per_s
        self.deadband_pwm = deadband_pwm
        self.boost_max = boost_max
        self.start_kick_pwm = start_kick_pwm
        self.prev_straight = 0.0
        self.prev_turn = 0.0
        self.last_time = None
        self.last_torque_factor = 1.0

    def _slew(self, target, previous, dt):
        if abs(previous) < 5.0 and abs(target) >= self.deadband_pwm * 0.5:
            return float(math.copysign(
                max(abs(target) * 0.7, self.start_kick_pwm), target))
        max_delta = self.max_pwm_accel_per_s * dt
        delta = target - previous
        if delta > max_delta:
            delta = max_delta
        elif delta < -max_delta:
            delta = -max_delta
        return previous + delta

    def _apply_deadband(self, pwm):
        if pwm == 0:
            return 0
        sign = 1 if pwm > 0 else -1
        mag = abs(pwm)
        if mag < self.deadband_pwm:
            mag = self.deadband_pwm + (self.deadband_pwm - mag) * 0.25
        return int(sign * mag)

    def compute(self, straight_demand, turn_demand, now,
                velocity_w=0.0, angle_error=0.0):
        dt = (1.0 / 30.0) if self.last_time is None else max(
            0.005, min(0.20, now - self.last_time))
        self.last_time = now

        closing = max(0.0, velocity_w)
        closing_factor = min(1.0, closing / 180.0)
        turn_factor = min(1.0, abs(angle_error) / 55.0)
        demand = max(closing_factor, turn_factor)
        torque_factor = 1.0 + (self.boost_max - 1.0) * demand
        self.last_torque_factor = torque_factor

        boosted = float(np.clip(straight_demand * torque_factor,
                                -MAX_FORWARD_SPEED * 1.5,
                                MAX_FORWARD_SPEED * 1.5))
        straight = self._slew(boosted, self.prev_straight, dt)
        turn = self._slew(turn_demand, self.prev_turn, dt)
        self.prev_straight = straight
        self.prev_turn = turn

        straight_pwm = self._apply_deadband(straight)
        turn_pwm = int(np.clip(turn, -PIVOT_TURN_SPEED, PIVOT_TURN_SPEED))
        return straight_pwm, turn_pwm

    def reset(self):
        self.prev_straight = 0.0
        self.prev_turn = 0.0
        self.last_time = None
        self.last_torque_factor = 1.0


# ============================================================
# GEOMETRY
# ============================================================

def _angle_3pt(a, b, c):
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    m1 = math.hypot(v1x, v1y)
    m2 = math.hypot(v2x, v2y)
    if m1 < 1e-6 or m2 < 1e-6:
        return 180.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (m1 * m2)))
    return math.degrees(math.acos(cos_t))


def _lm_conf(lm):
    return min(float(getattr(lm, "visibility", 0.0)),
               float(getattr(lm, "presence", 0.0)))


# ============================================================
# CONFIDENCE
# ============================================================

def compute_upper_body_confidence(landmarks):
    try:
        nose = landmarks[POSE_IDX_NOSE]
        ls = landmarks[POSE_IDX_L_SHOULDER]
        rs = landmarks[POSE_IDX_R_SHOULDER]
        lh = landmarks[POSE_IDX_L_HIP]
        rh = landmarks[POSE_IDX_R_HIP]
        lk = landmarks[POSE_IDX_L_KNEE]
        rk = landmarks[POSE_IDX_R_KNEE]
    except IndexError:
        return 0.0

    for anchor in (ls, rs, lh, rh):
        if float(getattr(anchor, "visibility", 0.0)) < POSE_MIN_KEY_VISIBILITY:
            return 0.0
        if float(getattr(anchor, "presence", 0.0)) < POSE_MIN_KEY_PRESENCE:
            return 0.0

    anchors = (nose, ls, rs, lh, rh)
    base = sum(_lm_conf(a) for a in anchors) / len(anchors)

    smid_y = (ls.y + rs.y) * 0.5
    hmid_y = (lh.y + rh.y) * 0.5
    torso = abs(hmid_y - smid_y)
    sw = abs(ls.x - rs.x)
    if sw < 1e-3:
        return 0.0
    ratio = torso / sw
    geom = (1.0 if POSE_TORSO_RATIO_MIN <= ratio <= POSE_TORSO_RATIO_MAX
            else POSE_BAD_GEOMETRY_DAMPING)

    knee_conf = 0.5 * (_lm_conf(lk) + _lm_conf(rk))
    score = base * geom * (0.85 + 0.15 * knee_conf)
    return float(max(0.0, min(1.0, score)))


# ============================================================
# POSE STABILITY
# ============================================================

class PoseStabilityTracker:
    def __init__(self, window=POSE_STABILITY_WINDOW):
        self.widths = collections.deque(maxlen=window)
        self.centers = collections.deque(maxlen=window)

    def add(self, width, cx):
        self.widths.append(float(width))
        self.centers.append(float(cx))

    def score(self):
        if len(self.widths) < POSE_STABILITY_MIN_SAMPLES:
            return 0.65
        arr_w = np.asarray(self.widths, dtype=np.float64)
        arr_c = np.asarray(self.centers, dtype=np.float64)
        mean_w = max(1.0, float(np.mean(arr_w)))
        cv_w = float(np.std(arr_w)) / mean_w
        std_c = float(np.std(arr_c))
        w_score = max(0.0, 1.0 - cv_w / POSE_STABILITY_WIDTH_MAX_CV)
        c_score = max(0.0, 1.0 - std_c / POSE_STABILITY_CENTER_MAX_PX)
        return float(0.5 * w_score + 0.5 * c_score)

    def reset(self):
        self.widths.clear()
        self.centers.clear()


# ============================================================
# LEG VALIDATOR
# ============================================================

class LegValidator:
    def __init__(self, history_size=10):
        self.knee_angle_history = collections.deque(maxlen=history_size)
        self.score_history = collections.deque(maxlen=history_size)
        self.cached_score = 0.0

    def validate(self, landmarks, world_landmarks, img_w, img_h):
        try:
            lh = landmarks[POSE_IDX_L_HIP]
            rh = landmarks[POSE_IDX_R_HIP]
            lk = landmarks[POSE_IDX_L_KNEE]
            rk = landmarks[POSE_IDX_R_KNEE]
            la = landmarks[POSE_IDX_L_ANKLE]
            ra = landmarks[POSE_IDX_R_ANKLE]
            l_foot = landmarks[POSE_IDX_L_FOOT]
            r_foot = landmarks[POSE_IDX_R_FOOT]
            ls = landmarks[POSE_IDX_L_SHOULDER]
            rs = landmarks[POSE_IDX_R_SHOULDER]
        except IndexError:
            return 0.0

        for lm in (lk, rk, la, ra, l_foot, r_foot):
            if float(getattr(lm, "visibility", 0.0)) < LEG_MIN_KEY_VISIBILITY:
                return 0.0
            if float(getattr(lm, "presence", 0.0)) < LEG_MIN_KEY_PRESENCE:
                return 0.0

        def px(lm):
            return (lm.x * img_w, lm.y * img_h)

        LH, RH = px(lh), px(rh)
        LK, RK = px(lk), px(rk)
        LA, RA = px(la), px(ra)

        l_ang = _angle_3pt(LH, LK, LA)
        r_ang = _angle_3pt(RH, RK, RA)
        avg_ang = (l_ang + r_ang) * 0.5
        knee_dev = abs(180.0 - avg_ang)
        knee_score = float(np.clip(
            1.0 - knee_dev / LEG_KNEE_DEVIATION_MAX, 0.0, 1.0))

        l_leg = math.hypot(LH[0] - LK[0], LH[1] - LK[1]) + \
                math.hypot(LK[0] - LA[0], LK[1] - LA[1])
        r_leg = math.hypot(RH[0] - RK[0], RH[1] - RK[1]) + \
                math.hypot(RK[0] - RA[0], RK[1] - RA[1])
        avg_leg = max(1.0, (l_leg + r_leg) * 0.5)
        asym = abs(l_leg - r_leg) / avg_leg
        symmetry_score = float(np.clip(
            1.0 - asym / LEG_SYMMETRY_MAX_ASYMMETRY, 0.0, 1.0))

        smid_x = (ls.x + rs.x) * 0.5 * img_w
        smid_y = (ls.y + rs.y) * 0.5 * img_h
        hmid_x = (LH[0] + RH[0]) * 0.5
        hmid_y = (LH[1] + RH[1]) * 0.5
        torso = math.hypot(smid_x - hmid_x, smid_y - hmid_y)
        torso_ratio = torso / avg_leg

        if LEG_TORSO_RATIO_MIN <= torso_ratio <= LEG_TORSO_RATIO_MAX:
            torso_score = 1.0
        elif torso_ratio < LEG_TORSO_RATIO_MIN:
            torso_score = float(np.clip(
                torso_ratio / LEG_TORSO_RATIO_MIN, 0.0, 1.0))
        else:
            torso_score = float(np.clip(
                1.0 - (torso_ratio - LEG_TORSO_RATIO_MAX) /
                LEG_TORSO_RATIO_MAX, 0.0, 1.0))

        l_mid = ((LH[0] + LA[0]) * 0.5, (LH[1] + LA[1]) * 0.5)
        r_mid = ((RH[0] + RA[0]) * 0.5, (RH[1] + RA[1]) * 0.5)
        l_off = math.hypot(LK[0] - l_mid[0], LK[1] - l_mid[1]) / avg_leg
        r_off = math.hypot(RK[0] - r_mid[0], RK[1] - r_mid[1]) / avg_leg
        knee_pos_score = float(np.clip(
            1.0 - (l_off + r_off) / LEG_KNEE_MIDWAY_MAX_OFFSET, 0.0, 1.0))

        l_foot_len = math.hypot(
            (l_foot.x - la.x) * img_w, (l_foot.y - la.y) * img_h)
        r_foot_len = math.hypot(
            (r_foot.x - ra.x) * img_w, (r_foot.y - ra.y) * img_h)
        l_foot_ratio = l_foot_len / max(1.0, l_leg)
        r_foot_ratio = r_foot_len / max(1.0, r_leg)
        avg_foot_ratio = 0.5 * (l_foot_ratio + r_foot_ratio)

        if LEG_FOOT_RATIO_MIN <= l_foot_ratio <= LEG_FOOT_RATIO_MAX and \
           LEG_FOOT_RATIO_MIN <= r_foot_ratio <= LEG_FOOT_RATIO_MAX:
            foot_score = 1.0
        else:
            foot_score = float(np.clip(
                1.0 - abs(LEG_FOOT_RATIO_IDEAL - avg_foot_ratio) /
                LEG_FOOT_RATIO_IDEAL, 0.0, 1.0))

        self.knee_angle_history.append(avg_ang)
        if len(self.knee_angle_history) >= 4:
            knee_std = float(np.std(self.knee_angle_history))
            temporal_score = float(np.clip(1.0 - knee_std / 25.0, 0.0, 1.0))
        else:
            temporal_score = 0.7

        world_score = 1.0
        if world_landmarks is not None:
            try:
                wlh = world_landmarks[POSE_IDX_L_HIP]
                wla = world_landmarks[POSE_IDX_L_ANKLE]
                wrh = world_landmarks[POSE_IDX_R_HIP]
                wra = world_landmarks[POSE_IDX_R_ANKLE]
                l_len_m = math.hypot(
                    wla.x - wlh.x, wla.y - wlh.y, wla.z - wlh.z)
                r_len_m = math.hypot(
                    wra.x - wrh.x, wra.y - wrh.y, wra.z - wrh.z)
                avg_len_m = 0.5 * (l_len_m + r_len_m)
                if 0.55 <= avg_len_m <= 1.25:
                    world_score = 1.0
                else:
                    world_score = float(np.clip(
                        1.0 - abs(0.90 - avg_len_m) / 0.90, 0.0, 1.0))
            except (IndexError, AttributeError):
                world_score = 1.0

        critical = (knee_score, torso_score, foot_score,
                    symmetry_score, knee_pos_score)
        if min(critical) < LEG_HARD_REJECT_FLOOR:
            self.score_history.append(0.0)
            return 0.0

        score = (0.22 * knee_score + 0.14 * symmetry_score +
                 0.22 * torso_score + 0.12 * knee_pos_score +
                 0.18 * foot_score + 0.07 * temporal_score +
                 0.05 * world_score)
        score = float(np.clip(score, 0.0, 1.0))
        self.score_history.append(score)
        self.cached_score = score
        return score

    def decay(self):
        self.cached_score *= LEG_VALIDATE_DECAY
        return self.cached_score

    def reset(self):
        self.knee_angle_history.clear()
        self.score_history.clear()
        self.cached_score = 0.0


# ============================================================
# TEMPORAL CONSISTENCY BOOST (additive, 2026-09-29)
# ============================================================

class TemporalConsistencyBoost:
    """Scores how well recent accepted positions follow a linear-motion
    prediction. Smooth human motion -> boost, erratic motion -> damp.
    Uses time.monotonic() so irregular frame timing does not distort
    the velocity estimate."""

    def __init__(self, window=TEMPORAL_BOOST_WINDOW):
        self.samples = collections.deque(maxlen=window)

    def add(self, x, y, now=None):
        self.samples.append(
            (float(x), float(y),
             time.monotonic() if now is None else float(now)))

    def score(self):
        if len(self.samples) < 3:
            return 1.0  # not enough history: neutral, never punishes
        (x1, y1, t1), (x2, y2, t2), (x3, y3, t3) = \
            self.samples[-3], self.samples[-2], self.samples[-1]
        dt_prev = t2 - t1
        dt_next = t3 - t2
        if dt_prev <= 0.0 or dt_next <= 0.0:
            return 1.0
        vx = (x2 - x1) / dt_prev
        vy = (y2 - y1) / dt_prev
        pred_x = x2 + vx * dt_next
        pred_y = y2 + vy * dt_next
        err = math.hypot(x3 - pred_x, y3 - pred_y)
        if err <= TEMPORAL_BOOST_MATCH_PX:
            return TEMPORAL_BOOST_GAIN
        return TEMPORAL_BOOST_DAMP

    def apply(self, confidence):
        return float(min(0.99, confidence * self.score()))

    def reset(self):
        self.samples.clear()


class AdaptiveRoiController:
    """2026-09-29 (additive): maps pose stability to an effective ROI margin
    between ROI_MARGIN (legacy loose) and ROI_MARGIN_TIGHT. Slew-limited so
    the crop grows/shrinks gradually. Starts and resets to loose."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.margin = ROI_MARGIN

    def update(self, stability):
        s = max(0.0, min(1.0, float(stability)))
        if s >= ROI_STABILITY_HIGH:
            target = ROI_MARGIN_TIGHT
        elif s <= ROI_STABILITY_LOW:
            target = ROI_MARGIN
        else:
            frac = ((s - ROI_STABILITY_LOW) /
                    (ROI_STABILITY_HIGH - ROI_STABILITY_LOW))
            target = ROI_MARGIN - frac * (ROI_MARGIN - ROI_MARGIN_TIGHT)
        delta = target - self.margin
        if delta > ROI_MARGIN_SLEW_PER_FRAME:
            delta = ROI_MARGIN_SLEW_PER_FRAME
        elif delta < -ROI_MARGIN_SLEW_PER_FRAME:
            delta = -ROI_MARGIN_SLEW_PER_FRAME
        self.margin += delta
        return self.margin


# ============================================================
# ROI
# ============================================================

class _RemappedLandmark:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x, y, z, visibility, presence):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.visibility = float(visibility)
        self.presence = float(presence)


def _compute_roi(center_x, center_y, box_w, frame_w, frame_h):
    # 2026-09-29: adaptive tight crop (flag-off or margin None -> legacy
    # formula below, byte-identical behaviour).
    if USE_ADAPTIVE_ROI and _adaptive_roi_margin is not None:
        side = int(max(box_w * (1.0 + 2.0 * _adaptive_roi_margin),
                       ROI_MIN_SIDE))
    else:
        side = int(max(box_w * (1.0 + 2.0 * ROI_MARGIN),
                       box_w * 2.0, ROI_MIN_SIDE))
    side = min(side, frame_w, frame_h, ROI_MAX_SIDE)
    x = int(center_x - side * 0.5)
    y = int(center_y - side * 0.5)
    x = max(0, min(frame_w - side, x))
    y = max(0, min(frame_h - side, y))
    return x, y, side, side


def _remap_landmarks(landmarks, x0, y0, w, h, full_w, full_h):
    out = []
    inv_full_w = 1.0 / full_w
    inv_full_h = 1.0 / full_h
    for lm in landmarks:
        new_x = (x0 + lm.x * w) * inv_full_w
        new_y = (y0 + lm.y * h) * inv_full_h
        out.append(_RemappedLandmark(
            x=new_x, y=new_y, z=lm.z,
            visibility=getattr(lm, "visibility", 1.0),
            presence=getattr(lm, "presence", 1.0)))
    return out


def count_fingers(landmarks):
    tip_ids = [4, 8, 12, 16, 20]
    fingers = [1 if landmarks[4].x < landmarks[3].x else 0]
    for i in range(1, 5):
        fingers.append(1 if landmarks[tip_ids[i]].y <
                       landmarks[tip_ids[i] - 2].y else 0)
    return sum(fingers)


# ============================================================
# DISPLAY OVERLAYS (skeleton-bounded visualizer, display-only)
# ============================================================
# 2026-10-01: everything in this section draws on display_frame only and
# never feeds back into tracking, PersonMemory, the Kalman filter, or the
# tuner. The control path keeps its own geometry: cached_box_w, kstate[2],
# STOP_BOX_WIDTH, and the PID errors are untouched by these visuals.

# Shoulders + torso box, upper/lower arms, hips-knees-ankles, plus the
# heel/foot-index extensions (indices 29-32) for a complete lower body.
SKELETON_CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),   # shoulders + torso box
    (11, 13), (13, 15), (12, 14), (14, 16),   # upper + lower arms
    (23, 25), (25, 27), (24, 26), (26, 28),   # hips to knees to ankles
    (27, 29), (29, 31), (28, 30), (30, 32),   # ankles to heels to feet
]

SKEL_LINE_COLOR = (0, 255, 0)        # green skeleton lines
SKEL_LINE_THICKNESS = 2
SKEL_JOINT_COLOR = (0, 0, 255)       # solid red joint/face dots
SKEL_JOINT_RADIUS = 3
SKEL_FACE_DOT_END = 10               # face landmarks are indices 0..10
SKEL_VISIBILITY_MIN = 0.30           # suppress ghosts of undetected joints
DISPLAY_BOX_PAD_PX = 15              # padding around landmark bounds
DISPLAY_BOX_COLOR = (255, 0, 255)    # magenta display bounding box
DISPLAY_BOX_THICKNESS = 2
DISPLAY_AREA_COLOR = (255, 0, 255)   # magenta bold area readout
DISPLAY_AREA_SCALE = 1.0
DISPLAY_AREA_THICKNESS = 2
CROSSHAIR_COLOR = (255, 0, 255)      # magenta frame-center crosshairs
CROSSHAIR_THICKNESS = 1


def _lm_visible(lm):
    return float(getattr(lm, "visibility", 1.0)) >= SKEL_VISIBILITY_MIN


def _joint_pixels(landmarks, width, height):
    """Full-frame pixel coords for all landmarks (remapped space), so the
    overlay aligns exactly regardless of the ROI crop the model saw."""
    return [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]


def _draw_skeleton(display_frame, landmarks, joints):
    if not landmarks:
        return
    for a, b in SKELETON_CONNECTIONS:
        if (a < len(joints) and b < len(joints) and
                _lm_visible(landmarks[a]) and _lm_visible(landmarks[b])):
            cv2.line(display_frame, joints[a], joints[b],
                     SKEL_LINE_COLOR, SKEL_LINE_THICKNESS)
    for idx, (lm, (px, py)) in enumerate(zip(landmarks, joints)):
        if _lm_visible(lm):
            # Body joints plus facial landmarks (indices 0..10).
            cv2.circle(display_frame, (px, py), SKEL_JOINT_RADIUS,
                       SKEL_JOINT_COLOR, -1)


def _skeleton_display_box(landmarks, width, height):
    """Extreme-bounds box over all landmarks + 15 px pad, clamped to frame.

    DISPLAY ONLY: the result must never be assigned to cached_box_w,
    kstate[2], or any PID/PersonMemory input - the tracking box remains
    the Kalman width so distance control and appearance memory are stable."""
    xs = [lm.x * width for lm in landmarks]
    ys = [lm.y * height for lm in landmarks]
    x_min = max(0, int(min(xs)) - DISPLAY_BOX_PAD_PX)
    y_min = max(0, int(min(ys)) - DISPLAY_BOX_PAD_PX)
    x_max = min(width - 1, int(max(xs)) + DISPLAY_BOX_PAD_PX)
    y_max = min(height - 1, int(max(ys)) + DISPLAY_BOX_PAD_PX)
    return x_min, y_min, x_max, y_max


def _draw_skeleton_display_box(display_frame, landmarks, width, height):
    if not landmarks:
        return
    x_min, y_min, x_max, y_max = _skeleton_display_box(
        landmarks, width, height)
    cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max),
                  DISPLAY_BOX_COLOR, DISPLAY_BOX_THICKNESS)
    area = int((x_max - x_min) * (y_max - y_min))
    ty = max(int(22 * DISPLAY_AREA_SCALE), y_min + 4)
    cv2.putText(display_frame, f"{area}",
                (x_min + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                DISPLAY_AREA_SCALE, DISPLAY_AREA_COLOR,
                DISPLAY_AREA_THICKNESS, cv2.LINE_AA)


def _draw_control_box(display_frame, aim_x, cy, box_width, height, width):
    """Legacy control box, kept pixel-identical for control-path debugging:
    aim center + Kalman width. Never reused as tracking state."""
    sx1 = max(0, aim_x - box_width // 2)
    sx2 = min(width, aim_x + box_width // 2)
    sy1 = max(0, cy - box_width // 2)
    sy2 = min(height, cy + box_width * 2)
    cv2.rectangle(display_frame, (sx1, sy1), (sx2, sy2),
                  (0, 255, 0), 2)


def _draw_center_crosshairs(display_frame, width, height):
    cv2.line(display_frame, (0, height // 2),
             (width, height // 2), CROSSHAIR_COLOR, CROSSHAIR_THICKNESS)
    cv2.line(display_frame, (width // 2, 0),
             (width // 2, height), CROSSHAIR_COLOR, CROSSHAIR_THICKNESS)


# ============================================================
# INITIALIZATION
# ============================================================

if not os.path.exists(HAND_MODEL_PATH):
    print("[INFO] Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        HAND_MODEL_PATH)

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35))

if not os.path.exists(POSE_MODEL_PATH):
    print("[INFO] Downloading pose landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        POSE_MODEL_PATH)

print("[ULTRON v1.0] Loading MediaPipe Pose Landmarker (Tasks API)...")
_ov_engine = None
if USE_OPENVINO_POSE:
    try:
        from openvino_pose_engine import OpenVINOPoseEngine
        _ov_model_dir = (
            OPENVINO_POSE_DIR_INT8
            if os.path.exists(os.path.join(OPENVINO_POSE_DIR_INT8,
                                           "pose_detector.xml"))
            else OPENVINO_POSE_DIR_FP32)
        _ov_engine = OpenVINOPoseEngine(model_dir=_ov_model_dir)
        pose_detector = _ov_engine.bind("lite")
        print(f"[ULTRON] Pose models on OpenVINO IR "
              f"({os.path.basename(_ov_model_dir)})")
    except Exception as _ov_exc:
        print(f"[WARN] OpenVINO pose engine unavailable ({_ov_exc}) - "
              "falling back to MediaPipe Tasks")
        USE_OPENVINO_POSE = False
if not USE_OPENVINO_POSE:
    pose_detector = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5))

# 2026-09-30 (Task 2A): optional full model for the acquisition window.
# pose_detector stays the lite graph and remains the default selection.
pose_full_detector = None
if USE_FULL_MODEL_ON_ACQUIRE:
    if os.path.exists(FULL_MODEL_PATH):
        try:
            pose_full_detector = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=FULL_MODEL_PATH),
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5))
            print("[ULTRON] Full pose model loaded for acquisition phase")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[WARN] Full pose model failed to load: {exc}")
    else:
        print("[WARN] pose_landmarker_full.task not found - "
              "USE_FULL_MODEL_ON_ACQUIRE is inert")

# 2026-10-04: OpenVINO runtime swap. When the engine loaded, the MediaPipe
# detectors above are replaced by OpenVINO bindings (the mediapipe full
# model above is then discarded; its creation is the small price for
# keeping the fallback path byte-compatible).
if USE_OPENVINO_POSE and _ov_engine is not None:
    try:
        pose_detector = _ov_engine.bind("lite")
        if USE_FULL_MODEL_ON_ACQUIRE:
            pose_full_detector = _ov_engine.bind("full")
            print("[ULTRON] Full pose model on OpenVINO IR (acquisition)")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[WARN] OpenVINO binding failed ({exc}) - MediaPipe stays")
        USE_OPENVINO_POSE = False

print("[ULTRON] Connecting to camera: {CAMERA_URL}")
video_stream = FreshFrameReader(CAMERA_URL)
time.sleep(1.0)


# ============================================================
# ENVIRONMENT PROFILING WARMUP
# ============================================================

print("[ULTRON] Profiling environment (3 seconds)...")
profile_mgr = ProfileManager(BASE_DIR)
_prev_probe_frame = None
_warmup_end = time.monotonic() + 3.0
while time.monotonic() < _warmup_end:
    ok, raw = video_stream.read()
    if not ok or raw is None:
        time.sleep(0.01)
        continue
    small = cv2.resize(raw, (FRAME_WIDTH, FRAME_HEIGHT),
                       interpolation=cv2.INTER_AREA)
    small = cv2.flip(small, 1)
    b = probe_brightness(small)
    m = probe_motion(small, _prev_probe_frame)
    c = probe_clutter(small)
    profile_mgr.observe_frame(b, m, c)
    _prev_probe_frame = small

if profile_mgr.is_ready():
    profile_id = profile_mgr.resolve_active_profile()
    print(f"[ULTRON] Using profile: {profile_id}")
else:
    print("[WARN] Not enough probe frames, using default profile")
    profile_id = "default"

PARAMS_PATH = profile_mgr.profile_parameter_path()
print(f"[ULTRON] Parameter file: {os.path.basename(PARAMS_PATH)}")
param_store = ParameterStore(PARAMS_PATH)


# ============================================================
# LEARNER OBJECTS
# ============================================================

motor_model = MotorResponseModel()
motor_model.load(os.path.join(BASE_DIR, "motor_model.npz"))

person_memory = PersonMemory()
search_policy = SearchPolicy()
search_policy.load(os.path.join(BASE_DIR, "search_policy.json"))

# 2026-09-29 (ULTRON Task 1): phone IMU for search yaw. Starts a daemon
# poller thread; get() returns None whenever data is stale/unavailable and
# the search falls back to SEARCH_FALLBACK_SECONDS per sweep. Camera URL
# base is reused (reader strips /video and appends /sensors.json).
phone_imu = (PhoneImuReader(CAMERA_URL, poll_hz=25)
             if USE_FULL_360_SEARCH and PhoneImuReader is not None else None)


# ============================================================
# CONTROL OBJECTS
# ============================================================

kalman = KalmanTracker2D()
leg_validator = LegValidator()
pose_stability = PoseStabilityTracker()

dist_pid = PID(DIST_KP, DIST_KI, DIST_KD, 0.0, float(MAX_FORWARD_SPEED),
               integral_limit=120.0, derivative_filter=0.60)
angle_pid = PID(ANGLE_KP, ANGLE_KI, ANGLE_KD,
                -float(PIVOT_TURN_SPEED), float(PIVOT_TURN_SPEED),
                integral_limit=200.0, derivative_filter=0.55)
motor = MotorController()

# 2026-10-16: obstacle layer objects. The guard is always constructed so
# the HUD can report its state, but it is only stepped while
# USE_OBSTACLE_GUARD. The uplink socket is bound non-blocking: a port that
# is busy or absent must never stall the tracking loop.
_ultrasonic = (UltrasonicRangeSource(timeout_s=OBSTACLE_SENSOR_TIMEOUT_S)
               if UltrasonicRangeSource is not None else None)
_vision_proximity = (VisionProximitySource(
    roi_top=VISION_OBSTACLE_ROI_TOP,
    full_fraction=VISION_OBSTACLE_FULL_FRACTION,
    far_cm=OBSTACLE_SLOW_CM) if VisionProximitySource is not None else None)
obstacle_guard = (ObstacleGuard(
    stop_cm=OBSTACLE_STOP_CM, slow_cm=OBSTACLE_SLOW_CM,
    min_scale=OBSTACLE_MIN_SCALE,
    block_confirm_frames=OBSTACLE_BLOCK_CONFIRM_FRAMES,
    clear_release_frames=OBSTACLE_CLEAR_RELEASE_FRAMES,
    dropout_scale=OBSTACLE_DROPOUT_SCALE,
    standoff_margin_cm=OBSTACLE_STANDOFF_MARGIN_CM)
    if ObstacleGuard is not None else None)
_obstacle_prev_locked = False

# ESP32 -> host uplink. This receive path did not exist on the host before
# 2026-10-16: the firmware already posted BTN_PRESS to this port and nothing
# ever read it, so the documented "embedded node may ask, host decides"
# handshake was one-way in practice. It carries R:<cm> ranges now too.
_telemetry_sock = None
try:
    _telemetry_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    _telemetry_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    _telemetry_sock.bind(("", OBSTACLE_UDP_LISTEN_PORT))
    _telemetry_sock.setblocking(False)
except OSError as _telemetry_error:
    print(f"[WARN] ESP32 uplink unavailable on "
          f"{OBSTACLE_UDP_LISTEN_PORT}: {_telemetry_error}")
    _telemetry_sock = None


def poll_obstacle_telemetry(now):
    """Drain the ESP32 uplink. Returns True if BTN_PRESS was received."""
    pressed = False
    if _telemetry_sock is None:
        return pressed
    while True:
        try:
            data, _addr = _telemetry_sock.recvfrom(64)
        except (BlockingIOError, OSError):
            return pressed
        text = data.decode("ascii", errors="ignore").strip()
        if not text:
            continue
        if _ultrasonic is not None and _ultrasonic.feed(text, now):
            continue
        if text == "BTN_PRESS":
            pressed = True
    return pressed


# ============================================================
# AUTO-TUNER SETUP
# ============================================================

POSE_CONFIDENCE_THRESHOLD = param_store.register(
    "confidence.acquire_threshold", POSE_CONFIDENCE_THRESHOLD,
    0.40, 0.75, 0.02)
POSE_MAINTAIN_THRESHOLD = param_store.register(
    "confidence.maintain_threshold", POSE_MAINTAIN_THRESHOLD,
    0.28, 0.55, 0.02)
LEG_HARD_REJECT_FLOOR = param_store.register(
    "leg.hard_reject_floor", LEG_HARD_REJECT_FLOOR, 0.08, 0.35, 0.02)
POSE_STABILITY_SCORE_FLOOR = param_store.register(
    "pose.stability_floor", POSE_STABILITY_SCORE_FLOOR, 0.20, 0.60, 0.03)

ANGLE_KP = param_store.register("pid.angle_kp", ANGLE_KP, 0.80, 3.00, 0.10)
ANGLE_KI = param_store.register("pid.angle_ki", ANGLE_KI, 0.00, 0.25, 0.02)
ANGLE_KD = param_store.register("pid.angle_kd", ANGLE_KD, 0.10, 0.80, 0.05)
DIST_KP = param_store.register("pid.dist_kp", DIST_KP, 1.00, 5.00, 0.15)
DIST_KI = param_store.register("pid.dist_ki", DIST_KI, 0.00, 0.80, 0.05)
DIST_KD = param_store.register("pid.dist_kd", DIST_KD, 0.10, 1.20, 0.05)

MOTOR_DEADBAND_PWM = param_store.register(
    "motor.deadband_pwm", MOTOR_DEADBAND_PWM, 20.0, 100.0, 4.0)
TORQUE_BOOST_MAX = param_store.register(
    "motor.torque_boost_max", TORQUE_BOOST_MAX, 1.00, 1.60, 0.03)
START_KICK_PWM = param_store.register(
    "motor.start_kick_pwm", START_KICK_PWM, 30.0, 110.0, 5.0)

FORWARD_TURN_FLOOR = param_store.register(
    "steer.forward_turn_floor", FORWARD_TURN_FLOOR, 0.20, 0.60, 0.03)
MAX_FORWARD_TURN_LIMIT = param_store.register(
    "steer.max_forward_turn_limit", MAX_FORWARD_TURN_LIMIT, 60.0, 140.0, 5.0)
PIVOT_TURN_SPEED = param_store.register(
    "steer.pivot_turn_speed", PIVOT_TURN_SPEED, 130.0, 220.0, 5.0)
HARD_TURN_ERROR_PX = param_store.register(
    "steer.hard_turn_error_px", HARD_TURN_ERROR_PX, 70.0, 160.0, 6.0)

SEARCH_EDGE_SECONDS = param_store.register(
    "search.edge_seconds", SEARCH_EDGE_SECONDS, 1.5, 4.0, 0.20)
SEARCH_CROSS_SECONDS = param_store.register(
    "search.cross_seconds", SEARCH_CROSS_SECONDS, 3.0, 8.0, 0.30)

param_store.register("lighting.gamma_strength", 1.00, 0.50, 1.50, 0.05)

monitor = PerformanceMonitor(window_seconds=12.0)
tuner = AutoTuner(param_store, monitor,
                  phase_seconds=12.0,
                  min_step_fraction=0.25,
                  improvement_epsilon=0.006,
                  start_delay_seconds=25.0)

for name, step in [
    ("lighting.gamma_strength", 0.05),
    ("motor.deadband_pwm", 4.0),
    ("motor.start_kick_pwm", 5.0),
    ("motor.torque_boost_max", 0.03),
    ("confidence.acquire_threshold", 0.02),
    ("confidence.maintain_threshold", 0.02),
    ("leg.hard_reject_floor", 0.02),
    ("pose.stability_floor", 0.03),
    ("pid.dist_kp", 0.15),
    ("pid.dist_kd", 0.05),
    ("pid.angle_kp", 0.10),
    ("pid.angle_kd", 0.05),
    ("steer.forward_turn_floor", 0.03),
    ("steer.max_forward_turn_limit", 5.0),
    ("steer.pivot_turn_speed", 5.0),
    ("steer.hard_turn_error_px", 6.0),
    ("search.edge_seconds", 0.20),
    ("search.cross_seconds", 0.30),
]:
    tuner.register_tunable(name, step)

light_tuner = LightTuner(param_store)
deadband_tuner = DeadbandTuner(param_store)

motor.deadband_pwm = param_store.get("motor.deadband_pwm")
# 2026-10-05: the learned 83-94 PWM deadband made the car overshoot the
# stop distance (creep demand inside the deadband got inflated to ~94
# PWM). Clamp to the measured-value band; the DeadbandTuner can still
# re-learn inside it.
if USE_DEADBAND_CLAMP and motor.deadband_pwm > DEADBAND_PWM_MAX:
    print(f"[ULTRON] motor.deadband_pwm {motor.deadband_pwm:.1f} > "
          f"{DEADBAND_PWM_MAX:.0f} (learned too high; measured ~52) "
          f"- clamped")
    param_store.set("motor.deadband_pwm", DEADBAND_PWM_MAX)
    motor.deadband_pwm = DEADBAND_PWM_MAX
motor.boost_max = param_store.get("motor.torque_boost_max")
motor.start_kick_pwm = param_store.get("motor.start_kick_pwm")
dist_pid.kp = param_store.get("pid.dist_kp")
dist_pid.ki = param_store.get("pid.dist_ki")
dist_pid.kd = param_store.get("pid.dist_kd")
angle_pid.kp = param_store.get("pid.angle_kp")
angle_pid.ki = param_store.get("pid.angle_ki")
angle_pid.kd = param_store.get("pid.angle_kd")
LIGHTING_GAMMA_STRENGTH = param_store.get("lighting.gamma_strength")


# ============================================================
# RUNTIME STATE
# ============================================================

smooth_pose_confidence = 0.0
smooth_leg_score = 0.0
_temporal_boost = TemporalConsistencyBoost()
_roi_margin_ctrl = AdaptiveRoiController()
_adaptive_roi_margin = None   # None = _compute_roi uses legacy ROI_MARGIN
_skip_cached_landmarks = None  # 2026-09-29: frame-skip cache
_skip_cached_world = None
_locked_frames_streak = 0
_pose_skip_active = False
# 2026-09-30 (Task 2A): full-model acquisition window state.
_pose_full_acquire_deadline = 0.0
_using_full_detector = False
last_pose_confidence = 0.0
last_leg_score = 0.0
last_fused_confidence = 0.0
last_stability = 0.0
last_anomaly = 0.0

person_locked = False
lock_grace_frames = 0

fingers_up = -1
frame_counter = 0

search_lost_frames = 0
search_lost_started_at = 0.0
search_direction = -1
search_segment_started_at = 0.0
search_segment_duration = SEARCH_EDGE_SECONDS
last_seen_target_x = TARGET_CENTER_X

cached_box_w = 0
cached_center = (TARGET_CENTER_X, FRAME_HEIGHT // 2)

last_sent_message = None
last_command_time = 0.0
previous_loop_time = time.perf_counter()
loop_fps = 0.0
inference_ms = 0.0
last_straight_pwm = 0
last_turn_pwm = 0
last_vx = 0.0
last_vw = 0.0
last_roi_active = False
last_coasting = False

_prev_person_locked = False
_reacquire_start_time = 0.0
_last_reacquire_ms = 0.0

# Motor model observation state.
_prev_vw_for_motor = 0.0
_prev_pwm_for_motor = 0
_prev_turn_for_motor = 0
_last_motor_obs_time = None

# Person memory reacquisition gating.
_person_memory_enabled_now = False

# 2026-10-02: acquisition-hardening candidate streak + corner-pivot state.
_acquire_candidate_frames = 0
_acquire_candidate_center = None
_acquire_candidate_size = 0.0
_acquire_candidate_seen_at = 0.0
_corner_pivot_frames = 0
_prev_error_for_turn = 0

# 2026-10-07: command-stream smoother state (see USE_COMMAND_SMOOTHING).
_smooth_aim_value = TARGET_CENTER_X
_smooth_straight_active = False
_smooth_straight_value = 0.0
_last_tracking_active = False

# 2026-09-29 (ULTRON Task 1): 360° search state. Names per handoff:
# search_rotation_started_yaw, search_sweep_count.
search_rotation_started_yaw = None   # yaw at segment start (None = fallback)
search_last_yaw = 0.0                # last valid IMU reading (dropout hold)
search_swept_deg = 0.0               # accumulated |yaw| this segment (wrap-safe)
search_sweep_count = 0               # completed 360° sweeps this search
search_pause_until = 0.0             # monotonic time until sweep-pause ends
search_idle_active = False           # low-power idle after all sweeps


# 2026-09-29 (ULTRON Task 1): IMU yaw sampling for the 360° search.
# The reader normalises yaw to ±180°, so per-frame shortest-path deltas
# are accumulated (raw current-start breaks across the wrap).
def _imu_search_yaw_deg():
    if phone_imu is None:
        return None
    imu_data = phone_imu.get()
    if imu_data is None:
        return None
    return float(imu_data.get("yaw"))


def reset_target_state():
    global smooth_pose_confidence, smooth_leg_score
    global person_locked, lock_grace_frames
    global _person_memory_enabled_now
    global _acquire_candidate_frames, _acquire_candidate_center
    global _acquire_candidate_size, _acquire_candidate_seen_at
    global _corner_pivot_frames
    global search_rotation_started_yaw, search_last_yaw, search_sweep_count
    global search_swept_deg
    global search_pause_until, search_idle_active
    if USE_TEMPORAL_BOOST:
        _temporal_boost.reset()
    if USE_ADAPTIVE_ROI:
        _roi_margin_ctrl.reset()
    if USE_FRAME_SKIP:
        _locked_frames_streak = 0
        _skip_cached_landmarks = None
        _skip_cached_world = None
    # ULTRON Task 1: clear search sweep state on any target reset.
    if USE_FULL_360_SEARCH:
        search_rotation_started_yaw = None
        search_last_yaw = 0.0
        search_swept_deg = 0.0
        search_sweep_count = 0
        search_pause_until = 0.0
        search_idle_active = False
    # Task 2A: never carry an acquisition window across a target reset.
    if USE_FULL_MODEL_ON_ACQUIRE:
        _pose_full_acquire_deadline = 0.0
        _using_full_detector = False
    # 2026-10-16: a lost target means the sonar cone no longer contains a
    # known person, so everything near the vehicle is an obstacle again.
    if USE_OBSTACLE_GUARD and obstacle_guard is not None:
        obstacle_guard.reset()
        obstacle_guard.clear_standoff()
    kalman.reset()
    leg_validator.reset()
    pose_stability.reset()
    dist_pid.reset()
    angle_pid.reset()
    motor.reset()
    person_memory.reset()
    smooth_pose_confidence = 0.0
    smooth_leg_score = 0.0
    person_locked = False
    lock_grace_frames = 0
    _person_memory_enabled_now = False
    _acquire_candidate_frames = 0
    _acquire_candidate_center = None
    _acquire_candidate_size = 0.0
    _acquire_candidate_seen_at = 0.0
    _corner_pivot_frames = 0
    _prev_error_for_turn = 0
    # 2026-10-07: restart the command smoothers from the rest state so a
    # reacquire never replays stale history as a slow drift.
    global _smooth_aim_value, _smooth_straight_active
    global _smooth_straight_value, _last_tracking_active
    _smooth_aim_value = TARGET_CENTER_X
    _smooth_straight_active = False
    _smooth_straight_value = 0.0
    _last_tracking_active = False


# ============================================================
# MAIN LOOP
# ============================================================

try:
    while True:
        success, raw_frame = video_stream.read()
        if not success or raw_frame is None:
            time.sleep(0.001)
            continue

        frame_counter += 1

        frame = cv2.resize(raw_frame, (FRAME_WIDTH, FRAME_HEIGHT),
                           interpolation=cv2.INTER_AREA)
        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
        enhanced_frame = enhance_for_detection(frame)
        # 2026-09-29: very dim scenes while SEARCHING — fewer pixels beat
        # amplified noise. (Only when unlocked: ROI crops index full-frame
        # coords, so locked mode keeps the full-size enhanced frame.)
        # Landmarks are normalised, so tracking coordinates are unaffected.
        if (not person_locked and
                _last_enhance_stats["mean_lum"] < FILTER_DOWNSCALE_LUM_MAX):
            enhanced_frame = cv2.resize(
                enhanced_frame, (320, 240), interpolation=cv2.INTER_AREA)

        height, width, _ = frame.shape
        inner_left = int(width * 0.35)
        inner_right = int(width * 0.65)
        outer_left = int(width * 0.20)
        outer_right = int(width * 0.80)

        # ---------------- HAND GESTURE ----------------
        if frame_counter % HAND_DETECTION_INTERVAL == 0:
            rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            gesture_results = hand_detector.detect(mp_image)
            fingers_up = -1
            if gesture_results.hand_landmarks:
                for landmarks in gesture_results.hand_landmarks:
                    fingers_up = count_fingers(landmarks)
                    for lm in landmarks:
                        cv2.circle(display_frame,
                                   (int(lm.x * width), int(lm.y * height)),
                                   3, (255, 0, 255), -1)

        # ---------------- POSE ----------------
        use_roi = (
            ROI_ENABLE and
            kalman.initialized and
            person_locked and
            search_lost_frames < 10
        )
        last_roi_active = use_roi

        # 2026-09-29: adaptive ROI margin controller (flag-off = no-op).
        if USE_ADAPTIVE_ROI and use_roi:
            _adaptive_roi_margin = _roi_margin_ctrl.update(last_stability)
        else:
            _adaptive_roi_margin = None
            _roi_margin_ctrl.reset()

        inference_start = time.perf_counter()

        if _pose_skip_active:
            # 2026-09-29: frame skip — reuse last accepted landmarks,
            # MediaPipe does not run this frame (HUD shows AI:0ms).
            pose_results = None
            landmarks_list = _skip_cached_landmarks
            world_list = _skip_cached_world
        elif use_roi:
            cx, cy = cached_center
            bx, by, bw, bh = _compute_roi(
                cx, cy, max(40, cached_box_w), width, height)
            roi = enhanced_frame[by:by + bh, bx:bx + bw]
            if USE_OPENVINO_POSE:
                # 2026-10-04: OpenVINO engine consumes the BGR crop directly.
                mp_image = roi
            else:
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                    data=roi_rgb)
            # Task 2A: heavier full model during the acquisition window.
            _detector = (pose_full_detector if USE_FULL_MODEL_ON_ACQUIRE
                         else pose_detector)
            pose_results = _detector.detect(mp_image)

            landmarks_list = None
            world_list = None
            if pose_results.pose_landmarks:
                landmarks_list = _remap_landmarks(
                    pose_results.pose_landmarks[0],
                    bx, by, bw, bh, width, height)
            if pose_results.pose_world_landmarks:
                world_list = pose_results.pose_world_landmarks[0]
        else:
            if USE_OPENVINO_POSE:
                # 2026-10-04: OpenVINO engine consumes the BGR frame directly.
                mp_image = enhanced_frame
            else:
                full_rgb = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                    data=full_rgb)
            # Task 2A: heavier full model during the acquisition window.
            _detector = (pose_full_detector if USE_FULL_MODEL_ON_ACQUIRE
                         else pose_detector)
            pose_results = _detector.detect(mp_image)

            landmarks_list = None
            world_list = None
            if pose_results.pose_landmarks:
                landmarks_list = pose_results.pose_landmarks[0]
            if pose_results.pose_world_landmarks:
                world_list = pose_results.pose_world_landmarks[0]

        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        # 2026-09-30 (Task 2A): run the full model only during the acquisition
        # window. Default exit is the FIXED FULL_MODEL_ACQUIRE_SECONDS window
        # (verified good); USE_FULL_MODEL_STABILITY_EXIT switches to the
        # stability-crossing hand-off capped by FULL_MODEL_MAX_SECONDS.
        # Set BEFORE the frame-skip cache write so skipped frames never cache
        # full-model landmarks.
        if USE_FULL_MODEL_ON_ACQUIRE and pose_full_detector is not None:
            if person_locked and _pose_full_acquire_deadline == 0.0:
                if USE_FULL_MODEL_STABILITY_EXIT:
                    _pose_full_acquire_deadline = (time.monotonic() +
                                                   FULL_MODEL_MAX_SECONDS)
                else:
                    _pose_full_acquire_deadline = (time.monotonic() +
                                                   FULL_MODEL_ACQUIRE_SECONDS)
                _using_full_detector = True
            elif not person_locked:
                _pose_full_acquire_deadline = 0.0
                _using_full_detector = False
            elif _using_full_detector:
                if USE_FULL_MODEL_STABILITY_EXIT:
                    _exit_now = (last_stability >= FULL_MODEL_STABILITY_EXIT)
                else:
                    _exit_now = False
                if _exit_now or (time.monotonic() >=
                                 _pose_full_acquire_deadline):
                    # Deadline persists: marks "window already used for this
                    # lock episode" so the open condition cannot re-fire while
                    # still locked. Only unlock re-arms it.
                    _using_full_detector = False

        # 2026-09-29: cache the latest real landmarks for frame skipping
        # (flag-off = no-op). Task 2A: full-model landmarks are valid
        # measurements, so the cache stays FRESH during the acquisition
        # window; the skip decision further below stays dormant instead.
        if (USE_FRAME_SKIP and landmarks_list is not None and
                not _pose_skip_active):
            _skip_cached_landmarks = landmarks_list
            _skip_cached_world = world_list

        # ---------------- FUSED CONFIDENCE ----------------
        target_detected = False
        coasting = False
        measured_center = None
        measured_width = None
        upper_conf = 0.0
        leg_score = 0.0
        fused_conf = 0.0

        if landmarks_list is not None:
            upper_conf = compute_upper_body_confidence(landmarks_list)
            last_pose_confidence = upper_conf

            run_validation = (
                (not person_locked) or
                (frame_counter % LEG_VALIDATE_INTERVAL == 0))
            if run_validation:
                leg_score = leg_validator.validate(
                    landmarks_list, world_list, width, height)
            else:
                leg_score = leg_validator.decay()
            last_leg_score = leg_score

            box_w_estimate = cached_box_w if cached_box_w > 0 else 60
            if len(landmarks_list) > POSE_IDX_R_SHOULDER:
                ls = landmarks_list[POSE_IDX_L_SHOULDER]
                rs = landmarks_list[POSE_IDX_R_SHOULDER]
                sw_px = abs(ls.x - rs.x) * width
                box_w_estimate = sw_px
                cx_px = (ls.x + rs.x) * 0.5 * width
                pose_stability.add(sw_px, cx_px)
                stability_score = pose_stability.score()
                last_stability = stability_score
                # 2026-10-03: pre-lock this penalty is skipped
                # (ACQUIRE_STABILITY_RELAX): motion (walking, turning) kept
                # the stability window spread and gated every fresh lock
                # below threshold — skeleton drawn, never followed. The
                # confirm-streak gate still rejects jittery false
                # candidates pre-lock; the locked path keeps ×0.4.
                if (stability_score < POSE_STABILITY_SCORE_FLOOR and
                        (person_locked or not ACQUIRE_STABILITY_RELAX)):
                    upper_conf *= 0.4
            else:
                last_stability = 0.0

            if box_w_estimate < LEG_MIN_VISIBILITY_BOX_WIDTH:
                leg_w = 0.0
            elif box_w_estimate >= LEG_FULL_WEIGHT_BOX_WIDTH:
                leg_w = 1.0
            else:
                leg_w = ((box_w_estimate - LEG_MIN_VISIBILITY_BOX_WIDTH) /
                         (LEG_FULL_WEIGHT_BOX_WIDTH -
                          LEG_MIN_VISIBILITY_BOX_WIDTH))

            if person_locked:
                # 2026-09-28: fused_conf now stays equal to upper_conf while locked.
                # A previous ×0.65 penalty for occluded legs caused false unlocks:
                # upper 0.55 × 0.65 = 0.36 < maintain 0.38 → unlock, then re-lock was
                # blocked by the full leg blend. This keeps maintain leg-free, matching
                # the acquisition/maintain design above.
                fused_conf = upper_conf
            else:
                fused_conf = upper_conf * (1.0 - leg_w + leg_w * leg_score)
                # 2026-10-03: upper-body floor for fresh locks — walking,
                # bending or cropped legs drove this blend below the
                # acquire threshold even with a strong upper body (the
                # 2026-09-28 note above fixed the same starvation for the
                # locked path only).
                if USE_ACQUIRE_LEG_FLOOR:
                    fused_conf = max(fused_conf,
                                     upper_conf * ACQUIRE_UPPER_FLOOR)
            # 2026-09-29: temporal consistency boost (flag-off = no-op).
            if USE_TEMPORAL_BOOST and (person_locked or target_detected):
                fused_conf = _temporal_boost.apply(fused_conf)
            last_fused_confidence = fused_conf

            if smooth_pose_confidence == 0.0:
                smooth_pose_confidence = upper_conf
            else:
                smooth_pose_confidence = (
                    POSE_CONFIDENCE_SMOOTHING_ALPHA * upper_conf +
                    (1.0 - POSE_CONFIDENCE_SMOOTHING_ALPHA) *
                    smooth_pose_confidence)
            if smooth_leg_score == 0.0:
                smooth_leg_score = leg_score
            else:
                smooth_leg_score = (0.55 * leg_score +
                                    0.45 * smooth_leg_score)

            def _accept_measurement():
                ls_ = landmarks_list[POSE_IDX_L_SHOULDER]
                rs_ = landmarks_list[POSE_IDX_R_SHOULDER]
                lx, ly = int(ls_.x * width), int(ls_.y * height)
                rx, ry = int(rs_.x * width), int(rs_.y * height)
                return ((lx + rx) // 2, (ly + ry) // 2), max(1, abs(lx - rx))

            if fused_conf >= POSE_CONFIDENCE_THRESHOLD:
                measured_center, measured_width = _accept_measurement()
                # 2026-10-02: acquisition hardening (additive; legacy path is
                # USE_ACQUIRE_HARDENING = False). Gates FRESH locks only —
                # person_locked is still its previous-frame value here, so an
                # already-locked track sails through untouched.
                fresh_candidate_ok = True
                if USE_ACQUIRE_HARDENING and not person_locked:
                    if (PERSON_MEMORY_ENABLE and
                            person_memory.locked_descriptor is not None and
                            # 2026-10-03: escape hatch — same policy as the
                            # maintain path below. matches() increments
                            # recent_failures on every mismatch, but lock()
                            # only runs on an ACCEPTED candidate, so a stale
                            # or wrong descriptor (bad first lock, lighting
                            # shift, followed person replaced) would reject
                            # every visible person forever: "detected a
                            # human but didn't follow". After
                            # PERSON_MEMORY_MIN_FAILURES consecutive
                            # rejections, trust the pose detector again;
                            # the accepted candidate then re-locks the
                            # descriptor to whoever is actually visible.
                            person_memory.recent_failures <
                            PERSON_MEMORY_MIN_FAILURES):
                        # Appearance gate: the candidate must look like the
                        # person we were following (HSV-hist similarity).
                        fresh_candidate_ok = person_memory.matches(
                            frame, measured_center[0], measured_center[1],
                            measured_width, measured_width * 2)
                    if fresh_candidate_ok:
                        # Stability gate: same position and size across
                        # ACQUIRE_CONFIRM_FRAMES consecutive frames.
                        now_mono = time.monotonic()
                        stale = (now_mono - _acquire_candidate_seen_at >
                                 ACQUIRE_CONFIRM_WINDOW_S)
                        # 2026-10-03: scale the jump limit with the time
                        # since the last candidate so a walking person at
                        # low fps is not reset every frame; ACQUIRE_MAX_JUMP_PX
                        # stays the floor at high fps.
                        jump_limit = float(ACQUIRE_MAX_JUMP_PX)
                        if USE_ACQUIRE_JUMP_SPEED:
                            jump_limit = max(
                                jump_limit,
                                ACQUIRE_JUMP_SPEED_PXPS *
                                max(0.0, now_mono -
                                    _acquire_candidate_seen_at))
                        jumped = (
                            _acquire_candidate_center is None or
                            abs(measured_center[0] -
                                _acquire_candidate_center[0]) >
                            jump_limit or
                            abs(measured_center[1] -
                                _acquire_candidate_center[1]) >
                            jump_limit or
                            measured_width < 0.5 * _acquire_candidate_size or
                            measured_width > 2.0 * _acquire_candidate_size)
                        if stale or jumped:
                            _acquire_candidate_frames = 1
                            _acquire_candidate_center = measured_center
                            _acquire_candidate_size = float(measured_width)
                            _acquire_candidate_seen_at = now_mono
                            fresh_candidate_ok = ACQUIRE_CONFIRM_FRAMES <= 1
                        else:
                            _acquire_candidate_frames += 1
                            _acquire_candidate_seen_at = now_mono
                            fresh_candidate_ok = (
                                _acquire_candidate_frames >=
                                ACQUIRE_CONFIRM_FRAMES)
                    else:
                        _acquire_candidate_frames = 0
                        _acquire_candidate_center = None
                if fresh_candidate_ok:
                    person_locked = True
                    lock_grace_frames = 0
                    target_detected = True
                    cached_center = measured_center
                    cached_box_w = measured_width
                else:
                    # Candidate rejected — keep coasting on the Kalman
                    # prediction; leave lock_grace_frames alone.
                    target_detected = False

                # Appearance lock + reacquisition reporting. 2026-10-02:
                # gated on fresh_candidate_ok so a rejected candidate never
                # overwrites the remembered appearance (that was the false-
                # lock loop: lock onto poster -> reject the real person).
                if fresh_candidate_ok and not _person_memory_enabled_now:
                    person_memory.lock(frame, measured_center[0],
                                       measured_center[1],
                                       measured_width, measured_width * 2)
                    # Task 2A: a fresh lock opens the full-model window.
                    if USE_FULL_MODEL_ON_ACQUIRE and pose_full_detector:
                        if USE_FULL_MODEL_STABILITY_EXIT:
                            _pose_full_acquire_deadline = (
                                time.monotonic() + FULL_MODEL_MAX_SECONDS)
                        else:
                            _pose_full_acquire_deadline = (
                                time.monotonic() + FULL_MODEL_ACQUIRE_SECONDS)
                        _using_full_detector = True
                    _person_memory_enabled_now = True
                    # If we just reacquired, tell the search policy.
                    search_policy.observe_reacquired(
                        measured_center[0] - TARGET_CENTER_X)
                elif fresh_candidate_ok:
                    if (person_memory.recent_failures >=
                            PERSON_MEMORY_MIN_FAILURES):
                        # 2026-10-03: the escape hatch just reopened the
                        # gate, so re-lock (not blend) — lock() overwrites
                        # the stale descriptor with the person actually
                        # being followed and zeroes recent_failures,
                        # re-arming the appearance gate. The crop is the
                        # same, so the update() below stays a no-op blend.
                        person_memory.lock(frame, measured_center[0],
                                           measured_center[1],
                                           measured_width,
                                           measured_width * 2)
                    person_memory.update(frame, measured_center[0],
                                         measured_center[1],
                                         measured_width, measured_width * 2)

            elif person_locked and fused_conf >= POSE_MAINTAIN_THRESHOLD:
                # Reacquisition check with memory
                ok_meas, ok_w = _accept_measurement()
                accept = True
                if PERSON_MEMORY_ENABLE and person_memory.recent_failures < \
                        PERSON_MEMORY_MIN_FAILURES:
                    accept = person_memory.matches(
                        frame, ok_meas[0], ok_meas[1],
                        ok_w, ok_w * 2)
                if accept:
                    lock_grace_frames = 0
                    measured_center, measured_width = ok_meas, ok_w
                    target_detected = True
                    cached_center = measured_center
                    cached_box_w = measured_width
                    person_memory.update(
                        frame, measured_center[0], measured_center[1],
                        measured_width, measured_width * 2)
                else:
                    # Wrong appearance — reject this acquisition.
                    lock_grace_frames += 1
                    target_detected = False
                    coasting = lock_grace_frames < LOCK_GRACE_FRAMES
            elif person_locked and lock_grace_frames < LOCK_GRACE_FRAMES:
                lock_grace_frames += 1
                target_detected = False
                coasting = True
            else:
                person_locked = False
                lock_grace_frames = 0
                target_detected = False
                _acquire_candidate_frames = 0
                _acquire_candidate_center = None
        else:
            smooth_pose_confidence *= 0.85
            smooth_leg_score = leg_validator.decay()
            last_pose_confidence = 0.0
            last_leg_score = smooth_leg_score
            last_fused_confidence = 0.0
            if person_locked and lock_grace_frames < LOCK_GRACE_FRAMES:
                lock_grace_frames += 1
                coasting = True
            else:
                person_locked = False
                lock_grace_frames = 0

        # 2026-09-29: record accepted measurement positions for the
        # temporal consistency boost (flag-off = no-op).
        if USE_TEMPORAL_BOOST and measured_center is not None:
            _temporal_boost.add(measured_center[0], measured_center[1])
        last_coasting = coasting

        # 2026-09-29: consecutive locked-frame streak for pose skipping
        # (flag-off = no-op).
        if USE_FRAME_SKIP:
            if person_locked and not coasting:
                _locked_frames_streak += 1
            else:
                _locked_frames_streak = 0
            # Task 2A: no frame skipping during the full-model acquisition
            # window — acquire phase must run every frame, not reuse caches.
            _pose_skip_active = (
                not _using_full_detector and
                _locked_frames_streak >= FRAME_SKIP_MIN_LOCK_FRAMES and
                _locked_frames_streak % FRAME_SKIP_EVERY == 0)
        else:
            _pose_skip_active = False

        # ---------------- KALMAN ----------------
        now = time.perf_counter()
        loop_delta = now - previous_loop_time
        previous_loop_time = now
        kalman.set_dt(loop_delta)

        if target_detected:
            # 2026-09-29: on skip frames predict-only — updating with the
            # stale cached measurement would collapse Kalman covariance.
            if USE_FRAME_SKIP and _pose_skip_active:
                kalman.predict()
            else:
                kalman.update((float(measured_center[0]),
                               float(measured_center[1]),
                               float(measured_width)))
        else:
            kalman.predict()

        kstate = kalman.state()
        vx = float(kstate[3])
        vw = float(kstate[5])

        # Motor response observation (using previous cycle's command).
        if _last_motor_obs_time is not None and loop_delta > 0.005:
            motor_model.observe(
                _prev_pwm_for_motor,
                _prev_turn_for_motor,
                _prev_vw_for_motor,
                vw,
                loop_delta)
            last_anomaly = motor_model.anomaly(
                _prev_pwm_for_motor,
                _prev_turn_for_motor,
                _prev_vw_for_motor,
                vw,
                loop_delta)
        _prev_vw_for_motor = vw
        _last_motor_obs_time = now

        last_vx, last_vw = vx, vw

        # ---------------- STATE MANAGEMENT ----------------
        tracking_active = target_detected or coasting
        if not tracking_active:
            search_lost_frames += 1
            if search_lost_started_at == 0.0:
                search_lost_started_at = time.monotonic()
                # Tell search policy we lost the person.
                search_policy.observe_loss(
                    last_seen_target_x - TARGET_CENTER_X, vx)
        else:
            search_lost_frames = 0
            search_lost_started_at = 0.0
            search_segment_started_at = 0.0
            search_segment_duration = SEARCH_EDGE_SECONDS
            # ULTRON Task 1: reacquired mid-rotation -> clear sweep state.
            if USE_FULL_360_SEARCH:
                search_rotation_started_yaw = None
                search_last_yaw = 0.0
                search_swept_deg = 0.0
                search_sweep_count = 0
                search_pause_until = 0.0
                search_idle_active = False

        # ---------------- OBSTACLE / TELEMETRY UPLINK ----------------
        # 2026-10-16: drain the ESP32 uplink and evaluate the reactive guard
        # once per frame. `now` is the loop's perf_counter clock and is
        # passed to both the feed and the read so staleness is measured on
        # one clock only.
        if poll_obstacle_telemetry(now):
            print("[UGV] Mode-button request received from ESP32.")
        obstacle_output = None
        if USE_OBSTACLE_GUARD and obstacle_guard is not None:
            _obstacle_reading = None
            if USE_ULTRASONIC_OBSTACLE and _ultrasonic is not None:
                _obstacle_reading = _ultrasonic.read(now)
            if (_obstacle_reading is None and USE_VISION_OBSTACLE and
                    _vision_proximity is not None):
                _obstacle_reading = _vision_proximity.measure(frame, now)
            if (person_locked and not _obstacle_prev_locked and
                    _obstacle_reading is not None):
                # Lock-instand: the cone is pointing at the person being
                # followed, so that return defines "this is the person" and
                # is excluded from the obstacle thresholds.
                obstacle_guard.set_standoff(_obstacle_reading.distance_cm)
            if not person_locked:
                obstacle_guard.clear_standoff()
            obstacle_output = obstacle_guard.step(_obstacle_reading, now)
        _obstacle_prev_locked = person_locked

        # ---------------- CONTROL ----------------
        desired_message = "STOP"
        command_text = "SEARCHING - BRAKING"
        hud_color = (0, 0, 255)
        straight_pwm = 0
        turn_pwm = 0
        straight_demand = 0.0
        error_pixels = 0
        box_width = 0

        if fingers_up >= 3:
            command_text = "PALM - BRAKING"
            search_lost_frames = 0
            search_lost_started_at = 0.0
            search_segment_started_at = 0.0
            search_segment_duration = SEARCH_EDGE_SECONDS
            reset_target_state()

        elif tracking_active:
            pred_x, pred_y, pred_w = kalman.predict_ahead(
                TURN_LOOKAHEAD_SECONDS)
            if target_detected:
                blend = float(np.clip(smooth_pose_confidence, 0.5, 0.9))
                aim_x = int(measured_center[0] * blend +
                            pred_x * (1.0 - blend))
            else:
                aim_x = int(pred_x)
            aim_x = int(np.clip(aim_x + CENTER_OFFSET_X, 0, width - 1))
            last_seen_target_x = aim_x

            if aim_x < TARGET_CENTER_X - CENTER_DEADBAND:
                search_direction = -1
            elif aim_x > TARGET_CENTER_X + CENTER_DEADBAND:
                search_direction = 1

            box_width = int(np.clip(kstate[2], FAR_BOX_WIDTH,
                                    STOP_BOX_WIDTH * 3))
            error_pixels = aim_x - TARGET_CENTER_X
            if abs(error_pixels) <= CENTER_DEADBAND:
                aim_x = TARGET_CENTER_X
                error_pixels = 0

            dist_error = float(STOP_BOX_WIDTH - box_width)
            person_walking_away = vw < PERSON_AWAY_VW_THRESHOLD

            if dist_error > 0:
                distance_speed = int(np.interp(
                    box_width,
                    [FAR_BOX_WIDTH, SLOW_BOX_WIDTH,
                     max(SLOW_BOX_WIDTH + 1, STOP_BOX_WIDTH - 8),
                     STOP_BOX_WIDTH],
                    [MAX_FORWARD_SPEED, SLOW_FORWARD_SPEED,
                     MIN_CREEP_SPEED, MIN_CREEP_SPEED]))
                pid_speed = dist_pid.update(dist_error, now)
                straight_demand = max(pid_speed,
                                      float(MIN_CREEP_SPEED * 0.7))
                straight_demand = min(straight_demand,
                                      float(distance_speed))
                if dist_error > 25 and straight_demand < MIN_FORWARD_SPEED:
                    straight_demand = float(MIN_FORWARD_SPEED)
            else:
                if person_walking_away:
                    straight_demand = float(MIN_CREEP_SPEED)
                else:
                    straight_demand = 0.0
                dist_pid.reset()

            at_stop_distance = box_width >= STOP_BOX_WIDTH

            # 2026-10-02: corner hard-pivot bookkeeping. The pivot itself is
            # a branch of the turn-demand chain below; engage above
            # PIVOT_CORNER_ERROR_PX, release below 70% of it (hysteresis).
            _corner_pivot_ready = False
            _corner_braking = False
            if USE_CORNER_PIVOT:
                if (abs(error_pixels) > PIVOT_CORNER_ERROR_PX and
                        not at_stop_distance):
                    _corner_pivot_frames += 1
                elif abs(error_pixels) <= PIVOT_CORNER_ERROR_PX * 0.7:
                    _corner_pivot_frames = 0
                _corner_pivot_ready = (
                    _corner_pivot_frames >= PIVOT_CORNER_CONFIRM_FRAMES and
                    not at_stop_distance)
                if _corner_pivot_ready and abs(motor.prev_straight) > 0.5:
                    # Still rolling: brake first. The firmware pivots only
                    # when baseSpeed == 0 and the slewed forward output
                    # needs a few frames to reach zero.
                    _corner_braking = True

            if error_pixels == 0:
                angle_pid.reset()
                turn_demand = 0.0
            elif _corner_braking:
                turn_demand = 0.0
                straight_demand = 0.0
                angle_pid.reset()
            elif _corner_pivot_ready:
                # Large angle error away from stop distance: stop-and-pivot,
                # the same manoeuvre the stop-distance branch uses.
                turn_demand = float(np.sign(error_pixels) * PIVOT_TURN_SPEED)
                straight_demand = 0.0
                angle_pid.reset()
                # 2026-10-05b: send the firmware its minimum pivot PWM so
                # its own proportional profile (145..160 by image error)
                # and pulse duty (40/130ms) do the damping. 185 clamps to
                # 160 and flattens that profile into a constant.
                if USE_FIRMWARE_PIVOT_MAP:
                    turn_demand = math.copysign(
                        FIRMWARE_PIVOT_MIN_PWM, error_pixels)
            elif at_stop_distance and not person_walking_away:
                # 2026-10-05: small residual angle up close used to flip
                # the bang-bang pivot direction every frame (overshoot
                # wobble). The soft-engage arm below creeps and steers
                # differentially instead - DISABLED by default after the
                # 2026-10-05b field test (creep overcame yaw: the car
                # pushed toward the person instead of pivoting). The
                # firmware's pulsed proportional pivot handles small
                # angles natively; keep this arm for revert only.
                if (USE_PIVOT_SOFT_ENGAGE and
                        abs(error_pixels) < PIVOT_SOFT_ENGAGE_PX):
                    turn_demand = angle_pid.update(error_pixels, now)
                    if abs(error_pixels) > CENTER_DEADBAND * 2:
                        min_turn = min(MAX_FORWARD_TURN_LIMIT,
                                       abs(error_pixels) * 0.95)
                        if abs(turn_demand) < min_turn:
                            turn_demand = math.copysign(min_turn,
                                                        error_pixels)
                    if USE_TURN_SOFT_LANDING:
                        landing = float(np.clip(
                            (abs(error_pixels) - CENTER_DEADBAND) /
                            max(1.0, TURN_SOFT_LANDING_FULL_ERR_PX -
                                CENTER_DEADBAND), 0.0, 1.0))
                        turn_demand *= max(TURN_SOFT_LANDING_MIN_KEEP,
                                           landing)
                    straight_demand = float(MIN_CREEP_SPEED)
                else:
                    turn_demand = float(np.sign(error_pixels) *
                                        PIVOT_TURN_SPEED)
                    straight_demand = 0.0
                    # 2026-10-05b: hand the firmware its own gentle pivot
                    # profile (it maps |imageError| 23..240 -> 145..160 PWM
                    # and pulses 40/130ms once turnLimit is 145).
                    if USE_FIRMWARE_PIVOT_MAP:
                        turn_demand = math.copysign(
                            FIRMWARE_PIVOT_MIN_PWM, error_pixels)
                _prev_error_for_turn = error_pixels
            else:
                turn_demand = angle_pid.update(error_pixels, now)
                if abs(error_pixels) > CENTER_DEADBAND * 2:
                    min_turn = min(MAX_FORWARD_TURN_LIMIT,
                                   abs(error_pixels) * 0.95)
                    if abs(turn_demand) < min_turn:
                        turn_demand = math.copysign(min_turn, error_pixels)
                if abs(error_pixels) > HARD_TURN_ERROR_PX:
                    turn_demand *= HARD_TURN_BOOST
                # 2026-10-05: soft landing — as the error shrinks toward the
                # deadband, cut the turn PWM early so chassis momentum does
                # not carry the car past the person (the overshoot-then-
                # recorrect wobble). |vx| alone cannot tell a walking person
                # from the car's own yaw sweeping the frame, so self-induced
                # motion is removed using last cycle's turn output before
                # the walking relax is applied. Turn authority is never
                # pulled below TURN_SOFT_LANDING_MIN_KEEP so the final
                # approach can still close into the deadband.
                if USE_TURN_SOFT_LANDING:
                    landing = float(np.clip(
                        (abs(error_pixels) - CENTER_DEADBAND) /
                        max(1.0, TURN_SOFT_LANDING_FULL_ERR_PX -
                            CENTER_DEADBAND), 0.0, 1.0))
                    self_turn = min(
                        1.0, abs(motor.prev_turn) /
                        TURN_SOFT_LANDING_SELF_TURN_REF)
                    external_vx = abs(vx) * (1.0 - self_turn)
                    relax = float(np.clip(
                        external_vx / TURN_SOFT_LANDING_WALKER_VX,
                        0.0, 1.0))
                    keep = max(TURN_SOFT_LANDING_MIN_KEEP, landing)
                    turn_demand *= (1.0 - relax) * keep + relax
                    # Overshoot detector: error flipped sign between
                    # frames while still large last frame -> the car just
                    # crossed the person; land immediately and let the
                    # (reset) PID re-engage from the new side.
                    if (_prev_error_for_turn * error_pixels < 0 and
                            abs(_prev_error_for_turn) > CENTER_DEADBAND * 2):
                        turn_demand *= 0.25
                        angle_pid.reset()
                err_ratio = min(1.0, abs(error_pixels) /
                                float(PIVOT_ERROR_PIXELS))
                forward_scaler = max(FORWARD_TURN_FLOOR,
                                     1.0 - 0.55 * err_ratio)
                straight_demand *= forward_scaler
                turn_demand = float(np.clip(turn_demand,
                                            -MAX_FORWARD_TURN_LIMIT,
                                            MAX_FORWARD_TURN_LIMIT))
                _prev_error_for_turn = error_pixels

            # ---------------- Motor feed-forward assist ----------------
            if MOTOR_FF_ENABLE and straight_demand > 20:
                # Predict what forward PWM the model says is needed.
                vw_target = max(0.0, (STOP_BOX_WIDTH - box_width) * 1.5)
                ff_pwm = None
                # Try a coarse scan around the demand.
                base = int(straight_demand)
                for delta in (0, 10, -10, 20, -20):
                    probe_pwm = max(0, base + delta)
                    pred, n = motor_model.predict(
                        probe_pwm, int(turn_demand), vw)
                    if pred is not None and pred > 0:
                        ff_pwm = probe_pwm
                        break
                if ff_pwm is not None:
                    straight_demand = (
                        (1.0 - MOTOR_FF_WEIGHT) * straight_demand +
                        MOTOR_FF_WEIGHT * ff_pwm)

            straight_pwm, turn_pwm = motor.compute(
                straight_demand=straight_demand,
                turn_demand=turn_demand,
                now=now,
                velocity_w=vw,
                angle_error=error_pixels)

            # 2026-10-16: reactive obstacle guard. Scales FORWARD drive and
            # can zero it; in-place rotation is never touched, because the
            # 360 search is a pivot and freezing it would strand the
            # vehicle. Applied here, before the smoothers and before the
            # commanded value is recorded for the motor model, so the value
            # that reaches the plant, the learners and the wire is one
            # value. MIN_CREEP_SPEED is the floor: a PWM too low to turn
            # the gearbox is not "slower", it is a stall the deadband logic
            # then fights.
            if USE_OBSTACLE_GUARD and obstacle_output is not None:
                straight_pwm = scale_forward_pwm(
                    straight_pwm, obstacle_output,
                    min_running_pwm=MIN_CREEP_SPEED)

            # 2026-10-07: command-stream smoothing (USE_COMMAND_SMOOTHING /
            # USE_STRAIGHT_PWM_SMOOTHING). The firmware owns the closed-loop
            # steering and its own slew limiter; these only remove the noise
            # and step edges from the streams themselves. PID gains, min-turn
            # floors, HARD_TURN_BOOST, MotorController slew/deadband, the
            # 145/160 pivot map and the 22 px deadbands are all untouched.
            if USE_COMMAND_SMOOTHING:
                if not coasting:
                    # Normal tracking: pass the aim through untouched. This
                    # loop is already the follower, the firmware PID owns
                    # the closed loop, and every px of lag here would slow
                    # centreing. Frames right after a hold/search handoff
                    # land here too, so the firmware's pivot profile always
                    # sees the true angle.
                    _smooth_aim_value = float(aim_x)
                else:
                    # Coasting (target briefly lost, car still rolling):
                    # slew toward the last commanded aim so the firmware's
                    # PID input is a ramp, not steps. AIM_SLEW_PER_PACKET
                    # mirrors the firmware's own +-10/packet correction
                    # step in its input domain, so its slew limiter idles;
                    # near centre the PID is idle, so move faster.
                    step = AIM_SLEW_PER_PACKET
                    if (abs(_smooth_aim_value - TARGET_CENTER_X) <=
                            CENTER_DEADBAND):
                        step *= AIM_SLEW_STILL_FACTOR
                    delta = aim_x - _smooth_aim_value
                    if abs(delta) <= step:
                        _smooth_aim_value = float(aim_x)
                    else:
                        _smooth_aim_value += math.copysign(step, delta)
                smoothed_aim_x = int(round(_smooth_aim_value))
            else:
                smoothed_aim_x = aim_x
            if USE_STRAIGHT_PWM_SMOOTHING:
                if straight_pwm == 0:
                    # Zero crossings snap: stop/brake/pivot-engage timing is
                    # identical to the pre-smoothing behaviour.
                    _smooth_straight_value = 0.0
                elif (not _smooth_straight_active or
                        _smooth_straight_value == 0.0):
                    # Rising edge from rest snaps to the raw demand, then
                    # the low-pass takes over.
                    _smooth_straight_value = float(straight_pwm)
                    _smooth_straight_active = True
                else:
                    alpha = 1.0 - math.exp(-loop_delta /
                                           STRAIGHT_PWM_SMOOTH_TAU_S)
                    _smooth_straight_value += (
                        (straight_pwm - _smooth_straight_value) * alpha)
                smoothed_straight_pwm = int(round(_smooth_straight_value))
            else:
                _smooth_straight_active = False
                smoothed_straight_pwm = straight_pwm

            # Remember what we sent for next-cycle learning.
            _prev_pwm_for_motor = straight_pwm
            _prev_turn_for_motor = turn_pwm

            desired_message = (f"{smoothed_straight_pwm}:"
                               f"{abs(turn_pwm)}:{smoothed_aim_x}")
            command_text = (f"TRK dx{error_pixels:+d} "
                            f"PWM {straight_pwm}/{abs(turn_pwm)} "
                            f"T{motor.last_torque_factor:.2f} "
                            f"A{last_anomaly:.2f}")
            hud_color = (0, 255, 0) if straight_pwm else (0, 255, 255)

            # Kalman/control geometry stays authoritative for motors and
            # memory; the skeleton-derived magenta box (HUD section) is
            # display-only.
            _draw_control_box(display_frame, aim_x, int(kstate[1]),
                              box_width, height, width)
            cv2.circle(display_frame, (int(pred_x), int(pred_y)),
                       4, (0, 140, 255), -1)
            cv2.circle(display_frame, (aim_x, int(kstate[1])),
                       5, (0, 255, 0), -1)

        else:
            lost_duration = (time.monotonic() - search_lost_started_at
                             if search_lost_started_at > 0.0 else 0.0)
            if (lost_duration < SEARCH_HOLD_SECONDS or
                    search_lost_frames < SEARCH_START_AFTER_FRAMES):
                remaining = max(0.0, SEARCH_HOLD_SECONDS - lost_duration)
                command_text = (f"TARGET LOST - HOLD {remaining:.1f}s")
            elif USE_FULL_360_SEARCH:
                # 2026-09-29 (ULTRON Task 1): full 360° rotational search.
                # Pivots in place via SEARCH:L / SEARCH:R, measures progress
                # with relative IMU yaw (per-segment reset), reverses after a
                # 1 s pause, and stops into a low-power idle after two full
                # sweeps. Any key press in idle resumes tracking. Legacy
                # edge/cross sweep below still handles USE_FULL_360_SEARCH=False.
                search_now = time.monotonic()
                if search_segment_started_at == 0.0:
                    search_segment_started_at = search_now
                    search_segment_duration = SEARCH_FALLBACK_SECONDS
                    search_rotation_started_yaw = None
                    if phone_imu is not None:
                        phone_imu.reset_yaw()
                        search_rotation_started_yaw = _imu_search_yaw_deg()
                        search_last_yaw = (search_rotation_started_yaw
                                           if search_rotation_started_yaw
                                           is not None else 0.0)
                        search_swept_deg = 0.0
                    # Ask the learned search policy first (same as legacy).
                    policy_dir = search_policy.suggest_direction(
                        last_seen_target_x - TARGET_CENTER_X, vx)
                    if policy_dir is not None:
                        search_direction = policy_dir
                    elif vx < -5.0:
                        search_direction = -1
                    elif vx > 5.0:
                        search_direction = 1
                    elif last_seen_target_x < TARGET_CENTER_X:
                        search_direction = -1
                    elif last_seen_target_x > TARGET_CENTER_X:
                        search_direction = 1

                if search_rotation_started_yaw is None:
                    # No IMU (unavailable/stale/None): fixed-duration sweep.
                    sweep_elapsed = search_now - search_segment_started_at
                    sweep_fraction = sweep_elapsed / SEARCH_FALLBACK_SECONDS
                else:
                    # Accumulate per-frame shortest-path deltas: robust
                    # across the ±180° wrap (a fixed-anchor abs(current -
                    # start) collapses there). Dropouts add nothing.
                    _imu_now = _imu_search_yaw_deg()
                    if _imu_now is not None:
                        search_swept_deg += (
                            (_imu_now - search_last_yaw + 180.0) % 360.0
                            - 180.0)
                        search_last_yaw = _imu_now
                    sweep_fraction = (abs(search_swept_deg) /
                                      SEARCH_FULL_ROTATION_DEG)

                if sweep_fraction >= 1.0:
                    search_sweep_count += 1
                    if search_sweep_count >= SEARCH_MAX_SWEEPS:
                        # 720° done, nothing found: stop + low-power idle.
                        search_idle_active = True
                        print("[ULTRON] Search idle: two full sweeps, "
                              "motors stopped. Press any key to resume.")
                    else:
                        search_direction *= -1
                        search_pause_until = (search_now +
                                              SEARCH_PAUSE_SECONDS)
                    search_segment_started_at = 0.0
                    search_segment_duration = SEARCH_FALLBACK_SECONDS
                elif search_pause_until > 0.0:
                    if search_now >= search_pause_until:
                        search_pause_until = 0.0
                        search_segment_started_at = 0.0
                        search_rotation_started_yaw = None
                        if phone_imu is not None:
                            phone_imu.reset_yaw()
                            search_rotation_started_yaw = _imu_search_yaw_deg()
                            search_last_yaw = (search_rotation_started_yaw
                                               if search_rotation_started_yaw
                                               is not None else 0.0)
                            search_swept_deg = 0.0
                        command_text = "SEARCH 360 RESUMING"
                    else:
                        command_text = (f"SEARCH 360 PAUSE "
                                        f"{search_pause_until - search_now:.1f}s")
                else:
                    turn_side = ("LEFT" if search_direction < 0
                                 else "RIGHT")
                    desired_message = ("SEARCH:L" if search_direction < 0
                                       else "SEARCH:R")
                    deg_span = sweep_fraction * SEARCH_FULL_ROTATION_DEG
                    command_text = (f"SEARCH360 {turn_side} "
                                    f"{deg_span:.0f}/"
                                    f"{SEARCH_FULL_ROTATION_DEG:.0f}deg "
                                    f"S{search_sweep_count + 1}/"
                                    f"{SEARCH_MAX_SWEEPS}")
                    hud_color = (0, 165, 255)

            else:
                # 2026-10-07: a hold -> search handoff means we are truly
                # lost. Re-seed the aim smoother from frame centre so the
                # first post-search TRACK command slews from a neutral aim
                # instead of dragging across the whole frame.
                _smooth_aim_value = TARGET_CENTER_X
                search_now = time.monotonic()
                if search_segment_started_at == 0.0:
                    search_segment_started_at = search_now
                    search_segment_duration = SEARCH_EDGE_SECONDS
                    # Ask the learned search policy first.
                    policy_dir = search_policy.suggest_direction(
                        last_seen_target_x - TARGET_CENTER_X, vx)
                    if policy_dir is not None:
                        search_direction = policy_dir
                    elif vx < -5.0:
                        search_direction = -1
                    elif vx > 5.0:
                        search_direction = 1
                    elif last_seen_target_x < TARGET_CENTER_X:
                        search_direction = -1
                    elif last_seen_target_x > TARGET_CENTER_X:
                        search_direction = 1

                if (search_now - search_segment_started_at >=
                        search_segment_duration):
                    search_direction *= -1
                    search_segment_started_at = search_now
                    search_segment_duration = SEARCH_CROSS_SECONDS

                turn_side = "LEFT" if search_direction < 0 else "RIGHT"
                elapsed = search_now - search_segment_started_at
                desired_message = ("SEARCH:L" if search_direction < 0
                                   else "SEARCH:R")
                command_text = (f"SEARCHING {turn_side} "
                                f"{elapsed:.1f}/"
                                f"{search_segment_duration:.1f}s")
                hud_color = (0, 165, 255)
            if USE_FULL_360_SEARCH:
                if search_idle_active:
                    desired_message = "STOP"
                    command_text = ("ULTRON IDLE - PRESS ANY KEY TO RESUME")
                    hud_color = (255, 0, 255)
                if not tracking_active:
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and search_idle_active:
                        search_idle_active = False
                        search_sweep_count = 0
                        search_segment_started_at = 0.0
                        search_rotation_started_yaw = None
                        search_last_yaw = 0.0
                        search_swept_deg = 0.0
                        search_pause_until = 0.0
                        print("[ULTRON] Search resumed.")
            _prev_pwm_for_motor = 0
            _prev_turn_for_motor = 0

        # 2026-10-07: smoother handoff bookkeeping. Rising edge into the
        # tracking path snaps both streams (no replay of search history);
        # falling edge back into search re-seeds the aim smoother.
        if tracking_active and not _last_tracking_active:
            _smooth_aim_value = TARGET_CENTER_X
            _smooth_straight_active = False
            _smooth_straight_value = 0.0
        if not tracking_active:
            _smooth_aim_value = TARGET_CENTER_X
        _last_tracking_active = tracking_active

        # ---------------- COMMAND DISPATCH ----------------
        current_time = time.monotonic()
        # 2026-10-16: a confirmed obstacle latch stops the vehicle outright
        # and says so, rather than creeping toward it at the ramp floor.
        if (USE_OBSTACLE_GUARD and obstacle_output is not None and
                obstacle_output.blocked):
            desired_message = "STOP"
            straight_pwm = 0
            command_text = (f"OBSTACLE "
                            f"{obstacle_output.distance_cm:.0f}cm - BLOCKED")
            hud_color = (0, 0, 255)
        if (desired_message != last_sent_message or
                current_time - last_command_time >=
                COMMAND_KEEPALIVE_SECONDS):
            send_command(desired_message)
            last_sent_message = desired_message
            last_command_time = current_time

        last_straight_pwm = straight_pwm
        last_turn_pwm = turn_pwm

        if loop_delta > 0:
            instant_fps = 1.0 / loop_delta
            loop_fps = (0.90 * loop_fps + 0.10 * instant_fps
                        if loop_fps > 0 else instant_fps)

        # ---------------- AUTO-TUNER FEEDBACK ----------------
        brightness = float(np.mean(
            cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2GRAY)))

        lock_just_broke = (_prev_person_locked and not person_locked)
        if lock_just_broke:
            _reacquire_start_time = time.monotonic()
        if person_locked and _reacquire_start_time > 0.0:
            _last_reacquire_ms = (time.monotonic() -
                                  _reacquire_start_time) * 1000.0
            _reacquire_start_time = 0.0
        _prev_person_locked = person_locked

        stalled = (
            target_detected and
            straight_pwm > 15 and
            abs(vw) < 6.0 and
            straight_demand > 15
        )

        light_tuner.update(brightness, target_detected)
        deadband_tuner.update(abs(straight_pwm), moved=not stalled)

        monitor.update({
            "detected": bool(target_detected),
            "center_err": (error_pixels if target_detected else None),
            "stop_err": (box_width - STOP_BOX_WIDTH
                         if target_detected else None),
            "lock_broken": bool(lock_just_broke),
            "stalled": bool(stalled),
            "reacquired_ms": (_last_reacquire_ms
                              if _last_reacquire_ms > 0.0 else None),
        })
        if _last_reacquire_ms > 0.0:
            _last_reacquire_ms = 0.0

        now_t = time.monotonic()
        if person_locked and not coasting and fingers_up < 3:
            tuner.update(now_t)
        light_tuner.tune()
        deadband_tuner.tune()

        # ---- Push tunables into live objects ----
        POSE_CONFIDENCE_THRESHOLD = param_store.get("confidence.acquire_threshold")
        POSE_MAINTAIN_THRESHOLD = param_store.get("confidence.maintain_threshold")
        LEG_HARD_REJECT_FLOOR = param_store.get("leg.hard_reject_floor")
        POSE_STABILITY_SCORE_FLOOR = param_store.get("pose.stability_floor")

        DIST_KP = param_store.get("pid.dist_kp")
        DIST_KI = param_store.get("pid.dist_ki")
        DIST_KD = param_store.get("pid.dist_kd")
        ANGLE_KP = param_store.get("pid.angle_kp")
        ANGLE_KI = param_store.get("pid.angle_ki")
        ANGLE_KD = param_store.get("pid.angle_kd")

        FORWARD_TURN_FLOOR = param_store.get("steer.forward_turn_floor")
        MAX_FORWARD_TURN_LIMIT = param_store.get("steer.max_forward_turn_limit")
        PIVOT_TURN_SPEED = param_store.get("steer.pivot_turn_speed")
        HARD_TURN_ERROR_PX = param_store.get("steer.hard_turn_error_px")
        SEARCH_EDGE_SECONDS = param_store.get("search.edge_seconds")
        SEARCH_CROSS_SECONDS = param_store.get("search.cross_seconds")

        motor.deadband_pwm = param_store.get("motor.deadband_pwm")
        # 2026-10-05: keep the learned deadband inside the measured band.
        if USE_DEADBAND_CLAMP and motor.deadband_pwm > DEADBAND_PWM_MAX:
            motor.deadband_pwm = DEADBAND_PWM_MAX
        motor.boost_max = param_store.get("motor.torque_boost_max")
        motor.start_kick_pwm = param_store.get("motor.start_kick_pwm")

        dist_pid.kp = DIST_KP
        dist_pid.ki = DIST_KI
        dist_pid.kd = DIST_KD
        angle_pid.kp = ANGLE_KP
        angle_pid.ki = ANGLE_KI
        angle_pid.kd = ANGLE_KD

        LIGHTING_GAMMA_STRENGTH = param_store.get("lighting.gamma_strength")

        if frame_counter % 300 == 0:
            param_store.save()

        # ---------------- HUD ----------------
        cv2.putText(display_frame, f"CMD: {command_text}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, hud_color, 2, cv2.LINE_AA)

        # 2026-10-03: acquisition diagnostics — only while a person is
        # visible but not yet locked, so the search-HUD thinning stays
        # intact. u/f = upper/fused confidence, st = pose stability,
        # lg = leg score, mem = appearance-gate failures, strk =
        # confirm-streak frames. If the car will not follow a visible
        # skeleton, this line shows which gate is blocking.
        if landmarks_list is not None and not person_locked:
            cv2.putText(display_frame,
                        (f"ACQ u{last_pose_confidence:.2f} "
                         f"f{last_fused_confidence:.2f} "
                         f"st{last_stability:.2f} lg{last_leg_score:.2f} "
                         f"mem{person_memory.recent_failures} "
                         f"strk{_acquire_candidate_frames}"),
                        (10, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 160, 60), 1, cv2.LINE_AA)

        cv2.putText(
            display_frame,
            f"{ULTRON_VERSION}  "
            f"AI:{inference_ms:.0f}ms FPS:{loop_fps:.1f} "
            f"{'F' if _using_full_detector else 'L'} "
            f"MODE:{_last_enhance_stats['mode']} "
            f"ROI:{'Y' if last_roi_active else 'N'} "
            f"LK:{'Y' if person_locked else 'N'} "
            f"UP:{smooth_pose_confidence:.2f} "
            f"LEG:{last_leg_score:.2f} "
            f"FUS:{last_fused_confidence:.2f} "
            f"S:{last_stability:.2f}",
            (10, 46), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(
            display_frame,
            f"PWM:{last_straight_pwm}/{abs(last_turn_pwm)} "
            f"ANOM:{last_anomaly:.2f} "
            f"PID:{os.path.basename(PARAMS_PATH)[:20]} "
            f"STOP@{STOP_BOX_WIDTH}px [M]cal "
            + (obstacle_guard.last_output.hud()
               if (USE_OBSTACLE_GUARD and obstacle_guard is not None)
               else "OBS:off"),
            (10, 66), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (255, 255, 0), 1, cv2.LINE_AA)

        cv2.putText(
            display_frame,
            tuner.status_text(),
            (10, 86), cv2.FONT_HERSHEY_SIMPLEX,
            0.38, (200, 200, 100), 1, cv2.LINE_AA)

        # ---------------- SKELETON-BOUNDED VISUALIZER (display-only) ------
        # Green skeleton + red joint dots + magenta extreme-bounds box with
        # area readout. Uses remapped full-frame landmarks for exact
        # alignment; draws nothing when no landmarks are available.
        if landmarks_list is not None:
            _joints = _joint_pixels(landmarks_list, width, height)
            _draw_skeleton(display_frame, landmarks_list, _joints)
            _draw_skeleton_display_box(display_frame, landmarks_list,
                                       width, height)

        # Guide lines only while tracking: during SEARCH/HOLD the full-height
        # yellow/gray/orange band collapsed into one cluttered strip. The
        # search view keeps the magenta crosshairs (drawn below) as the sole
        # center reference.
        if tracking_active:
            cv2.line(display_frame, (TARGET_CENTER_X, 0),
                     (TARGET_CENTER_X, height), (0, 255, 255), 1)
            for x in (inner_left, inner_right):
                cv2.line(display_frame, (x, 0), (x, height),
                         (150, 150, 150), 1)
            for x in (outer_left, outer_right):
                cv2.line(display_frame, (x, 0), (x, height),
                         (0, 165, 255), 2)
        # Magenta center crosshairs drawn last so they stay visible where
        # they coincide with the yellow control line (x = 240).
        _draw_center_crosshairs(display_frame, width, height)

        if SHOW_WINDOW:
            cv2.imshow("ULTRON — Autonomous Human Follower",
                       display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                if not target_detected:
                    print("[WARN] Cannot calibrate: no person detected.")
                else:
                    STOP_BOX_WIDTH = max(MIN_STOP_BOX_WIDTH,
                                         int(kalman.state()[2]))
                    save_stop_box_width(STOP_BOX_WIDTH)
                    send_command("STOP")

except KeyboardInterrupt:
    pass
finally:
    print("[ULTRON] Stopping vehicle...")
    send_command("STOP")
    param_store.save()
    motor_model.save(os.path.join(BASE_DIR, "motor_model.npz"))
    search_policy.save(os.path.join(BASE_DIR, "search_policy.json"))
    print("[TUNER] Final parameter state:")
    print(param_store.summary())
    video_stream.release()
    sock.close()
    cv2.destroyAllWindows()
