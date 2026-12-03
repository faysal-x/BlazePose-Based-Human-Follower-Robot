#!/usr/bin/env python3
"""2026-10-05: why does OpenVINO 'detect but never follow'?

Runs the SAME frame through MediaPipe/TFLite and through the OpenVINO
engine (FP32 + INT8 if present) and pushes each result through the real
gate math (compute_upper_body_confidence, LegValidator, PoseStabilityTracker,
fused-conf blend + ACQUIRE_UPPER_FLOOR) with the tracker's thresholds.
No camera: uses pose.jpg (MediaPipe's own test asset, 480x360).

Camera-free; run:  PYTHONPATH="." menv/bin/python acquire_lock_diagnostics.py
"""
import math
import sys

import cv2
import numpy as np

import mediapipe as mp
mp_python = __import__("importlib").import_module("mediapipe.tasks.python")
vision = mp_python.vision

# ---- extract the real tracker math without executing the whole file ----
import ast
src = open("human_tracker.py").read()
tree = ast.parse(src)
want = {"compute_upper_body_confidence", "_lm_conf", "_angle_3pt"}
lines = src.splitlines(keepends=True)
segments = []
for node in tree.body:
    if isinstance(node, (ast.FunctionDef,)) and node.name in want:
        segments.append("".join(lines[node.lineno - 1:node.end_lineno]))
gate_src = "".join(segments)

CONSTS = {
    "POSE_IDX_NOSE": 0, "POSE_IDX_L_SHOULDER": 11, "POSE_IDX_R_SHOULDER": 12,
    "POSE_IDX_L_HIP": 23, "POSE_IDX_R_HIP": 24,
    "POSE_IDX_L_KNEE": 25, "POSE_IDX_R_KNEE": 26,
    "POSE_IDX_L_ANKLE": 27, "POSE_IDX_R_ANKLE": 28,
    "POSE_IDX_L_FOOT": 31, "POSE_IDX_R_FOOT": 32,
    "POSE_MIN_KEY_VISIBILITY": 0.55, "POSE_MIN_KEY_PRESENCE": 0.50,
    "POSE_TORSO_RATIO_MIN": 0.35, "POSE_TORSO_RATIO_MAX": 2.50,
    "POSE_BAD_GEOMETRY_DAMPING": 0.35,
    "LEG_MIN_KEY_VISIBILITY": 0.62, "LEG_MIN_KEY_PRESENCE": 0.55,
    "LEG_KNEE_DEVIATION_MAX": 55.0, "LEG_SYMMETRY_MAX_ASYMMETRY": 0.30,
    "LEG_TORSO_RATIO_MIN": 0.40, "LEG_TORSO_RATIO_MAX": 0.95,
    "LEG_KNEE_MIDWAY_MAX_OFFSET": 0.30,
    "LEG_FOOT_RATIO_MIN": 0.06, "LEG_FOOT_RATIO_MAX": 0.28,
    "LEG_FOOT_RATIO_IDEAL": 0.17, "LEG_HARD_REJECT_FLOOR": 0.18,
    "LEG_VALIDATE_DECAY": 0.985,
    "POSE_STABILITY_WINDOW": 12, "POSE_STABILITY_MIN_SAMPLES": 5,
    "POSE_STABILITY_WIDTH_MAX_CV": 0.55, "POSE_STABILITY_CENTER_MAX_PX": 55.0,
    "POSE_STABILITY_SCORE_FLOOR": 0.35,
}
import collections
ns = dict(CONSTS, np=np, math=math, collections=collections)
exec(compile(gate_src, "<gates>", "exec"), ns)  # noqa: S102 - offline diag

compute_upper = ns["compute_upper_body_confidence"]
LegValidator = type("LegValidator", (), {})
# LegValidator + PoseStabilityTracker are class defs; grab them by walking again
seg_classes = []
for node in tree.body:
    if isinstance(node, ast.ClassDef) and node.name in ("LegValidator",
                                                        "PoseStabilityTracker"):
        seg_classes.append("".join(lines[node.lineno - 1:node.end_lineno]))
exec(compile("".join(seg_classes), "<gates>", "exec"), ns)
LegValidator = ns["LegValidator"]
PoseStabilityTracker = ns["PoseStabilityTracker"]

THRESH = 0.52
UPPER_FLOOR = 0.85

frame = cv2.imread("pose.jpg")
assert frame is not None, "pose.jpg missing"
frame = cv2.resize(frame, (480, 360))
h, w = frame.shape[:2]


class Stub:
    """MediaPipe-compatible landmark stub for the OV engine path."""
    def __init__(self, lm):
        self.x, self.y, self.z = lm.x, lm.y, lm.z
        self.visibility = getattr(lm, "visibility", 0.0)
        self.presence = getattr(lm, "presence", 0.0)


def gates(name, lms, world):
    upper = compute_upper(lms)
    leg = LegValidator().validate(lms, world, w, h)
    st = PoseStabilityTracker()
    if len(lms) > 12:
        ls, rs = lms[11], lms[12]
        st.add(abs(ls.x - rs.x) * w, (ls.x + rs.x) * 0.5 * w)
        st.add(abs(ls.x - rs.x) * w * 1.02, (ls.x + rs.x) * 0.5 * w)
    stab = st.score()
    leg_w = 1.0 if w >= 80 else 0.0
    fused = upper * (1.0 - leg_w + leg_w * leg)
    fused_floor = max(fused, upper * UPPER_FLOOR)
    ok = fused_floor >= THRESH
    print(f"{name:>26}: upper={upper:.3f} leg={leg:.3f} stab={stab:.2f} "
          f"fused={fused:.3f} floor={fused_floor:.3f} "
          f"=> {'LOCK' if ok else 'BLOCKED'}")
    return upper, leg, ok


def run_tflite():
    det = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path="pose_landmarker.task"),
            num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.pose_landmarks:
        print("TFLite: no pose"); return
    gates("TFLite (mediapipe)", r.pose_landmarks[0],
          r.pose_world_landmarks[0] if r.pose_world_landmarks else None)
    # what presence looks like from the real Tasks API
    p = [round(float(getattr(l, "presence", -1)), 3)
         for l in r.pose_landmarks[0][:6]]
    v = [round(float(l.visibility), 3) for l in r.pose_landmarks[0][:6]]
    print(f"{'':>26}  presence[:6]={p}  visibility[:6]={v}")


def run_ov(model_dir):
    from openvino_pose_engine import OpenVINOPoseEngine
    eng = OpenVINOPoseEngine(model_dir=model_dir)
    r = eng.detect(frame)
    if not r.pose_landmarks:
        print(f"{model_dir}: no pose"); return
    lms = [Stub(l) for l in r.pose_landmarks[0]]
    world = r.pose_world_landmarks[0] if r.pose_world_landmarks else None
    gates(f"OpenVINO ({model_dir})", lms, world)
    raw = r.pose_landmarks[0][11]
    print(f"{'':>26}  presence attr = {getattr(raw, 'presence', '<MISSING>')}"
          f"  visibility={getattr(raw, 'visibility', -1):.3f}")


run_tflite()
run_ov("ov_models")          # FP32
try:
    run_ov("ov_models_int8")  # INT8 (active set)
except Exception as exc:
    print(f"ov_models_int8: {exc}")
