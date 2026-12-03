#!/usr/bin/env python3
"""
Parity + regression tests: OpenVINO BlazePose engine vs MediaPipe Tasks.

Validates that openvino_pose_engine.OpenVINOPoseEngine reproduces the
MediaPipe PoseLandmarker (image mode) results on the same frames closely
enough for the ULTRON tracker (whose gates operate at 100+ px scale):

  - lite model: presence + landmark positions + world landmarks
  - full model: presence + landmark positions
  - blank frame: both runtimes agree "no person"
  - stage timings sane (numpy decode must not dominate)

Run: menv/bin/python test_openvino_parity.py
"""
import importlib
import math
import os
import sys

import cv2
import numpy as np

import openvino_pose_engine as eng

TEST_IMAGE = "pose.jpg"
RUNTIME_W, RUNTIME_H = 480, 360  # runtime camera resolution

PX_MEDIAN_MAX = 4.0   # pixels (480x360 frame)
PX_MAX_MAX = 12.0     # pixels
WORLD_MEDIAN_MAX = 0.15  # meters

_failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        _failures.append(name)


def _mp_landmarker(model_task):
    mp = importlib.import_module("mediapipe")
    mp_python = importlib.import_module("mediapipe.tasks.python")
    vision = mp_python.vision
    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_task),
            num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)), mp, mp_python


def _mp_detect(det, frame_bgr, mp, mp_python):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return det.detect(img)


def _pixel_errors(gt_lm, my_lm, w, h):
    return np.array([
        math.hypot((a.x - b.x) * w, (a.y - b.y) * h)
        for a, b in zip(gt_lm, my_lm)])


def main():
    if not os.path.exists(TEST_IMAGE):
        print(f"SKIP: {TEST_IMAGE} missing (download test asset first)")
        return 1

    frame = cv2.resize(cv2.imread(TEST_IMAGE), (RUNTIME_W, RUNTIME_H))
    h, w = frame.shape[:2]
    blank = np.zeros((RUNTIME_H, RUNTIME_W, 3), np.uint8)
    blank[...] = (18, 34, 52)

    lite_task, mp, mp_python = _mp_landmarker("pose_landmarker.task")
    engine = eng.OpenVINOPoseEngine()

    # --- lite model, real person --------------------------------------------
    gt = _mp_detect(lite_task, frame, mp, mp_python)
    mine = engine.detect(frame)
    check("lite: both detect a person",
          bool(gt.pose_landmarks) and bool(mine.pose_landmarks))
    if gt.pose_landmarks and mine.pose_landmarks:
        errs = _pixel_errors(gt.pose_landmarks[0], mine.pose_landmarks[0], w, h)
        check("lite: landmark parity (median)",
              np.median(errs) <= PX_MEDIAN_MAX, f"{np.median(errs):.2f}px")
        check("lite: landmark parity (max)",
              errs.max() <= PX_MAX_MAX, f"{errs.max():.2f}px")
        # visibility sanity: strong landmarks visible in both
        gt_vis = [l.visibility for l in gt.pose_landmarks[0][:12]]
        my_vis = [l.visibility for l in mine.pose_landmarks[0][:12]]
        check("lite: visibility close",
              np.mean(np.abs(np.array(gt_vis) - np.array(my_vis))) < 0.25,
              f"mean|dv|={np.mean(np.abs(np.array(gt_vis) - np.array(my_vis))):.3f}")
        # 2026-10-05: presence regression — the engine once omitted the
        # presence attribute entirely, so every tracker gate
        # (getattr(lm, "presence", 0.0) < threshold) hard-zeroed the
        # confidence: "detects perfectly but never follows". The attr must
        # exist and track MediaPipe's on a clearly visible person.
        gt_pres = np.array(
            [float(l.presence) for l in gt.pose_landmarks[0][:12]])
        my_pres = np.array(
            [float(l.presence) for l in mine.pose_landmarks[0][:12]])
        check("lite: presence attribute exists and is high",
              my_pres.min() > 0.5,
              f"min={my_pres.min():.3f}")
        check("lite: presence close to MediaPipe",
              np.mean(np.abs(gt_pres - my_pres)) < 0.25,
              f"mean|dp|={np.mean(np.abs(gt_pres - my_pres)):.3f}")
        if gt.pose_world_landmarks and mine.pose_world_landmarks:
            gw = gt.pose_world_landmarks[0]
            mw = mine.pose_world_landmarks[0]
            werr = np.array([math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
                             for a, b in zip(gw, mw)])
            check("lite: world landmarks (median)",
                  np.median(werr) <= WORLD_MEDIAN_MAX,
                  f"{np.median(werr):.4f} m")

    # --- lite model, blank frame --------------------------------------------
    gt_b = _mp_detect(lite_task, blank, mp, mp_python)
    mine_b = engine.detect(blank)
    check("lite: blank frame — both report no person",
          not gt_b.pose_landmarks and not mine_b.pose_landmarks)

    # --- full model ----------------------------------------------------------
    gt_f = gt
    if engine.full_available:
        full_task, _, _ = _mp_landmarker("pose_landmarker_full.task")
        gt_f = _mp_detect(full_task, frame, mp, mp_python)
        mine_f = engine.detect(frame, model="full")
        check("full: both detect a person",
              bool(gt_f.pose_landmarks) and bool(mine_f.pose_landmarks))
        if gt_f.pose_landmarks and mine_f.pose_landmarks:
            errs_f = _pixel_errors(gt_f.pose_landmarks[0],
                                   mine_f.pose_landmarks[0], w, h)
            check("full: landmark parity (median)",
                  np.median(errs_f) <= PX_MEDIAN_MAX,
                  f"{np.median(errs_f):.2f}px")
            check("full: landmark parity (max)",
                  errs_f.max() <= PX_MAX_MAX, f"{errs_f.max():.2f}px")

    # --- timings: decode must stay small vs inference ------------------------
    t = engine.last_timings
    check("timings: numpy decode < 25% of inference",
          (t["det_decode_ms"] + t["lm_decode_ms"])
          < 0.25 * (t["det_infer_ms"] + t["lm_infer_ms"] + 1e-6),
          f"decode={t['det_decode_ms'] + t['lm_decode_ms']:.2f}ms")

    # --- INT8 models (optional, looser thresholds) ----------------------------
    if os.path.exists("ov_models_int8/pose_detector.xml"):
        engine8 = eng.OpenVINOPoseEngine(model_dir="ov_models_int8")
        mine8 = engine8.detect(frame)
        check("int8 lite: both detect a person",
              bool(mine8.pose_landmarks))
        if mine8.pose_landmarks and gt.pose_landmarks:
            errs8 = _pixel_errors(gt.pose_landmarks[0],
                                  mine8.pose_landmarks[0], w, h)
            check("int8 lite: landmark parity (median)",
                  np.median(errs8) <= 7.0, f"{np.median(errs8):.2f}px")
            check("int8 lite: landmark parity (max)",
                  errs8.max() <= 20.0, f"{errs8.max():.2f}px")
        mine8_b = engine8.detect(blank)
        check("int8 lite: blank frame — no person",
              not mine8_b.pose_landmarks)
        if engine8.full_available:
            mine8f = engine8.detect(frame, model="full")
            gt_ref = gt_f if gt_f.pose_landmarks else gt
            if mine8f.pose_landmarks and gt_ref.pose_landmarks:
                errs8f = _pixel_errors(gt_ref.pose_landmarks[0],
                                       mine8f.pose_landmarks[0], w, h)
                check("int8 full: landmark parity (median)",
                      np.median(errs8f) <= PX_MEDIAN_MAX,
                      f"{np.median(errs8f):.2f}px")

    # --- results structure mimics mp Tasks (tracker interface) ---------------
    check("interface: pose_landmarks[0] has 33 points",
          len(mine.pose_landmarks[0]) == 33)
    lm0 = mine.pose_landmarks[0][0]
    check("interface: landmark attrs x/y/z/visibility",
          all(hasattr(lm0, a) for a in ("x", "y", "z", "visibility")))

    # --- bind() adapter (tracker's _detector selection path) -----------------
    h = engine.bind("lite")
    hb = h.detect(frame)
    check("bind: lite handle detects like engine.detect",
          bool(hb.pose_landmarks) and
          abs(hb.pose_landmarks[0][0].x - mine.pose_landmarks[0][0].x) < 1e-6)
    hfull = engine.bind("full")
    hfb = hfull.detect(frame)
    check("bind: full handle detects",
          bool(hfb.pose_landmarks))

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s): {', '.join(_failures)}")
        return 1
    print("ALL PARITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
