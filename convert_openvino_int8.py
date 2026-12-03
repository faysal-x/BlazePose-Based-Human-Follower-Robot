#!/usr/bin/env python3
"""
One-off: INT8 (post-training) quantization of the OpenVINO BlazePose IRs
with NNCF (OpenVINO backend, no torch needed).

Calibration data is generated from pose.jpg (real person) + synthetic
background frames, preprocessed exactly like the engine does:
  detector : 224x224 centered letterbox, float [-1, 1]
  landmark : 256x256 rotated ROI crop, float [0, 1]

Outputs: ov_models_int8/pose_detector_int8.{xml,bin}
         ov_models_int8/pose_landmarks_lite_int8.{xml,bin}
         ov_models_int8/pose_landmarks_full_int8.{xml,bin}

Run: menv/bin/python convert_openvino_int8.py
"""
import os

import cv2
import numpy as np

import openvino as ov
import nncf

import openvino_pose_engine as eng

OUT = "ov_models_int8"


def det_calibration_frames(n=32):
    """224x224 [-1,1] tensors: real person at scales/flips + backgrounds."""
    base = cv2.resize(cv2.imread("pose.jpg"), (480, 360))
    frames = [base]
    for scale in (0.5, 0.75, 1.0):
        for flip in (False, True):
            f = cv2.resize(base, None, fx=scale, fy=scale) if scale != 1.0 else base.copy()
            f = cv2.copyMakeBorder(f, 0, max(0, 360 - f.shape[0]),
                                   0, max(0, 480 - f.shape[1]),
                                   cv2.BORDER_CONSTANT, value=(18, 34, 52))[:360, :480]
            if flip:
                f = cv2.flip(f, 1)
            frames.append(f)
    while len(frames) < n // 2:
        frames.append(frames[len(frames) % len(frames)])
    while len(frames) < n:
        f = np.full((360, 480, 3), (18, 34, 52), np.uint8)
        cv2.rectangle(f, (120, 100), (360, 330), (40, 90, 160), -1)
        frames.append(f)
    tensors = []
    for f in frames[:n]:
        t, _ = eng.OpenVINOPoseEngine._letterbox224(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        tensors.append(t)
    return tensors


def lm_calibration_frames(n=32):
    """256x256 [0,1] ROI crops produced by the engine's own detector+ROI."""
    engine = eng.OpenVINOPoseEngine()
    base = cv2.resize(cv2.imread("pose.jpg"), (480, 360))
    frames = [base]
    for scale in (0.5, 0.75):
        f = cv2.resize(base, None, fx=scale, fy=scale)
        f = cv2.copyMakeBorder(f, 0, max(0, 360 - f.shape[0]),
                               0, max(0, 480 - f.shape[1]),
                               cv2.BORDER_CONSTANT, value=(18, 34, 52))[:360, :480]
        frames.append(f)
    while len(frames) < n:
        frames.append(frames[len(frames) % len(frames)])
    tensors = []
    for f in frames[:n]:
        res = engine.detect(f, model="lite")
        if not res.pose_landmarks:
            continue
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        h, w = f.shape[:2]
        det_in, letterbox = eng.OpenVINOPoseEngine._letterbox224(rgb)
        out = engine.det({engine.det.input(0): det_in})
        boxes, kpts, scores = eng.decode_detections(
            out[engine.det.output(0)], out[engine.det.output(1)], letterbox)
        if boxes.shape[0] == 0:
            continue
        pb, ps, pi = eng.weighted_nms(boxes, scores)
        rect = eng.detection_to_roi(kpts[int(pi[0])], w, h)
        patch, _ = eng.crop_roi(rgb, rect, w, h)
        tensors.append((patch.astype(np.float32) / 255.0)[None])
    return tensors


def quantize(name, xml, cal_tensors):
    core = ov.Core()
    model = core.read_model(xml)
    dataset = nncf.Dataset(cal_tensors)
    q = nncf.quantize(model, dataset, subset_size=len(cal_tensors))
    os.makedirs(OUT, exist_ok=True)
    out_xml = os.path.join(OUT, f"{name}_int8.xml")
    ov.save_model(q, out_xml)
    print(f"[int8] saved {out_xml}")


def main():
    person = cv2.resize(cv2.imread("pose.jpg"), (480, 360))
    assert person is not None, "pose.jpg missing"

    det_cal = det_calibration_frames()
    quantize("pose_detector", "ov_models/pose_detector.xml", det_cal)

    lm_cal = lm_calibration_frames()
    print(f"[int8] landmark calibration frames: {len(lm_cal)}")
    quantize("pose_landmarks_lite", "ov_models/pose_landmarks_lite.xml", lm_cal)
    quantize("pose_landmarks_full", "ov_models/pose_landmarks_full.xml", lm_cal)


if __name__ == "__main__":
    main()
