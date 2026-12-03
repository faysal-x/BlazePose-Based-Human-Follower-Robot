#!/usr/bin/env python3
"""
ULTRON pipeline benchmark — measures what the HUD's `AI:xx ms` reports.

Runs the exact runtime models (pose_landmarker.task = lite,
pose_landmarker_full.task = acquisition full) at the runtime resolution
(480x360) through the same mediapipe Tasks API used by
human_tracker.py — on this machine's CPU (the laptop that
runs the robot). Camera-unreachable-safe: no stream needed.

2026-10-04: added a runtime-representative section that benchmarks the
OpenVINO engine (openvino_pose_engine.py) on a REAL person frame
(pose.jpg) next to the mediapipe baseline on the SAME frame, so the
TFLite-vs-OpenVINO comparison is end-to-end apples-to-apples.

Run: menv/bin/python bench_pose_latency.py
"""
import importlib
import os
import statistics
import time

import cv2
import numpy as np

import mediapipe as mp
mp_python = importlib.import_module("mediapipe.tasks.python")
vision = importlib.import_module("mediapipe.tasks.python.vision")


def make_frame(w=480, h=360):
    """Synthetic but textured frame (detector does real work, not a blank)."""
    x = np.linspace(0, 255, w, dtype=np.float32)
    frame = np.tile(x, (h, 1)).astype(np.uint8)
    frame = cv2.merge([frame, 255 - frame, (frame // 2 + 60).astype(np.uint8)])
    cv2.rectangle(frame, (160, 90), (320, 330), (40, 90, 160), -1)
    cv2.circle(frame, (240, 70), 32, (200, 170, 150), -1)
    noise = np.random.default_rng(7).integers(0, 28, (h, w, 1), dtype=np.uint8)
    return cv2.add(frame, np.repeat(noise, 3, axis=2))


def bench(model_path, reps, warmup=5):
    det = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5))
    rgb = cv2.cvtColor(make_frame(), cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    for _ in range(warmup):
        det.detect(img)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        det.detect(img)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def bench_convert(reps=60):
    frame = make_frame()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def report(name, samples):
    print(f"{name:28s} median {statistics.median(samples):6.1f} ms   "
          f"mean {statistics.fmean(samples):6.1f} ms   "
          f"min {min(samples):6.1f}  max {max(samples):6.1f}  "
          f"(n={len(samples)})")
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Original section: synthetic frame through mediapipe Tasks (baseline)
# ---------------------------------------------------------------------------
print(f"CPU benchmark @ 480x360, runtime venv (mediapipe "
      f"{getattr(mp, '__version__', '?')})")
lite = report("lite (tracking model)", bench("pose_landmarker.task", 40))
full = report("full (acquisition model)", bench("pose_landmarker_full.task", 25))
conv = report("BGR->RGB convert", bench_convert())

fps = 1000.0 / lite
print()
print(f"implied tracking-loop AI budget: lite ≈ {lite:.0f} ms  "
      f"(~{fps:.1f} FPS ceiling from pose alone)")
print(f"acquisition window cost: full ≈ {full:.0f} ms  "
      f"({full / lite:.2f}x lite) for ~1 s after each fresh lock")
print(f"HUD AI:xx ms ≈ detect + convert ≈ "
      f"{lite + conv:.0f} ms (lite) / {full + conv:.0f} ms (full)")


# ---------------------------------------------------------------------------
# 2026-10-04: runtime-representative TFLite vs OpenVINO on a real person
# ---------------------------------------------------------------------------
def bench_mp_on_frame(det, frame_bgr, reps, warmup=5):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    for _ in range(warmup):
        det.detect(img)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det.detect(img)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def main_runtime_representative():
    if not os.path.exists("pose.jpg"):
        print("\n[bench] pose.jpg missing — skipping runtime-representative "
              "TFLite-vs-OpenVINO section")
        return
    person = cv2.resize(cv2.imread("pose.jpg"), (480, 360))
    if person is None:
        print("\n[bench] pose.jpg unreadable — skipping section")
        return

    print("\n=== runtime-representative: REAL person frame @ 480x360, "
          "end-to-end incl. BGR->RGB + decode ===")

    mp_lite = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path="pose_landmarker.task"),
            num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
    mp_full = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path="pose_landmarker_full.task"),
            num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
    tflite_lite = report("TFLite lite end-to-end",
                         bench_mp_on_frame(mp_lite, person, 40))
    tflite_full = report("TFLite full end-to-end",
                         bench_mp_on_frame(mp_full, person, 25))

    try:
        from openvino_pose_engine import OpenVINOPoseEngine
    except ImportError:
        print("[bench] openvino_pose_engine unavailable — skipping OpenVINO rows")
        return
    if not os.path.exists("ov_models/pose_detector.xml"):
        print("[bench] ov_models/ IRs missing — skipping OpenVINO rows")
        return

    engine = OpenVINOPoseEngine()

    def bench_ov(model, reps, warmup=5):
        for _ in range(warmup):
            engine.detect(person, model=model)
        samples = []
        for _ in range(reps):
            t0 = time.perf_counter()
            engine.detect(person, model=model)
            samples.append((time.perf_counter() - t0) * 1000.0)
        return samples

    ov_lite = report("OpenVINO lite end-to-end", bench_ov("lite", 40))
    ov_full = report("OpenVINO full end-to-end", bench_ov("full", 25))

    ov_int8_lite = ov_int8_full = None
    if os.path.exists("ov_models_int8/pose_detector.xml"):
        try:
            engine8 = OpenVINOPoseEngine(model_dir="ov_models_int8")

            def bench_ov8(model, reps, warmup=5):
                for _ in range(warmup):
                    engine8.detect(person, model=model)
                samples = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    engine8.detect(person, model=model)
                    samples.append((time.perf_counter() - t0) * 1000.0)
                return samples

            ov_int8_lite = report("OpenVINO INT8 lite end-to-end",
                                  bench_ov8("lite", 40))
            ov_int8_full = report("OpenVINO INT8 full end-to-end",
                                  bench_ov8("full", 25))
        except Exception as exc:
            print(f"[bench] INT8 models failed to load: {exc}")

    t = engine.last_timings
    print(f"  OV stage breakdown (last frame): prep {t['prep_ms']:.1f} + "
          f"det {t['det_infer_ms']:.1f} + det_decode {t['det_decode_ms']:.1f} + "
          f"lm {t['lm_infer_ms']:.1f} + lm_decode {t['lm_decode_ms']:.1f} ms")

    print()
    print(f"tracking speedup  (lite):  TFLite {tflite_lite:6.1f} ms vs "
          f"OpenVINO {ov_lite:6.1f} ms  ->  {tflite_lite / ov_lite:.2f}x")
    print(f"acquisition speedup (full): TFLite {tflite_full:6.1f} ms vs "
          f"OpenVINO {ov_full:6.1f} ms  ->  {tflite_full / ov_full:.2f}x")
    if ov_int8_lite:
        print(f"INT8 tracking speedup  (lite):  ->  {tflite_lite / ov_int8_lite:.2f}x "
              f"({ov_int8_lite:.1f} ms)")
        print(f"INT8 acquisition speedup (full): ->  {tflite_full / ov_int8_full:.2f}x "
              f"({ov_int8_full:.1f} ms)")
    print(f"implied tracking-loop ceiling: TFLite ~{1000.0 / tflite_lite:.1f} FPS, "
          f"OpenVINO ~{1000.0 / ov_lite:.1f} FPS"
          + (f", INT8 ~{1000.0 / ov_int8_lite:.1f} FPS" if ov_int8_lite else ""))


main_runtime_representative()
