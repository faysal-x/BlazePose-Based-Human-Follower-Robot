#!/usr/bin/env python3
"""
OpenVINO BlazePose engine for ULTRON (benchmark / parity phase).

Re-implements the MediaPipe PoseLandmarker *image-mode* pipeline
(detector every frame -> ROI -> landmark model) on OpenVINO IR models:

    ov_models/pose_detector.xml         (from pose_landmarker*.task -> pose_detector.tflite)
    ov_models/pose_landmarks_lite.xml   (from pose_landmarker.task)
    ov_models/pose_landmarks_full.xml   (from pose_landmarker_full.task)

All constants are taken verbatim from MediaPipe's public graphs and
calculators (google-ai-edge/mediapipe @ master):

  pose_detection_cpu.pbtxt
    - input 224x224, keep aspect ratio letterbox, float range [-1, 1]
    - anchors: num_layers 5, min_scale 0.1484375, max_scale 0.75,
      input 224, offsets 0.5, strides [8,16,32,32,32], aspect 1.0,
      fixed_anchor_size -> anchor w=h=1.0, 2254 boxes
    - decode: num_coords 12, keypoint_offset 4, 4 keypoints,
      reverse_output_order, linear box size (no exp), scales 224.0,
      sigmoid score, clip 100, min_score 0.5
    - NMS: IoU 0.3, WEIGHTED
  pose_detection_to_roi.pbtxt
    - AlignmentPointsRectsCalculator: center = kpt0 (mid hip),
      size = 2*|kpt1-kpt0|, rotation = 90deg - atan2(-(dy), dx)
    - RectTransformationCalculator: scale 1.25 / 1.25, square_long
  pose_landmark_by_roi_cpu.pbtxt
    - ROI crop 256x256, keep aspect ratio letterbox, float range [0, 1]

The `.detect(frame_bgr)` return object mimics the MediaPipe Tasks result
(.pose_landmarks / .pose_world_landmarks lists of 33-point lists) so the
tracker call sites can swap runtimes without touching downstream logic.

Camera-free: never opens a device. `python openvino_pose_engine.py` runs
a self-test on pose.jpg.
"""
import math
import time

import cv2
import numpy as np

try:
    import openvino as ov
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "openvino is not installed in this environment "
        "(menv/bin/pip install openvino)") from exc

# ----------------------------------------------------------------------------
# Detector constants (pose_detection_cpu.pbtxt)
# ----------------------------------------------------------------------------
DET_INPUT = 224
DET_MIN_SCALE = 0.1484375
DET_MAX_SCALE = 0.75
DET_STRIDES = [8, 16, 32, 32, 32]
DET_NUM_BOXES = 2254
DET_XY_SCALE = 224.0
DET_SCORE_THRESH = 0.5
DET_SCORE_CLIP = 100.0
DET_NMS_IOU = 0.3

# Landmark model constants (pose_landmark_by_roi_cpu.pbtxt)
LM_INPUT = 256

_LM_IMAGE_IDX = 0   # [1,195] hypothesis: 39 pts x (x, y, z, visibility, presence)
_LM_WORLD_IDX = 4   # [1,117] hypothesis: 39 pts x (x, y, z) meters
_LM_PRESENCE_IDX = 1  # [1,1]


def normalize_radians(angle):
    return angle - 2 * math.pi * math.floor((angle - (-math.pi)) / (2 * math.pi))


# ----------------------------------------------------------------------------
# SSD anchors (SsdAnchorsCalculator::GenerateAnchors, fixed_anchor_size=true)
# ----------------------------------------------------------------------------
def generate_pose_anchors():
    """Return (2254, 4) float32 array of (y_center, x_center, h, w) anchors."""
    scales = [DET_MIN_SCALE + (DET_MAX_SCALE - DET_MIN_SCALE) * i /
              (len(DET_STRIDES) - 1.0) for i in range(len(DET_STRIDES))]
    anchors = []
    layer_id = 0
    while layer_id < len(DET_STRIDES):
        last_same = layer_id
        specs = []
        while last_same < len(DET_STRIDES) and \
                DET_STRIDES[last_same] == DET_STRIDES[layer_id]:
            scale = scales[last_same]
            specs.append(scale)
            scale_next = scales[last_same + 1] if last_same + 1 < len(DET_STRIDES) else 1.0
            specs.append(math.sqrt(scale * scale_next))  # interpolated aspect 1.0
            last_same += 1
        stride = DET_STRIDES[layer_id]
        fh = int(math.ceil(1.0 * DET_INPUT / stride))
        fw = int(math.ceil(1.0 * DET_INPUT / stride))
        for y in range(fh):
            for x in range(fw):
                for _ in specs:  # fixed_anchor_size -> w = h = 1.0
                    anchors.append(((y + 0.5) / fh, (x + 0.5) / fw, 1.0, 1.0))
        layer_id = last_same
    arr = np.asarray(anchors, dtype=np.float32)
    assert arr.shape == (DET_NUM_BOXES, 4), f"anchor count {arr.shape}"
    return arr


_ANCHORS = generate_pose_anchors()


# ----------------------------------------------------------------------------
# Detector decode (TfLiteTensorsToDetectionsCalculator::DecodeBoxes)
# ----------------------------------------------------------------------------
def _iou_xyxy(a, b):
    """IoU between two boxes in (ymin, xmin, ymax, xmax) normalized coords."""
    y0 = max(a[0], b[0]); x0 = max(a[1], b[1])
    y1 = min(a[2], b[2]); x1 = min(a[3], b[3])
    ih = max(0.0, y1 - y0); iw = max(0.0, x1 - x0)
    inter = ih * iw
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _stable_sigmoid(z):
    """Numerically stable sigmoid (float32 exp(100) overflows)."""
    z = z.astype(np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def decode_detections(raw_boxes, raw_scores, letterbox):
    """Vectorized SSD decode + score threshold.

    letterbox: (left, top, ws, hs) fractions of the 224 tensor occupied by
    the resized image (centered letterbox, matching our preproc).
    Returns (boxes (N,4) ymin/xmin/ymax/xmax, keypoints (N,4,2), scores (N,))
    all in ORIGINAL-image normalized coords.
    """
    left, top, ws, hs = letterbox
    rb = raw_boxes[0]
    sc = raw_scores[0, :, 0]

    ay = _ANCHORS[:, 0]
    ax = _ANCHORS[:, 1]
    # reverse_output_order=True -> raw = (x, y, w, h); linear size (no exp)
    xc = rb[:, 0] / DET_XY_SCALE + ax
    yc = rb[:, 1] / DET_XY_SCALE + ay
    bw = rb[:, 2] / DET_XY_SCALE
    bh = rb[:, 3] / DET_XY_SCALE

    score = _stable_sigmoid(np.clip(sc, -DET_SCORE_CLIP, DET_SCORE_CLIP))

    # DetectionLetterboxRemovalCalculator: undo the centered letterbox.
    xc = (xc - left) / ws
    yc = (yc - top) / hs
    bw = bw / ws
    bh = bh / hs
    kpx = (rb[:, 4::2] / DET_XY_SCALE + ax[:, None] - left) / ws  # (N,4)
    kpy = (rb[:, 5::2] / DET_XY_SCALE + ay[:, None] - top) / hs

    ymin = yc - bh / 2.0
    xmin = xc - bw / 2.0
    ymax = yc + bh / 2.0
    xmax = xc + bw / 2.0

    keep = (score >= DET_SCORE_THRESH) & (bw > 0) & (bh > 0)
    if not np.any(keep):
        return (np.empty((0, 4), np.float32),
                np.empty((0, 4, 2), np.float32),
                np.empty((0,), np.float32))
    boxes = np.stack([ymin, xmin, ymax, xmax], axis=1)[keep]
    kpts = np.stack([kpx, kpy], axis=2)[keep]  # (N,4,2) x,y
    scores = score[keep]
    return boxes, kpts, scores


def weighted_nms(boxes, scores, iou_thresh=DET_NMS_IOU):
    """MediaPipe WEIGHTED NMS: greedy by score, weighted-average overlap group."""
    order = np.argsort(-scores)
    boxes = boxes[order]
    scores = scores[order]
    kpts = None
    active = np.ones(len(scores), dtype=bool)
    out_boxes, out_scores, out_idx = [], [], []
    for i in range(len(scores)):
        if not active[i]:
            continue
        idx = np.where(active)[0]
        ious = np.array([_iou_xyxy(boxes[i], boxes[j]) for j in idx])
        grp = idx[ious > iou_thresh]
        if grp.size == 0:
            grp = np.array([i])
        wts = scores[grp]
        wb = (boxes[grp] * wts[:, None]).sum(axis=0) / wts.sum()
        out_boxes.append(wb)
        out_scores.append(scores[i])
        best = grp[np.argmax(scores[grp])]
        out_idx.append(best)
        active[grp] = False
    return (np.array(out_boxes), np.array(out_scores), np.array(out_idx))


# ----------------------------------------------------------------------------
# Detector -> ROI (pose_detection_to_roi.pbtxt)
# ----------------------------------------------------------------------------
def detection_to_roi(kpts_xy, image_w, image_h):
    """AlignmentPointsRectsCalculator + RectTransformationCalculator.

    kpts_xy: (4,2) array of (x, y) normalized keypoint coords.
    Returns normalized rect (cx, cy, w, h, rotation).
    """
    x0 = kpts_xy[0, 0] * image_w
    y0 = kpts_xy[0, 1] * image_h
    x1 = kpts_xy[1, 0] * image_w
    y1 = kpts_xy[1, 1] * image_h
    # rotation = target_angle(90deg) - atan2(-(dy), dx)
    rotation = normalize_radians(math.pi / 2.0 - math.atan2(-(y1 - y0), x1 - x0))
    box_size = 2.0 * math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
    cx = x0 / image_w
    cy = y0 / image_h
    w = box_size / image_w
    h = box_size / image_h
    # RectTransformationCalculator: shift 0, square_long (pixel space), 1.25
    long_px = max(w * image_w, h * image_h)
    w = long_px / image_w
    h = long_px / image_h
    w *= 1.25
    h *= 1.25
    return cx, cy, w, h, rotation


# ----------------------------------------------------------------------------
# ROI crop <-> tensor mapping (ImageToTensorCalculator w/ NORM_RECT)
# ----------------------------------------------------------------------------
def roi_to_tensor_matrix(rect, image_w, image_h, tensor=LM_INPUT):
    """Affine M (2x3) mapping image pixels -> tensor pixels for the ROI crop.

    q = s * R(-rot) @ (p - center) + tensor/2   (letterboxed, centered)
    """
    cx, cy, w, h, rot = rect
    sw = w * image_w
    sh = h * image_h
    s = min(tensor / sw, tensor / sh)
    cosr = math.cos(rot)
    sinr = math.sin(rot)
    # R(-rot) = [[cos, sin], [-sin, cos]]
    m = np.array([
        [s * cosr, s * sinr, tensor / 2.0 - s * (cosr * cx * image_w + sinr * cy * image_h)],
        [-s * sinr, s * cosr, tensor / 2.0 - s * (-sinr * cx * image_w + cosr * cy * image_h)],
    ], dtype=np.float32)
    return m, s


def crop_roi(frame_rgb, rect, image_w, image_h, tensor=LM_INPUT):
    m, s = roi_to_tensor_matrix(rect, image_w, image_h, tensor)
    patch = cv2.warpAffine(frame_rgb, m, (tensor, tensor),
                           flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return patch, s


def tensor_point_to_image(qx, qy, rect, image_w, image_h, s, tensor=LM_INPUT):
    """Inverse projection: tensor PIXEL coords (qx, qy) -> image pixels."""
    cx, cy, w, h, rot = rect
    dx = (qx - tensor / 2.0) / s
    dy = (qy - tensor / 2.0) / s
    cosr = math.cos(rot)
    sinr = math.sin(rot)
    # R(rot) = [[cos, -sin], [sin, cos]]
    px = cosr * dx - sinr * dy + cx * image_w
    py = sinr * dx + cosr * dy + cy * image_h
    return px, py


# ----------------------------------------------------------------------------
# Result containers (interface-compatible subset of mp Tasks PoseLandmarkerResult)
# ----------------------------------------------------------------------------
class OVLandmark:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x, y, z, visibility, presence):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        # 2026-10-05: presence was missing, but the tracker's gates
        # (compute_upper_body_confidence, LegValidator, _lm_conf) all do
        # getattr(lm, "presence", 0.0) < threshold -> confidence was
        # hard-zeroed on EVERY OpenVINO frame ("detects but never follows").
        # The [1,195] tensor col 4 carries the presence logit; decode it
        # through the same stable sigmoid as visibility.
        self.presence = presence

    def __repr__(self):  # pragma: no cover
        return (f"OVLandmark(x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f}, "
                f"visibility={self.visibility:.3f}, "
                f"presence={self.presence:.3f})")


class OVPoseResult:
    __slots__ = ("pose_landmarks", "pose_world_landmarks")

    def __init__(self, pose_landmarks, pose_world_landmarks):
        self.pose_landmarks = pose_landmarks
        self.pose_world_landmarks = pose_world_landmarks


_EMPTY_RESULT = OVPoseResult([], [])


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------
class OpenVINOPoseEngine:
    """MediaPipe-PoseLandmarker-compatible detector on OpenVINO IR models."""

    def __init__(self, model_dir="ov_models", device="CPU"):
        self.core = ov.Core()
        self.device = device
        self.det = self.core.compile_model(
            f"{model_dir}/pose_detector.xml", device)
        self.lm = {
            "lite": self.core.compile_model(
                f"{model_dir}/pose_landmarks_lite.xml", device),
        }
        self.full_available = False
        try:
            self.lm["full"] = self.core.compile_model(
                f"{model_dir}/pose_landmarks_full.xml", device)
            self.full_available = True
        except (FileNotFoundError, RuntimeError, OSError):
            print("[OVPose] full landmark model not found; full model disabled")
        self.last_timings = {}
        self._tensor_roles_checked = False
        self._lm_image_idx = _LM_IMAGE_IDX
        self._lm_world_idx = _LM_WORLD_IDX

    # -- preprocessing --------------------------------------------------------
    @staticmethod
    def _letterbox224(frame_rgb):
        h, w = frame_rgb.shape[:2]
        s = min(DET_INPUT / w, DET_INPUT / h)
        tx = (DET_INPUT - w * s) / 2.0
        ty = (DET_INPUT - h * s) / 2.0
        m = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
        img = cv2.warpAffine(frame_rgb, m, (DET_INPUT, DET_INPUT),
                             flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        letterbox = (tx / DET_INPUT, ty / DET_INPUT, w * s / DET_INPUT,
                     h * s / DET_INPUT)
        tensor = (img.astype(np.float32) / 127.5) - 1.0
        return tensor[None], letterbox

    # -- main entry -----------------------------------------------------------
    def detect(self, frame_bgr, model="lite"):
        """Detect one pose. frame_bgr: HxW BGR uint8 (cv2 camera frame).

        Returns OVPoseResult (empty lists when no pose) and fills
        self.last_timings with per-stage milliseconds.
        """
        t0 = time.perf_counter()
        frame_bgr = np.ascontiguousarray(frame_bgr)  # accept ROI-crop views
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det_in, letterbox = self._letterbox224(rgb)
        t1 = time.perf_counter()

        det_out = self.det({self.det.input(0): det_in})
        boxes, kpts, scores = decode_detections(
            det_out[self.det.output(0)], det_out[self.det.output(1)],
            letterbox)
        t2 = time.perf_counter()

        if boxes.shape[0] == 0:
            self.last_timings = {
                "prep_ms": (t1 - t0) * 1e3,
                "det_infer_ms": (t2 - t1) * 1e3,
                "det_decode_ms": 0.0,
                "lm_infer_ms": 0.0,
                "lm_decode_ms": 0.0,
            }
            return _EMPTY_RESULT

        picked_boxes, picked_scores, picked_idx = weighted_nms(boxes, scores)
        best = int(picked_idx[0])  # num_poses=1
        h, w = frame_bgr.shape[:2]
        rect = detection_to_roi(kpts[best], w, h)
        t3 = time.perf_counter()

        patch, s = crop_roi(rgb, rect, w, h)
        lm_in = (patch.astype(np.float32) / 255.0)[None]
        lm_out = self.lm[model]({self.lm[model].input(0): lm_in})
        t4 = time.perf_counter()

        result = self._decode_landmarks(lm_out, rect, w, h, s)
        t5 = time.perf_counter()
        self.last_timings = {
            "prep_ms": (t1 - t0) * 1e3,
            "det_infer_ms": (t2 - t1) * 1e3,
            "det_decode_ms": (t3 - t2) * 1e3,
            "lm_infer_ms": (t4 - t3) * 1e3,
            "lm_decode_ms": (t5 - t4) * 1e3,
        }
        return result

    # -- landmark decoding ----------------------------------------------------
    def _decode_landmarks(self, lm_out, rect, image_w, image_h, s):
        # Map tensors by shape — compiled-model output order is not stable.
        img_t = None
        wld_t = None
        for out in lm_out.values():
            if out.size == 195:
                img_t = out.reshape(39, 5)   # (x, y, z, visibility, presence)
            elif out.size == 117:
                wld_t = out.reshape(39, 3)   # (x, y, z) meters
        if img_t is None or wld_t is None:
            raise RuntimeError("landmark model outputs missing 195/117 tensors")

        px = np.empty(33, np.float32)
        py = np.empty(33, np.float32)
        pz = np.empty(33, np.float32)
        vis = np.empty(33, np.float32)
        pres = np.empty(33, np.float32)
        for i in range(33):
            ix, iy = tensor_point_to_image(
                img_t[i, 0], img_t[i, 1], rect, image_w, image_h, s)
            px[i] = ix / image_w
            py[i] = iy / image_h
            # z: model z is in ROI-crop pixels; project back, normalize by width
            pz[i] = img_t[i, 2] / s / image_w
            vis[i] = 1.0 / (1.0 + math.exp(-float(img_t[i, 3])))
            pres[i] = 1.0 / (1.0 + math.exp(-float(img_t[i, 4])))
        landmarks = [OVLandmark(px[i], py[i], pz[i], vis[i], pres[i])
                     for i in range(33)]
        world = [OVLandmark(wld_t[i, 0], wld_t[i, 1], wld_t[i, 2], 0.0, 0.0)
                 for i in range(33)]
        return OVPoseResult([landmarks], [world])

    def bind(self, model="lite"):
        """PoseLandmarker-like handle bound to one model (lite/full).

        The returned object exposes .detect(frame_bgr) so the tracker's
        `_detector = pose_full_detector if ... else pose_detector` selection
        works unchanged with the OpenVINO engine.
        """
        if model == "full" and not self.full_available:
            raise RuntimeError("full landmark model not loaded")
        return _BoundModel(self, model)


class _BoundModel:
    """PoseLandmarker-like handle bound to one engine model (lite/full)."""

    __slots__ = ("_engine", "_model")

    def __init__(self, engine, model):
        self._engine = engine
        self._model = model

    def detect(self, frame_bgr):
        return self._engine.detect(frame_bgr, model=self._model)


# ----------------------------------------------------------------------------
# Self-test (camera-free)
# ----------------------------------------------------------------------------
def _self_test():  # pragma: no cover
    import mediapipe as mp

    frame = cv2.imread("pose.jpg")
    assert frame is not None, "pose.jpg missing"
    frame = cv2.resize(frame, (480, 360))
    h, w = frame.shape[:2]

    mp_python = __import__("importlib").import_module("mediapipe.tasks.python")
    vision = mp_python.vision
    det = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path="pose_landmarker.task"),
            num_poses=1, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5, min_tracking_confidence=0.5))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    gt = det.detect(img)

    engine = OpenVINOPoseEngine()
    mine = engine.detect(frame)

    print("tasks lite  :", len(gt.pose_landmarks), "poses")
    print("engine lite :", len(mine.pose_landmarks), "poses",
          {k: round(v, 1) for k, v in engine.last_timings.items()})
    if gt.pose_landmarks and mine.pose_landmarks:
        gt_lm = gt.pose_landmarks[0]
        my_lm = mine.pose_landmarks[0]
        errs = [math.hypot((a.x - b.x) * w, (a.y - b.y) * h)
                for a, b in zip(gt_lm, my_lm)]
        print(f"landmark pixel error: median "
              f"{np.median(errs):.2f}px max {max(errs):.2f}px")
        wz = [(a.z, b.z) for a, b in zip(gt_lm, my_lm)]
        print("z sample (tasks vs engine):",
              [(round(a, 3), round(b, 3)) for a, b in wz[:5]])
        vw = [(a.visibility, b.visibility) for a, b in zip(gt_lm, my_lm)]
        print("vis sample:", [(round(a, 2), round(b, 2)) for a, b in vw[:5]])
        gw = gt.pose_world_landmarks[0]
        mw = mine.pose_world_landmarks[0]
        werr = [math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
                for a, b in zip(gw, mw)]
        print(f"world error: median {np.median(werr):.4f} m")


if __name__ == "__main__":
    _self_test()
