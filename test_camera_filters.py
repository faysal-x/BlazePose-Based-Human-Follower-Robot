"""Unit tests for the lighting-mode camera preprocessing (2026-09-29).

Cannot `import human_tracker` directly: the module has no
__main__ guard, so importing it starts the camera loop. Instead this test
extracts the real filter functions from the source file via AST and executes
them verbatim, so the production code itself is what gets tested.

Run:  menv/bin/python test_camera_filters.py
"""
import ast
import os
import sys

import cv2
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "human_tracker.py")

# ---------------------------------------------------------------
# Extract the real preprocessing block from the source (verbatim)
# ---------------------------------------------------------------
tree = ast.parse(open(SRC).read(), SRC)
wanted = {"select_filter_mode", "_apply_filter_chain",
          "enhance_for_detection", "_build_gamma_lut"}
constants = {"USE_ADAPTIVE_CLAHE": True,
             "LIGHTING_REFRESH_INTERVAL": 4,
             "LIGHTING_GAMMA_STRENGTH": 1.00,
             "FILTER_MODE_HYSTERESIS_FRAMES": 3,
             "FILTER_BLUR_LAPLACIAN_MIN": 30.0,
             "FILTER_DOWNSCALE_LUM_MAX": 60.0,
             "_lut_cache": {"gamma": None, "lut": None},
             "_lut_frame_counter": 0,
             "_filter_mode": "NORMAL",
             "_filter_mode_pending": "NORMAL",
             "_filter_mode_pending_count": 0,
             "_last_enhance_stats": {"mode": "NORMAL",
                                     "mean_lum": 0.0, "l_std": 0.0},
             "_frame_blurred": False}
src_lines = open(SRC).read().splitlines(keepends=True)
segments = []
for node in tree.body:
    names = []
    if isinstance(node, ast.FunctionDef):
        names = [node.name]
    elif isinstance(node, ast.Assign):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
    if any(n in wanted or n in constants for n in names):
        seg = "".join(src_lines[node.lineno - 1:node.end_lineno])
        # Skip tuner-bound assignments (e.g. the later
        # LIGHTING_GAMMA_STRENGTH = param_store.get(...) at module bottom).
        if "param_store" in seg or "video_stream" in seg:
            continue
        segments.append(seg)
env = {"cv2": cv2, "np": np, "math": __import__("math")}
exec(compile("".join(segments), SRC, "exec"), env)

enhance_for_detection = env["enhance_for_detection"]
select_filter_mode = env["select_filter_mode"]
last_stats = env["_last_enhance_stats"]

FAILURES = []


def check(label, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {label}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(label)


def gray_stats(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(g)), float(np.std(g))


def synthetic(mean, std, seed=7):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, (360, 480, 3)) * std
    img = np.clip(mean + base, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


def synthetic_backlit(seed=11):
    """Structured backlight per spec (mean ~140, std ~70 pre-downsample):
    bright window band vs dark subject region, like a real room."""
    rng = np.random.default_rng(seed)
    img = rng.normal(145.0, 6.0, (360, 480, 3))
    img[:, 190:350, :] = rng.normal(252.0, 5.0, (360, 160, 3))   # window
    img[130:340, 210:310, :] = rng.normal(22.0, 5.0, (210, 100, 3))  # person
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


print("=== Generated scenes (before filtering) ===")
scenes = {
    "BRIGHT":    synthetic(200.0, 10.0),
    "NORMAL":    synthetic(130.0, 30.0),
    "DIM":       synthetic(60.0, 20.0),
    "BACKLIT":   synthetic_backlit(),
}
for name, img in scenes.items():
    m, s = gray_stats(img)
    print(f"  {name:<8} mean={m:6.1f} std={s:5.1f}")

# Hysteresis needs 3 consecutive frames in a mode before switching.
print("=== enhance_for_detection results (4 frames each to settle hysteresis) ===")
for name, img in scenes.items():
    for _ in range(4):
        out = enhance_for_detection(img.copy())
    in_m, in_s = gray_stats(img)
    out_m, out_s = gray_stats(out)
    mode = last_stats["mode"]
    print(f"  {name:<8} mode={mode:<10} lum {in_m:6.1f}->{out_m:6.1f}  "
          f"std {in_s:5.1f}->{out_s:5.1f}")
    check(f"{name}: mode is {name}", mode == name, f"got {mode}")
    check(f"{name}: output mean lum in 100-180",
          100.0 <= out_m <= 180.0, f"got {out_m:.1f}")

print("=== Hysteresis: single outlier frame must NOT switch mode ===")
env["_filter_mode_pending_count"] = 0
out = enhance_for_detection(scenes["NORMAL"].copy())
before = last_stats["mode"]
enhance_for_detection(scenes["DIM"].copy())          # 1 frame in DIM
check("1 DIM frame does not flip mode", last_stats["mode"] == before,
      f"mode now {last_stats['mode']}")
enhance_for_detection(scenes["DIM"].copy())          # frame 2
enhance_for_detection(scenes["DIM"].copy())          # frame 3 -> confirmed
check("3 consecutive DIM frames switch mode", last_stats["mode"] == "DIM",
      f"mode now {last_stats['mode']}")

print("=== Mode chains do what the table says ===")
# BRIGHT must NOT apply gamma (mean stays close), DIM must lift mean a lot.
out_bright = enhance_for_detection(scenes["BRIGHT"].copy())
enhance_for_detection(scenes["DIM"].copy())
out_dim = enhance_for_detection(scenes["DIM"].copy())
bm, _ = gray_stats(out_bright)
dm, _ = gray_stats(out_dim)
check("BRIGHT: no strong gamma (out stays > 150)", bm > 150.0, f"got {bm:.1f}")
check("DIM: strong lift (out >= 100)", dm >= 100.0, f"got {dm:.1f}")

print("=== Motion-blur guard: gamma LUT cache is reused, not rebuilt ===")
enhance_for_detection(scenes["NORMAL"].copy())   # settle mode + LUT
lut_before = env["_lut_cache"]["lut"]
enhance_for_detection(scenes["NORMAL"].copy())   # stable, same-mode frame
check("LUT cache reused between stable frames",
      env["_lut_cache"]["lut"] is lut_before)

print()
if FAILURES:
    print(f"RESULT: {len(FAILURES)} FAILURE(S): {FAILURES}")
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
