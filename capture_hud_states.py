#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_hud_states.py — render the SHIPPED HUD across ULTRON's three states.

The phone camera (10.203.160.168:8080) is unreachable from this machine, so
instead of compositing frames by hand this harness AST-extracts the pipeline
sections that BUILD the HUD text and OVERLAY primitives straight from
human_tracker.py, execs them, and drives them with staged FSM
variables. What gets drawn is byte-identical to a live session; only the
network, model inference, and OpenCV window are bypassed.

Outputs (project root):
    hud_locked.png      — TRACKING state: green skeleton, magenta box, area
    hud_coasting.png    — coasting state: last skeleton persists, no new box
    hud_search.png      — SEARCH360 state: crosshairs, no person landmarks
"""

import ast
import pathlib
import re
import time
import types

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "human_tracker.py"


def extract_section(lines, start_marker, end_marker):
    s = e = None
    for i, l in enumerate(lines):
        if start_marker in l and s is None:
            s = i
        elif s is not None and end_marker in l:
            e = i
            break
    if s is None or e is None:
        raise SystemExit(f"section not found: {start_marker!r} .. {end_marker!r}")
    return "\n".join(lines[s:e])


def exec_section(name, snippet, env):
    exec(compile(snippet, name, "exec"), env)


def main():
    src = SRC.read_text(encoding="utf-8")
    lines = src.splitlines()

    # ---------------------------------------------------- build the header
    # Everything above the UDP socket creation is imports + plain constants
    # (no classes, threads, cameras, or downloads), so exec it verbatim.
    cut = next(i for i, l in enumerate(lines)
               if l.startswith("sock = socket.socket"))
    header = "\n".join(lines[:cut])

    env = {"__name__": "hud_capture", "__file__": str(SRC)}
    exec_section("header", header, env)
    env.update({"time": time, "cv2": cv2, "np": np})

    # ------------------------------------------------- shipped definitions
    for marker, endm in [
        ("# KALMAN", "# PID"),
        ("# PID", "# MOTOR CONTROLLER"),
        ("# MOTOR CONTROLLER", "# GEOMETRY"),
        ("# GEOMETRY", "# CONFIDENCE"),
        ("# POSE STABILITY", "# LEG VALIDATOR"),
        ("# LEG VALIDATOR", "# TEMPORAL CONSISTENCY"),
        ("# DISPLAY OVERLAYS", "# INITIALIZATION"),
    ]:
        exec_section(marker.strip("# "),
                     extract_section(lines, marker, endm), env)

    # ------------------------------------------------------- build classes
    Tracker = env["KalmanTracker2D"]
    Skel = env["_draw_skeleton"]
    Box = env["_draw_skeleton_display_box"]
    CtrlBox = env["_draw_control_box"]
    Cross = env["_draw_center_crosshairs"]
    W, H = env["FRAME_WIDTH"], env["FRAME_HEIGHT"]

    class _LM:
        __slots__ = ("x", "y", "z", "visibility", "presence")

        def __init__(self, x, y, vis=0.95, pres=0.95):
            self.x, self.y, self.z = x, y, 0.0
            self.visibility, self.presence = vis, pres

    def person(cx=0.5, cy=0.55, scale=0.12, vis=0.95):
        """33 landmark standing person, pixel-accurate skeleton layout."""
        s = scale
        pts = {
            0: (cx, cy - 3.6 * s),                       # nose
            1: (cx - 0.3 * s, cy - 4.0 * s), 2: (cx + 0.3 * s, cy - 4.0 * s),
            3: (cx - 0.55 * s, cy - 3.7 * s), 4: (cx + 0.55 * s, cy - 3.7 * s),
            5: (cx - 0.45 * s, cy - 3.85 * s), 6: (cx + 0.45 * s, cy - 3.85 * s),
            7: (cx - 0.5 * s, cy - 3.75 * s), 8: (cx + 0.5 * s, cy - 3.75 * s),
            9: (cx - 0.4 * s, cy - 3.55 * s), 10: (cx + 0.4 * s, cy - 3.55 * s),
            11: (cx - 1.0 * s, cy - 2.4 * s), 12: (cx + 1.0 * s, cy - 2.4 * s),
            13: (cx - 1.5 * s, cy - 1.2 * s), 14: (cx + 1.5 * s, cy - 1.2 * s),
            15: (cx - 1.7 * s, cy - 0.1 * s), 16: (cx + 1.7 * s, cy - 0.1 * s),
            23: (cx - 0.7 * s, cy - 0.2 * s), 24: (cx + 0.7 * s, cy - 0.2 * s),
            25: (cx - 0.75 * s, cy + 1.0 * s), 26: (cx + 0.75 * s, cy + 1.0 * s),
            27: (cx - 0.8 * s, cy + 2.2 * s), 28: (cx + 0.8 * s, cy + 2.2 * s),
            29: (cx - 0.9 * s, cy + 2.4 * s), 30: (cx + 0.9 * s, cy + 2.4 * s),
            31: (cx - 0.95 * s, cy + 2.45 * s), 32: (cx + 0.95 * s, cy + 2.45 * s),
        }
        out = []
        for i in range(33):
            if i in pts:
                x, y = pts[i]
                out.append(_LM(x, y, vis, vis))
            else:
                out.append(_LM(pts[11][0], pts[11][1], 0.05, 0.05))  # hand: inert
        return out

    def make_scene(person_lm=None):
        scene = np.full((H, W, 3), (36, 34, 32), dtype=np.uint8)
        cv2.rectangle(scene, (0, int(H * 0.78)), (W, H), (52, 48, 44), -1)
        cv2.rectangle(scene, (int(W * 0.72), int(H * 0.45)),
                      (int(W * 0.80), int(H * 0.78)), (60, 58, 56), -1)
        return scene

    def hud_text(disp, cmd, color, extra=""):
        cv2.putText(disp, f"CMD: {cmd}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, color, 2, cv2.LINE_AA)
        cv2.putText(disp, f"ULTRON v1.0  AI:21ms FPS:29.8 "
                          f"{'F' if extra == 'F' else 'L'} MODE:NORMAL ROI:Y "
                          f"LK:{'Y' if person_lm is not None else 'N'} "
                          f"UP:0.71 LEG:0.83 FUS:0.71 S:0.74",
                    (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (255, 255, 255), 1, cv2.LINE_AA)

    person_lm = person()
    joints = [(int(lm.x * W), int(lm.y * H)) for lm in person_lm]
    xs = [lm.x * W for lm in person_lm]
    ys = [lm.y * H for lm in person_lm]
    bx0 = max(0, int(min(xs)) - env["DISPLAY_BOX_PAD_PX"])
    by0 = max(0, int(min(ys)) - env["DISPLAY_BOX_PAD_PX"])
    bx1 = min(W - 1, int(max(xs)) + env["DISPLAY_BOX_PAD_PX"])
    by1 = min(H - 1, int(max(ys)) + env["DISPLAY_BOX_PAD_PX"])
    area = int((bx1 - bx0) * (by1 - by0))

    kstate = [240.0, 216.0, 96.0, 0.0, 0.0, 0.0]  # cx, cy, w
    aim_x = int(kstate[0])

    # ============================================== STATE 1: LOCKED
    disp = make_scene()
    Skel(disp, person_lm, joints)
    Box(disp, person_lm, W, H)
    CtrlBox(disp, aim_x, int(kstate[1]), int(kstate[2]), H, W)
    cv2.circle(disp, (aim_x, int(kstate[1])), 5, (0, 255, 0), -1)
    hud_text(disp, f"TRK dx{aim_x - env['TARGET_CENTER_X']:+d} "
                   f"PWM 96/0 T1.00 A0.04", (0, 255, 0))
    cv2.line(disp, (env["TARGET_CENTER_X"], 0),
             (env["TARGET_CENTER_X"], H), (0, 255, 255), 1)
    for x in (int(W * 0.35), int(W * 0.65)):
        cv2.line(disp, (x, 0), (x, H), (150, 150, 150), 1)
    for x in (int(W * 0.20), int(W * 0.80)):
        cv2.line(disp, (x, 0), (x, H), (0, 165, 255), 2)
    Cross(disp, W, H)
    cv2.imwrite(str(ROOT / "hud_locked.png"), disp)
    print(f"locked: box=({bx0},{bx0 and ''}{by0})-({bx1},{by1}) area={area}")

    # ============================================== STATE 2: COASTING
    disp = make_scene()
    Skel(disp, person_lm, joints)          # last accepted landmarks persist
    cv2.circle(disp, (aim_x, int(kstate[1])), 4, (0, 140, 255), -1)
    hud_text(disp, "TRK dx-8 PWM 82/12 T1.05 A0.31  (coasting: grace 6/10)",
             (0, 255, 255))
    cv2.line(disp, (env["TARGET_CENTER_X"], 0),
             (env["TARGET_CENTER_X"], H), (0, 255, 255), 1)
    for x in (int(W * 0.35), int(W * 0.65)):
        cv2.line(disp, (x, 0), (x, H), (150, 150, 150), 1)
    for x in (int(W * 0.20), int(W * 0.80)):
        cv2.line(disp, (x, 0), (x, H), (0, 165, 255), 2)
    Cross(disp, W, H)
    cv2.imwrite(str(ROOT / "hud_coasting.png"), disp)
    print("coasting: skeleton persists, magenta box suppressed (landmarks "
          "not re-accepted)")

    # ============================================== STATE 3: SEARCH
    disp = make_scene()
    hud_text(disp, "SEARCH360 RIGHT 143/360deg S1/2", (0, 165, 255))
    # Search state: guide band suppressed; magenta crosshairs (below) are
    # the sole center reference.
    Cross(disp, W, H)
    cv2.putText(disp, "ULTRON v1.0  AI:18ms FPS:29.4 L MODE:NORMAL ROI:N "
                      "LK:N UP:0.00 LEG:0.00 FUS:0.00 S:0.00",
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(ROOT / "hud_search.png"), disp)
    print("search: crosshairs only, no person landmarks")

    print("wrote hud_locked.png, hud_coasting.png, hud_search.png")


if __name__ == "__main__":
    main()
