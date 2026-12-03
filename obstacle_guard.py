#!/usr/bin/env python3
"""Reactive obstacle detection, ranging and forward-motion guard (2026-10-16).

Until now the vehicle had no perception between itself and the person it
follows: the followed person *was* the only path plan, and Section 8.14 of the
report listed "no obstacle avoidance" as the single largest gap against every
commercially deployed system. This module adds the missing reactive layer.
It is deliberately *reactive* -- scale forward speed down and stop short --
and it is not a planner: there is no map, no path, no re-route.

Three pieces, separated so each can be understood and tested alone:

1. ``parse_range_datagram`` / ``UltrasonicRangeSource`` -- consume ``R:<cm>``
   telemetry the ESP32 firmware sends on its existing uplink port (4211).
   This is true ranging from a ~US$2 HC-SR04 sonar.
2. ``VisionProximitySource`` -- a monocular proximity *cue* built from the
   camera that is already on the vehicle, for deployments with no sonar
   wired. It measures edge/texture occupancy of the lower-centre image band
   and maps it to a coarse distance estimate. It is a proxy with real
   uncertainty, is labelled as such (``source="vision"``), and is off by
   default: it must not be able to stop the vehicle on texture alone.
3. ``ObstacleGuard`` -- the policy. Fuses readings into a ``speed_scale``
   in [0, 1] plus a debounced ``blocked`` latch, with hysteresis on both
   edges.

Two rules the policy encodes, both learned from how this platform is used:

* **The followed person is not an obstacle.** While the target is locked the
  sonar cone is looking straight at the person being followed, at a standoff
  that the operator chose. ``set_standoff()`` narrows the thresholds to
  well inside that standoff, so only a return *closer than the person* is
  treated as an obstacle. Without this rule the guard would fight the follow
  loop every frame.
* **Forward motion only.** The guard scales and blocks forward drive; it
  never blocks in-place rotation, because the 360 degree reacquisition search
  is a pivot and a guard that froze it would strand the vehicle.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------- ranging

@dataclass(frozen=True)
class RangeReading:
    """One distance measurement, with its provenance."""
    distance_cm: float
    taken_at: float
    source: str


def parse_range_datagram(text: str) -> Optional[float]:
    """Return centimetres from an ``R:<cm>`` datagram, else None.

    The ESP32 uplink carries more than ranges (``BTN_PRESS``), so callers
    parse rather than assume: anything that is not a finite, non-negative
    ``R:`` value is rejected without raising.
    """
    if not text:
        return None
    token = text.strip().split(",")[0].replace(" ", "")
    if not token.startswith("R:"):
        return None
    try:
        value = float(token[2:])
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


class UltrasonicRangeSource:
    """Latest ``R:<cm>`` reading from the firmware, with a staleness window.

    A sensor that is wired but silent is a distinct condition from a sensor
    that is absent, so ``read()`` returns None (stale) rather than a number
    once ``timeout_s`` has passed -- the guard decides what silence means.
    """

    NAME = "ultrasonic"

    def __init__(self, timeout_s: float = 1.0):
        self.timeout_s = float(timeout_s)
        self.last_cm: Optional[float] = None
        self.last_at: float = 0.0
        self.accepted = 0

    def feed(self, text: str, now: Optional[float] = None) -> bool:
        """Ingest one datagram. True if it was a range reading."""
        value = parse_range_datagram(text)
        if value is None:
            return False
        self.last_cm = value
        self.last_at = time.monotonic() if now is None else float(now)
        self.accepted += 1
        return True

    def read(self, now: Optional[float] = None) -> Optional[RangeReading]:
        if self.last_cm is None:
            return None
        now = time.monotonic() if now is None else float(now)
        if now - self.last_at > self.timeout_s:
            return None
        return RangeReading(self.last_cm, self.last_at, self.NAME)

    def describe(self) -> str:
        if self.last_cm is None:
            return "sonar: none"
        return f"sonar:{self.last_cm:.0f}cm"


class VisionProximitySource:
    """Monocular proximity cue from the lower-centre band of the frame.

    Not ranging and not called ranging: a flat empty floor produces very
    little edge energy in the near band, while a wall, pallet, leg or door
    frame filling that band produces a lot. Mapping that occupancy to a
    distance is a monotone proxy, so the estimate is coarse by construction
    and the ``full_fraction`` calibration is environment-dependent. Kept off
    by default (``USE_VISION_OBSTACLE = False``) for exactly that reason.
    """

    NAME = "vision"

    def __init__(self, roi_top: float = 0.55, full_fraction: float = 0.42,
                 near_cm: float = 10.0, far_cm: float = 120.0,
                 column_margin: float = 0.20):
        self.roi_top = float(roi_top)
        self.full_fraction = float(full_fraction)
        self.near_cm = float(near_cm)
        self.far_cm = float(far_cm)
        self.column_margin = float(column_margin)
        self.last_fraction = 0.0

    def measure(self, frame, now: Optional[float] = None
                ) -> Optional[RangeReading]:
        """Estimate proximity from one BGR frame; None if unusable."""
        if frame is None:
            return None
        try:
            import cv2
            import numpy as np
        except ImportError:            # pragma: no cover - env dependent
            return None
        height, width = frame.shape[:2]
        if height < 8 or width < 8:
            return None
        y0 = int(height * min(max(self.roi_top, 0.0), 0.95))
        x0 = int(width * self.column_margin)
        x1 = int(width * (1.0 - self.column_margin))
        band = frame[y0:height, x0:x1]
        if band.size == 0:
            return None
        grey = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(grey, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(grey, cv2.CV_16S, 0, 1, ksize=3)
        magnitude = cv2.convertScaleAbs(grad_x) + cv2.convertScaleAbs(grad_y)
        fraction = float(np.count_nonzero(magnitude > 96)) / float(magnitude.size)
        self.last_fraction = fraction
        occupancy = min(1.0, fraction / max(1e-6, self.full_fraction))
        estimate = self.far_cm - occupancy * (self.far_cm - self.near_cm)
        return RangeReading(max(self.near_cm, estimate),
                            time.monotonic() if now is None else float(now),
                            self.NAME)

    def describe(self) -> str:
        return f"vision:{self.last_fraction:.2f}"


# ---------------------------------------------------------------- policy

# Guard zones. "stop" is a hard zero of forward drive; "slow" ramps between
# OBSTACLE_MIN_SCALE and 1.0; anything further out is clear.
ZONE_CLEAR = "clear"
ZONE_SLOW = "slow"
ZONE_STOP = "stop"
ZONE_DROPOUT = "dropout"


@dataclass(frozen=True)
class GuardOutput:
    """What the guard wants the control loop to do this frame."""
    speed_scale: float
    blocked: bool
    degraded: bool
    zone: str
    distance_cm: Optional[float]

    def hud(self) -> str:
        if self.zone == ZONE_DROPOUT:
            return "OBS:--"
        return f"OBS:{self.distance_cm:.0f}cm/{self.zone[:2].upper()}"


class ObstacleGuard:
    """Debounced, standoff-aware reactive guard over a range source.

    Two counters mirror the confirm-streak idiom used by the acquisition
    gate: ``_stop_streak`` must reach ``block_confirm_frames`` before the
    latch sets, and the latch releases only after
    ``clear_release_frames`` consecutive readings past the stop threshold.
    Forward speed, however, collapses to zero on the *first* stop-zone
    reading -- confirmation gates the latch and the HUD, not the brake.
    """

    def __init__(self, stop_cm: float = 35.0, slow_cm: float = 120.0,
                 min_scale: float = 0.45, block_confirm_frames: int = 3,
                 clear_release_frames: int = 4, dropout_scale: float = 0.6,
                 standoff_margin_cm: float = 25.0):
        self.stop_cm = float(stop_cm)
        self.slow_cm = float(slow_cm)
        self.min_scale = float(min_scale)
        self.block_confirm_frames = int(block_confirm_frames)
        self.clear_release_frames = int(clear_release_frames)
        self.dropout_scale = float(dropout_scale)
        self.standoff_margin_cm = float(standoff_margin_cm)

        self._standoff_cm: Optional[float] = None
        self._stop_streak = 0
        self._clear_streak = 0
        self._blocked = False
        self.last_output = GuardOutput(1.0, False, False, ZONE_CLEAR, None)

    # ---- standoff: the followed person is not an obstacle --------------
    def set_standoff(self, distance_cm: Optional[float]) -> None:
        """Called on target lock with the reading taken at lock time."""
        if distance_cm is None or distance_cm <= 0:
            self._standoff_cm = None
            return
        self._standoff_cm = float(distance_cm)

    def clear_standoff(self) -> None:
        """Called when the target is lost: everything near is now an
        obstacle, because there is no longer a known person in the cone."""
        self._standoff_cm = None

    def thresholds(self):
        """(stop_cm, slow_cm), narrowed while a person is being followed."""
        stop, slow = self.stop_cm, self.slow_cm
        if self._standoff_cm is not None:
            slow = min(slow, max(stop, self._standoff_cm - self.standoff_margin_cm))
            stop = min(stop, max(10.0, slow - self.standoff_margin_cm))
        return stop, slow

    @property
    def blocked(self) -> bool:
        return self._blocked

    @property
    def standoff_cm(self) -> Optional[float]:
        return self._standoff_cm

    def reset(self) -> None:
        self._stop_streak = 0
        self._clear_streak = 0
        self._blocked = False

    # ---- the per-frame policy ----------------------------------------
    def step(self, reading: Optional[RangeReading],
             now: Optional[float] = None) -> GuardOutput:
        stop_cm, slow_cm = self.thresholds()

        if reading is None:
            # Configured but silent. Throttle rather than stop, so a loose
            # wire cannot strand the vehicle mid-run; never release a latch
            # that already set.
            self._stop_streak = 0
            self._clear_streak = 0
            scale = 0.0 if self._blocked else self.dropout_scale
            self.last_output = GuardOutput(scale, self._blocked, True,
                                           ZONE_DROPOUT, None)
            return self.last_output

        distance = reading.distance_cm
        if distance <= stop_cm:
            self._stop_streak += 1
            self._clear_streak = 0
            zone = ZONE_STOP
        else:
            self._stop_streak = 0
            self._clear_streak += 1
            zone = ZONE_SLOW if distance <= slow_cm else ZONE_CLEAR

        if self._stop_streak >= self.block_confirm_frames:
            self._blocked = True
        if self._blocked and zone != ZONE_STOP and \
                self._clear_streak >= self.clear_release_frames:
            self._blocked = False

        if self._blocked or distance <= stop_cm:
            scale = 0.0
        elif distance <= slow_cm:
            span = max(1e-6, slow_cm - stop_cm)
            ramp = (distance - stop_cm) / span
            scale = self.min_scale + (1.0 - self.min_scale) * min(1.0, max(0.0, ramp))
        else:
            scale = 1.0

        self.last_output = GuardOutput(scale, self._blocked, False, zone,
                                       distance)
        return self.last_output

    def describe(self) -> str:
        out = self.last_output
        state = "blocked" if out.blocked else out.zone
        return f"guard:{state} x{out.speed_scale:.2f}"


def scale_forward_pwm(straight_pwm: int, output: GuardOutput,
                      min_running_pwm: int = 0) -> int:
    """Apply the guard to a forward PWM demand.

    Zero stays zero. A non-zero demand that would be scaled below
    ``min_running_pwm`` becomes zero instead -- a PWM too low to turn the
    gearbox is not "slower", it is a stall the deadband logic then fights.
    """
    if straight_pwm <= 0 or output.speed_scale <= 0.0:
        return 0
    scaled = int(round(straight_pwm * output.speed_scale))
    if min_running_pwm and 0 < scaled < min_running_pwm:
        return 0
    return max(0, min(straight_pwm, scaled))
