"""Detect the swinging arm by intersecting motion mask with player-white mask.

The dart bot's existing template-match approach gives a strong signal only
WHEN the dart is at the captured release angle — between match moments,
we have no continuous tracking of where the arm is. This module provides
that continuous signal:

1. Diff current frame against the previous → pixels that changed
2. AND with HSV mask for player-white (S<70, V>180) → only moving white pixels
3. Centroid + area of the result = where the arm is + how much is moving

Use case (#25): the bot fires at two distinct moments per swing cycle
(forward release → hit, top-of-swing apex → miss). Both produce the same
template-match conf in a single frame. Arm centroid y should differ —
arm is HIGH on screen at apex (low y value) vs LOWER at forward release.
"""
from __future__ import annotations

import cv2
import numpy as np


# HSV bounds for player-sprite white (matches auto_crop_release.py).
WHITE_HSV_LOW = np.array([0, 0, 180])
WHITE_HSV_HIGH = np.array([180, 70, 255])

# Per-pixel abs-diff threshold for "this pixel moved". 20 = ignore
# anti-aliasing noise and faint background drift, capture actual sprite
# changes. Same value the offline auto-crop tool uses.
MOTION_THRESHOLD = 20

# Minimum number of moving-white pixels to consider the centroid trustworthy.
# Below this we likely caught noise (a few stray pixels of UI animation),
# not an actual arm sweep.
MIN_AREA = 30

# Frame spacing the motion mask is calibrated at. MIN_AREA (and the
# observed dropout behavior on slow passes) assume ~250ms between the
# diffed frames — the loop cadence when the mask was tuned. The main
# loop keeps a short frame history and always diffs against a frame
# ~this old, so making the poll loop faster does NOT shrink the
# per-diff motion (and silently raise the dropout rate).
REF_MOTION_DT_S = 0.25

# Longest gap between valid centroids the velocity estimate may span.
# Bridges dropouts (sub-MIN_AREA mask on slow passes, #42) up to the
# legacy two-poll equivalent; beyond it the arm has moved too long
# unobserved for a velocity to mean anything.
MAX_VY_DT_S = 0.8


def centroid_vy_px_s(
    cur_y: int | None,
    prev_y: int | None,
    dt_s: float,
    max_dt_s: float = MAX_VY_DT_S,
) -> int | None:
    """Vertical velocity of the arm centroid in px/second (positive =
    downward), between the last valid centroid and the current one.

    Time-denominated so the value is invariant to the poll cadence —
    the units the dy-band gate, the E[stripe] model, and the logged
    `arm_centroid_vy_at_fire` column all use from 2026-06-10 onward.
    (Historical `arm_centroid_dy_at_fire` was px/poll at the ~250ms
    compute-bound cadence; ×~4 converts to px/s.) Dropout bridging is
    inherent: `dt_s` is simply the real elapsed time since the last
    valid centroid, whether that was one poll ago or three.
    """
    if cur_y is None or prev_y is None or not 0.0 < dt_s <= max_dt_s:
        return None
    return round((cur_y - prev_y) / dt_s)


def compute_arm_centroid(
    cur_bgr: np.ndarray,
    prev_bgr: np.ndarray | None,
) -> tuple[int | None, int]:
    """Return (centroid_y, pixel_count) for the moving-white region
    between cur_bgr and prev_bgr. centroid_y is None when prev is None
    or fewer than MIN_AREA pixels moved (centroid undefined / unreliable)."""
    if prev_bgr is None or prev_bgr.shape != cur_bgr.shape:
        return None, 0

    diff = cv2.absdiff(cur_bgr, prev_bgr)
    motion_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    motion_mask = (motion_gray > MOTION_THRESHOLD).astype(np.uint8) * 255

    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, WHITE_HSV_LOW, WHITE_HSV_HIGH)

    arm_mask = cv2.bitwise_and(motion_mask, white_mask)
    coords = cv2.findNonZero(arm_mask)
    if coords is None:
        return None, 0
    area = int(len(coords))
    if area < MIN_AREA:
        return None, area
    centroid_y = int(np.mean(coords[:, 0, 1]))
    return centroid_y, area


class ArmTracker:
    """The arm-motion signal of every poll, fed one frame at a time."""

    def __init__(self):
        # Frame history for arm-motion centroid computation. We diff the
        # current frame against one ~REF_MOTION_DT_S old — NOT simply the
        # previous poll — so the per-diff motion magnitude (and MIN_AREA's
        # dropout behavior) stays calibrated no matter how fast the poll
        # loop runs. Each entry is (wall_time, bgr).
        self._history: list[tuple[float, np.ndarray]] = []
        self._prev_y: int | None = None  # last VALID centroid, for the vy discriminator
        self._prev_t = 0.0  # wall time of that centroid

    def _reference_frame(self, now: float) -> np.ndarray | None:
        # Reference frame for the motion diff: the history entry whose
        # age is CLOSEST to REF_MOTION_DT_S (None during the first
        # ~250ms). Was "newest entry >= REF_MOTION_DT_S old", which at
        # the ~250ms cadence meant exactly 250ms but at the post-sprint
        # ~119ms cadence silently widened the window to ~357ms — the
        # arm-motion dropout rate tripled (1-3% -> 6-9% of polls)
        # starting exactly at the sprint sessions. Closest-to keeps the
        # diff spacing that MIN_AREA was calibrated against at any
        # cadence.
        ref_bgr = None
        best_age_err = None
        for ft, fb in self._history:
            age = now - ft
            if age < 0.6 * REF_MOTION_DT_S:
                break  # too fresh for a calibrated diff; later entries only fresher
            err = abs(age - REF_MOTION_DT_S)
            if best_age_err is None or err < best_age_err:
                best_age_err = err
                ref_bgr = fb
        return ref_bgr

    def update(self, now: float, cur_bgr: np.ndarray) -> tuple[int | None, int, int | None]:
        """Return (centroid_y, pixel_count, centroid_vy) for the frame
        grabbed at `now`; see compute_arm_centroid and centroid_vy_px_s."""
        ref_bgr = self._reference_frame(now)
        self._history.append((now, cur_bgr))
        while now - self._history[0][0] > 2 * REF_MOTION_DT_S:
            self._history.pop(0)
        centroid_y, pixel_count = compute_arm_centroid(cur_bgr, ref_bgr)
        # Swing-pass discriminator (#26): arm-centroid vertical velocity
        # (px/s) vs the last valid centroid. Validated post-hoc
        # 2026-06-10 against launch-angle ground truth over 23 fires:
        # vy < 0 at fire → 9/10 hits, vy > 0 → 10/11 misses. (The first
        # candidate — re-matching the dart template in the previous
        # frame — returned None on every live fire: the dart ROTATES
        # between polls at the ~250ms cadence, so the release-angle
        # template can't match the tilted prev-frame dart.) Dropout
        # bridging (#42) is inherent in the time denominator: dt is the
        # real elapsed time since the last valid centroid, capped by
        # MAX_VY_DT_S inside centroid_vy_px_s.
        centroid_vy = centroid_vy_px_s(centroid_y, self._prev_y, now - self._prev_t)
        if centroid_y is not None:
            self._prev_y, self._prev_t = centroid_y, now
        return centroid_y, pixel_count, centroid_vy
