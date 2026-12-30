import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.templates import (
    ScaleLockMatcher, TemplateCache, banner_visible, match_multiscale, match_multiscale_center,
)
from common.vision import to_bgr

ASSETS = Path(__file__).parent / "assets"

_templates = TemplateCache()


def _load(name: str) -> np.ndarray:
    return _templates.required(ASSETS / name)


def find_hoop(
    frame: np.ndarray, threshold: float = 0.6
) -> tuple[tuple[int, int] | None, float]:
    """Find the basketball hoop in the right half of the frame, scale-invariant.

    Kept for compatibility with tests/tools. Production callers should prefer
    find_hoop_structure — its template includes the full pole + backboard +
    rim, which gives much higher signal-to-noise (0.96+ for valid hoops vs
    0.34 noise floor when no hoop is present).
    """
    bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    template = _load("hoop.png")
    center, val, _scale = match_multiscale_center(bgr, template, region=(w // 2, 0, w, h))
    if val < threshold:
        return None, val
    return center, val


# Scale-locked matcher for find_platform, the per-tick sweep (poll-loop
# work, 2026-06-10, same change as darts find_release_pose): the winning
# scale tracks window size, not game state, so after a confident match
# locks it, polls try only the locked scale ±1 step; a full sweep every
# 20th poll catches window resizes. Confidences stay exact full-res
# values. No always_scales: no hoops logic keys on sub-threshold
# confidence levels. Validated on 1207 recorded polls: 1199 bit-identical
# to the full sweep, the rest cross-window-size simulation artifacts
# (scripts/validate_hoops_scale_lock.py).
#
# find_rim stays on the full sweep: it runs between shots and on the hoop
# sampler's throttle, not on every tick.
_PLATFORM_MATCHER = ScaleLockMatcher()


# The rim template's upper half: the orange ring, the net's top and a piece of
# the backboard. A low hoop hangs past the window's bottom edge, where the
# whole template drops to 0.45-0.55 and lands up to 20px off; this part still
# matches at 0.99 (425 frames, 2026-12-30).
RIM_TOP_ROWS = 30


def find_rim(
    frame: np.ndarray, threshold: float = 0.8
) -> tuple[tuple[int, int] | None, float, float]:
    """Find the rim and return the centre of the whole rim template, which can
    lie below the window's edge.

    Why rim-only and not the full structure: the pole between the rim and
    the playfield floor stretches with rim height, and multi-scale matching
    handles uniform scaling only. The rim sprite itself never deforms.

    The search starts at 40% of the width, not the middle: from score 10 the
    hoop slides, and a far-left hoop crosses the middle of the window.

    A visible rim matches at 0.96+; with the rim below the window the best
    match elsewhere reaches 0.70.
    """
    bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    template = _load("rim.png")
    corner, val, scale = match_multiscale(bgr, template[:RIM_TOP_ROWS], region=(w * 2 // 5, 0, w, h))
    if corner is None or val < threshold:
        return None, val, scale
    th, tw = (int(round(n * scale)) for n in template.shape[:2])
    return (corner[0] + tw // 2, corner[1] + th // 2), val, scale


def count_lives(frame: np.ndarray) -> int:
    """Red hearts under "Lives Left": 0 before the first make and after the
    last miss. shortcut: pixel box for the 960x572 window, scale it when the
    game is played at another size (`physics.fits_window` gates this)."""
    box = to_bgr(frame)[78:100, 840:925]
    red = (box[:, :, 2] > 180) & (box[:, :, 1] < 90) & (box[:, :, 0] < 90)
    n, _labels, stats, _centres = cv2.connectedComponentsWithStats(
        cv2.dilate(red.astype(np.uint8), np.ones((2, 2), np.uint8)))
    return sum(int(stats[i, cv2.CC_STAT_AREA]) > 40 for i in range(1, n))


def find_platform(
    frame: np.ndarray, threshold: float = 0.5
) -> tuple[tuple[int, int] | None, float]:
    """Find the character's platform in the left half of the frame, scale-invariant.

    Threshold lowered from 0.7 since multi-scale matching at off-tuned scales
    naturally peaks lower; 0.5 still discriminates the platform from background.
    """
    bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    template = _load("platform.png")
    center, val, _scale = _PLATFORM_MATCHER.match_center(bgr, template, region=(0, 0, w // 2, h))
    if val < threshold:
        return None, val
    return center, val


# Orange basketball. HSV bounds are deliberately broad (catches the ball even
# under different background colors); blob-area limits exclude both small noise
# and the merged ball+rim region (which would be larger than 2000px²).
BALL_HSV_LOWER = np.array([5, 120, 120])
BALL_HSV_UPPER = np.array([20, 255, 255])
BALL_MIN_AREA = 10  # lowered for motion-masked detection: only the ball's
                    # leading/trailing edge survives the motion filter (since
                    # the previous ball position was elsewhere and the rim is
                    # static), so the surviving blob is smaller than the raw
                    # color blob.
BALL_MAX_AREA = 2500


def find_game_over(
    frame: np.ndarray, threshold: float = 0.7
) -> tuple[bool, float]:
    """Detect the end-of-trial 'Game over!' screen via multi-scale template match."""
    return banner_visible(frame, _templates.optional(ASSETS / "game_over.png"), threshold)


def find_game_prompt(
    frame: np.ndarray, threshold: float = 0.5
) -> tuple[bool, float]:
    """Detect the 'Make a shot to start the game!' prompt that appears before
    the game has begun. While this is on screen, the next click only dismisses
    the prompt; it doesn't count toward score. Lowered threshold (0.5) since
    multi-scale matching peaks lower at off-tuned scales and a missed detection
    here causes a false-positive MAKE on the wake-up click.
    """
    return banner_visible(frame, _templates.optional(ASSETS / "game_prompt.png"), threshold)


def track_ball_to_hoop(shot_dir: Path, hoop_x: int, max_frames: int = 32) -> list[tuple[float, float]]:
    """Centres (x, y) of the whole ball in a shot's flight frames, from the
    launch until it nears the hoop. Unlike find_ball it needs no motion mask,
    since nothing else orange is in that part of the screen, so the centre is
    exact to about a pixel. Skips frames where the title bar or the search
    edge clips the ball."""
    x0, y0, x1 = 160, 33, hoop_x - 60
    balls = []
    for path in sorted(shot_dir.glob("flight_*.png"))[:max_frames]:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        hsv = cv2.cvtColor(frame[y0:560, x0:x1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([3, 110, 100]), np.array([24, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _labels, stats, _centres = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        x, y, w, h, area = max(stats[1:], key=lambda s: s[4])
        if area < 600 or not (28 <= w <= 50 and 28 <= h <= 50):
            continue
        if x < 2 or y < 2 or x + w > mask.shape[1] - 2:
            continue
        balls.append((float(x + w / 2 + x0), float(y + h / 2 + y0)))
    return balls


def find_ball(
    frame: np.ndarray,
    search_x0: int,
    search_y0: int,
    search_x1: int,
    search_y1: int,
    prev_frame: np.ndarray | None = None,
    motion_threshold: float = 12.0,
) -> tuple[int, int] | None:
    """HSV-mask for orange in airspace, optionally restricted to MOVING pixels.

    The static rim/backboard is also orange, so the prior HSV-only detection
    was finding the rim's centroid as the "ball." Passing prev_frame masks the
    color result by frame-to-frame motion: only pixels that are orange AND
    changed between this frame and the previous one count. Result: rim is
    filtered out automatically since it doesn't move; only the airborne ball
    survives both filters.

    Returns ball center (x, y) in the full frame, or None.
    """
    # Without a prev_frame for motion-masking, the orange rim itself passes
    # the color filter and gets returned as the ball — a false positive that
    # makes the rescue click on the rim instead of the ball. Require motion
    # info before reporting any detection.
    if prev_frame is None:
        return None

    bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    x0 = max(0, search_x0)
    y0 = max(0, search_y0)
    x1 = min(w, search_x1)
    y1 = min(h, search_y1)
    if x1 <= x0 or y1 <= y0:
        return None

    crop = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    color_mask = cv2.inRange(hsv, BALL_HSV_LOWER, BALL_HSV_UPPER)

    prev_bgr = cv2.cvtColor(prev_frame, cv2.COLOR_BGRA2BGR)
    if prev_bgr.shape != bgr.shape:
        return None
    prev_crop = prev_bgr[y0:y1, x0:x1]
    diff = cv2.absdiff(crop, prev_crop).astype(np.float32).mean(axis=2)
    motion_mask = (diff > motion_threshold).astype(np.uint8) * 255
    mask = cv2.bitwise_and(color_mask, motion_mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < BALL_MIN_AREA or area > BALL_MAX_AREA:
            continue
        if area > best_area:
            best_area = area
            best = c
    if best is None:
        return None
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"]) + x0
    cy = int(M["m01"] / M["m00"]) + y0
    return (cx, cy)
