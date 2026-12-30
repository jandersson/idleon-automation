"""Parse the darts wind panel into numeric (speed, angle, wind_x, wind_y).

The panel (located by the wind region in regions.json) shows "Wind:" plus
either "None" or "<N> mph" in blue text and a blue arrow sprite whose
orientation is the wind direction (full 2D — observed angles span the
right semicircle and the verticals).

Parsing (#41 step 2):
- speed: digit-template OCR (the score reader's machinery) on the
  bottom-left sub-crop, which holds "<N> mph" — the leading matched
  digits are the speed; the unmatched trailing components are 'mph'.
- direction: the arrow lives in the right half. Its chevron base corners
  are the pixels FARTHEST from the blue blob's centroid (the wide base
  out-distances the tip), so the pointing direction is the centroid→
  farthest-cluster vector flipped 180°. Validated against hand-readable
  archived states (clean RIGHT and straight DOWN both agree); accuracy
  ~±10°, i.e. sub-mph error on the components.
- encoding: wind_x = speed·cosθ, wind_y = speed·sinθ in SCREEN
  convention (y positive = down, matching platform_vy and everything
  else in the repo). Speed is recoverable as the vector norm. Calm
  ("None", no arrow pixels) → (0, None, 0.0, 0.0).

The bot only uses this when `physics.read_wind` can't read the panel. That one
also knows the orange arrow (18 mph and up), which reads as calm here.
"""
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.regions import get_region
from common.score_template_ocr import extract_digit_components, load_templates, match_digit

_HERE = Path(__file__).parent
WIND_SAMPLES_DIR = _HERE / "assets" / "wind_samples"
_TEMPLATES_DIR = _HERE / "assets" / "digit_templates"
_templates = None

# HSV bounds for the arrow / speed text. The game colors the wind UI by
# tier: blue at the speeds seen through 9 mph, pink from 10 mph (first
# observed 2026-06-10, session 20:44 — the pink arrow read as calm under
# a blue-only mask and a 21-streak died to an unlogged 10 mph headwind).
# Mask is the union of all observed tier colors.
_WIND_COLOR_RANGES = [
    ((85, 80, 120), (115, 255, 255)),   # blue (<= 9 mph)
    ((130, 50, 150), (165, 255, 255)),  # pink (>= 10 mph; measured H 137-155)
]
_MIN_ARROW_PX = 50


def _wind_color_mask(hsv: np.ndarray) -> np.ndarray:
    mask = None
    for lo, hi in _WIND_COLOR_RANGES:
        m = cv2.inRange(hsv, lo, hi)
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    return mask


def parse_wind(panel_bgr: np.ndarray | None):
    """Parse a wind-panel crop. Returns (speed_mph, angle_deg, wind_x,
    wind_y):
      calm            -> (0, None, 0.0, 0.0)
      parsed          -> (int, float, float, float)
      unparseable     -> (None, None, None, None)  (crop missing/garbled)
    angle_deg is screen-convention: 0 = blowing right, +90 = down.
    """
    global _templates
    if panel_bgr is None or panel_bgr.size == 0:
        return None, None, None, None
    h, w = panel_bgr.shape[:2]

    # Arrow presence / direction from the right half.
    arrow = panel_bgr[:, int(w * 0.52):]
    hsv = cv2.cvtColor(arrow, cv2.COLOR_BGR2HSV)
    colored = _wind_color_mask(hsv)
    ys, xs = np.nonzero(colored)
    if len(xs) < _MIN_ARROW_PX:
        return 0, None, 0.0, 0.0  # "Wind: None"

    # Speed from the bottom-left sub-crop.
    if _templates is None:
        _templates = load_templates(_TEMPLATES_DIR)
    speed_crop = panel_bgr[int(h * 0.42):, :int(w * 0.52)]
    gray = cv2.cvtColor(speed_crop, cv2.COLOR_BGR2GRAY)
    digits = []
    for patch, _bbox in extract_digit_components(gray):
        d = match_digit(patch, _templates)
        if d is None:
            break  # first non-digit = the 'mph' letters
        digits.append(d)
    if not digits:
        return None, None, None, None
    speed = int("".join(str(d) for d in digits))

    # Direction. Geometry: centroid -> farthest-pixel cluster is the
    # chevron BASE (the wide end out-distances the tip), so the sprite's
    # tip points the opposite way. Empirically (backfill validation,
    # n=247 correct-pass throws) the wind BLOWS along the base direction,
    # i.e. opposite the tip: with that sign both physics checks agree —
    # wind_y vs arc height responds the right way, and the tip-rightward
    # states behave as the headwinds that cut hit rate 96% -> 82%. (Most
    # likely the sprite shows the wind's source, meteorological-style;
    # either way the features below are the empirically-validated FLOW
    # direction, which is what the model needs.)
    cx, cy = xs.mean(), ys.mean()
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    idx = np.argsort(d2)[-max(8, len(xs) // 20):]
    ang = math.degrees(math.atan2(ys[idx].mean() - cy, xs[idx].mean() - cx))
    rad = math.radians(ang)
    return speed, ang, speed * math.cos(rad), speed * math.sin(rad)


def describe_wind(speed, angle, wind_x, wind_y) -> str:
    """parse_wind's result for the log."""
    if speed is None:
        return "unreadable"
    if speed == 0:
        return "calm"
    return f"{speed} mph @ {angle:+.0f}° -> components ({wind_x:+.1f}, {wind_y:+.1f})"


def crop_wind(frame_bgra) -> np.ndarray | None:
    """BGR crop of the picked wind region, or None when it isn't picked."""
    bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    h_img, w_img = bgr.shape[:2]
    region = get_region(_HERE, "wind", w_img, h_img)
    if region is None:
        return None
    x0 = max(0, region["left"])
    y0 = max(0, region["top"])
    x1 = min(w_img, region["left"] + region["width"])
    y1 = min(h_img, region["top"] + region["height"])
    return bgr[y0:y1, x0:x1]


def wind_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Mean pixel diff of two wind crops; 255 when their shapes differ."""
    if a.shape != b.shape:
        return 255.0
    return float(cv2.absdiff(a, b).astype(np.float32).mean())


def match_or_save_wind_sample(
    wind_crop: np.ndarray | None, seen: list, threshold: float,
) -> str | None:
    """Return the name of the saved wind sample this crop matches (diff
    below `threshold`), saving it as a new sample first when the state
    hasn't been seen before.

    `seen` holds (name, image) pairs and is mutated in place. The name is
    what log_throw records as wind_sample — without it the throws table
    can't answer "what does wind state X do to landing_x", which is the
    input the wind-conditioned release predictor needs (the column was
    silently NULL on every throw before 2026-06-10).

    Returns None when there's no wind crop (wind region not picked).
    """
    if wind_crop is None or wind_crop.size == 0:
        return None
    for name, ref in seen:
        if wind_diff(wind_crop, ref) < threshold:
            return name
    WIND_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # Index suffix: the bare %H%M%S stamp collided (and silently
    # overwrote) when two new states arrived within one second.
    stamp = datetime.now().strftime("%H%M%S")
    name = f"sample_{stamp}_{len(seen):03d}.png"
    cv2.imwrite(str(WIND_SAMPLES_DIR / name), wind_crop)
    seen.append((name, wind_crop))
    return name


def load_wind_samples() -> list[tuple[str, np.ndarray]]:
    """The (name, image) pairs saved so far."""
    samples = []
    for p in sorted(WIND_SAMPLES_DIR.glob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            samples.append((p.name, img))
    return samples
