"""The darts minigame's own rules, and a planner that picks the click time.

The formulas are read from the game's script, not fitted to throws;
docs/darts_physics.md has them and how well they replay recorded throws.

The arm swings on the game clock (65 degrees per second), faster and wider
with every hit. That clock moves once every 20 ms, so the arm stands still in
between, and every click within one such tick throws at the same angle. The
dart leaves at once, along the arm's angle and at a fixed speed; gravity and
the wind bend its path. The height at which it reaches the board decides the
points.

Coordinates are window px, angles are degrees with + pointing down.

shortcut: pixel constants are for the 960x572 game window, scale them when
the game is played at another size (`fits_window` gates this).
"""
import functools
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from common.score_template_ocr import load_templates
from common.templates import TemplateCache

_ASSETS = Path(__file__).parent / "assets"
_PLATFORM = _ASSETS / "platform.png"
_ARROW = _ASSETS / "wind_arrow.png"
_DIGITS = _ASSETS / "digit_templates"
_templates = TemplateCache()

CLOCK = 65.0                     # game clock, degrees per second
TICK_S = 0.02                    # it moves this often
TITLE_BAR = 32
SPEED = 5.2                      # px per 10 ms tick
GRAVITY = 0.033                  # px per tick^2
WIND_X, WIND_Y = 1 / 600, 1 / 750  # px per tick^2 for each mph
BOARD_X = 916
BOARD_TOP, BOARD_BOTTOM = 89 + TITLE_BAR, 495 + TITLE_BAR
# Wires between the stripes, top to bottom: gray, tan, green, red, green, tan, gray.
WIRES = np.array([161, 220, 272, 312, 364, 423]) + TITLE_BAR
RING = np.array([0, 1, 2, 3, 2, 1, 0])  # per stripe, 3 = red
RED_Y = (WIRES[2] + WIRES[3]) / 2
# Hits after which gray, then tan, count as a miss.
GRAY_BUSTS_AT, TAN_BUSTS_AT = 10, 26

# What a throw is worth to the planner. Red pays 5 and every third one in a
# row adds 5 points and a life. A miss costs a life.
_RING_WORTH = np.array([1.0, 2.0, 3.0, 8.0])
_MISS_WORTH = -8.0

# The platform template is the plank's lower half, which the feet never cover;
# its corner sits this far from the platform's.
_TEMPLATE_DX, _TEMPLATE_DY = 6, 11
_SEARCH = (250, 760)             # rows from, columns to
PLATFORM_MIN_CONF = 0.9

# Wind panel. With about 30 lives the row of hearts grows over it, from this row down.
_HEARTS_TOP = 68
_DIGITS_TOP = 61
_ARROW_BOX = (31, 84, 555, 608)  # rows, columns
_ARROW_POINTS = -7.7             # where the arrow in wind_arrow.png points
_ARROW_MIN_MATCH = 0.8

# Arm pivot from the platform's corner, and the ring only the dart reaches.
_PIVOT_X, _PIVOT_Y = 65, -42
_RING_IN, _RING_OUT = 50, 72
TIP_TILT = -6.4                  # the dart's tip as seen from the pivot, minus the arm's angle
# Tracked dart tips sit this far from the game's own position (measured, calm air).
_TRACK_DX, _TRACK_DY = 3.3, 1.3

DEFAULT_DELAY_S = 0.021          # click -> throw, the same in every recorded game
NEXT_TICK = 0.04                 # chance that a click lands in the tick before, or after
HEIGHT_SPREAD_PX = 4.0           # wind reading and the rest


def fits_window(width: int, height: int) -> bool:
    return abs(width - 960) <= 2 and abs(height - 572) <= 2


def find_platform(bgr: np.ndarray) -> tuple[tuple[int, int] | None, float]:
    """Top-left corner of the thrower's platform."""
    top, right = _SEARCH
    result = cv2.matchTemplate(bgr[top:, :right], _templates.required(_PLATFORM), cv2.TM_CCOEFF_NORMED)
    _, conf, _, (x, y) = cv2.minMaxLoc(result)
    if conf < PLATFORM_MIN_CONF:
        return None, conf
    return (x - _TEMPLATE_DX, y + top - _TEMPLATE_DY), conf


def read_arm(bgr: np.ndarray, platform: tuple[int, int]) -> float | None:
    """The arm's angle from the held dart's pale tip; None when no dart is held."""
    cx, cy = platform[0] + _PIVOT_X, platform[1] + _PIVOT_Y
    x0, y0 = cx - 5, cy - 75
    box = bgr[y0:cy + 60, x0:cx + 75].astype(np.int16)
    ys, xs = np.mgrid[y0:y0 + box.shape[0], x0:x0 + box.shape[1]]
    r = np.hypot(xs - cx, ys - cy)
    pale = (box.max(axis=2) - box.min(axis=2) < 35) & (box.min(axis=2) > 120)
    tip = pale & (r > _RING_IN) & (r < _RING_OUT)
    if tip.sum() < 15:
        return None
    return math.degrees(math.atan2((ys[tip] - cy).mean(), (xs[tip] - cx).mean())) - TIP_TILT


def _arrow_shades(crop: np.ndarray) -> np.ndarray:
    """0 for the background, 1 for the arrow's strong-coloured tail up to 2 for
    its pale head. The arrow is blue below 10 mph, pink below 18, then orange,
    and always brighter than the panel."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pale = np.clip((200 - hsv[..., 1].astype(np.float32)) / 100, 0, 1)
    return np.where(hsv[..., 2] > 125, 1 + pale, 0).astype(np.float32)


def _unit(rows: np.ndarray) -> np.ndarray:
    rows = rows - rows.mean(axis=1, keepdims=True)
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)


@functools.cache
def _turned_arrows() -> np.ndarray:
    """The part above the hearts of an arrow pointing each way, one row per degree."""
    ref = _arrow_shades(_templates.required(_ARROW))
    r = ref.shape[0] // 2
    turned = [cv2.warpAffine(ref, cv2.getRotationMatrix2D((r, r), _ARROW_POINTS - a, 1), ref.shape[::-1])
              for a in range(360)]
    return _unit(np.array([t[:_HEARTS_TOP - _ARROW_BOX[0]].ravel() for t in turned]))


@functools.cache
def _digit_tops() -> dict[bytes, int]:
    """Digits by the part of them above the hearts."""
    return {_trimmed(t[:_HEARTS_TOP - _DIGITS_TOP] > 0): d for d, t in load_templates(_DIGITS).items()}


def _trimmed(bits: np.ndarray) -> bytes:
    cols = np.flatnonzero(bits.any(axis=0))
    bits = bits[:, cols[0]:cols[-1] + 1]
    return bytes([bits.shape[1]]) + np.packbits(bits).tobytes()


def _read_speed(bgr: np.ndarray) -> int | None:
    """The panel's mph. Bonus lives grow the row of hearts over the lower part
    of the digits, so only the part above it counts."""
    bits = cv2.cvtColor(bgr[_DIGITS_TOP:_HEARTS_TOP, 485:555], cv2.COLOR_BGR2GRAY) > 100
    filled = np.flatnonzero(np.diff(np.concatenate([[False], bits.any(axis=0), [False]]).astype(np.int8)))
    digits = ""
    for x0, x1 in zip(filled[::2], filled[1::2]):
        digit = _digit_tops().get(_trimmed(bits[:, x0:x1]))
        if digit is None:
            break  # the "mph"
        digits += str(digit)
    return int(digits) if digits else None


def read_wind(bgr: np.ndarray) -> tuple[float, float] | None:
    """The wind in mph to the right and down; None when the panel can't be
    read. It blows the way the arrow points."""
    y0, y1, x0, x1 = _ARROW_BOX
    seen = _arrow_shades(bgr[y0:_HEARTS_TOP, x0:x1])
    speed = _read_speed(bgr)
    if (seen > 0).sum() < 50:
        return (0.0, 0.0) if speed is None else None  # "Wind: None"
    match = _turned_arrows() @ _unit(seen.reshape(1, -1))[0]
    angle = int(match.argmax())
    if speed is None or match[angle] < _ARROW_MIN_MATCH:
        return None
    mph = speed - 0.5  # the panel rounds up
    return mph * math.cos(math.radians(angle)), mph * math.sin(math.radians(angle))


class Swing(NamedTuple):
    """angle = amp * sin(speed * t + phase) - 20, t in time.time() seconds. The
    arm is only ever at the angles of the middles of the clock's ticks."""
    amp: float
    speed: float                 # degrees per second
    phase: float                 # degrees
    rms: float
    hits: int
    tick: float                  # the middle of one tick

    def at(self, t):
        return self.amp * np.sin(np.radians(self.speed * t + self.phase)) - 20


def swing_motion(hits: int) -> tuple[float, float]:
    """(amplitude, degrees per second of its sine) after `hits` hits."""
    speed = 1.5 + (2.1 + max(0.0, (hits - 50) / 75)) * hits / (hits + 25)
    return 38 + 15 * hits / (hits + 30), speed * CLOCK


def fit_swing(samples: list[tuple[float, float]], hits: int) -> Swing:
    """Best phase and ticks for (time, angle) samples of an arm whose motion is known."""
    t0 = samples[0][0]
    t = np.array([s[0] for s in samples]) - t0
    a = np.array([s[1] for s in samples])
    amp, speed = swing_motion(hits)
    phases = np.arange(0.0, 360.0)
    wave = amp * np.sin(np.radians(speed * t[None, :] + phases[:, None])) - 20
    # A stalled screen shows the arm where it was a moment ago: leave out the
    # worst quarter.
    kept = max(4, len(a) * 3 // 4)
    off = np.sort((wave - a) ** 2, axis=1)[:, :kept]
    phase = float(phases[off.mean(axis=1).argmin()])

    # When a smooth arm would be at the angle each sample shows: up to half a
    # tick from when it was seen, and that averages out.
    shown = np.degrees(np.arcsin(np.clip((a + 20) / amp, -1, 1)))
    for _ in range(2):
        turn = speed * t + phase
        there = np.where(np.cos(np.radians(turn)) < 0, 180 - shown, shown)
        early = ((there - turn + 180) % 360 - 180) / speed
        near = np.abs(early) < 0.8 * TICK_S
        weight = near * np.cos(np.radians(there)) ** 2 + 1e-9  # the turns of the swing tell nothing
        shift = float(np.average(early * near, weights=weight))
        phase += speed * shift
        early -= shift
    # Those moments are whole ticks apart.
    moments = t + early
    circle = np.average(np.exp(2j * np.pi * moments / TICK_S), weights=weight)
    tick = float(np.angle(circle)) / (2 * np.pi) * TICK_S
    seen = np.where(near, tick + TICK_S * np.rint((moments - tick) / TICK_S), t)
    miss = np.sort((amp * np.sin(np.radians(speed * seen + phase)) - 20 - a) ** 2)[:kept]
    return Swing(amp, speed, (phase - speed * t0) % 360, float(np.sqrt(miss.mean())), hits, t0 + tick)


def count_hits(samples: list[tuple[float, float]], most: int = 1500) -> Swing | None:
    """The swing of a game that was already running: its speed and width tell
    how many hits were made. None when nothing fits well."""
    some = samples[::max(1, len(samples) // 100)]  # every hit count is tried, and 100 frames tell them apart
    best = min((fit_swing(some, h) for h in range(most)), key=lambda s: s.rms)
    return best if best.rms < 1.0 else None


def fly(platform: tuple[int, int], angle, wind: tuple[float, float], ticks: int = 700):
    """Paths of darts thrown at `angle` (scalar or array): (x, y), one row per tick."""
    a = np.radians(np.atleast_1d(np.asarray(angle, float)))
    x = np.full(len(a), platform[0] + 117.0)
    y = platform[1] + 72 * np.sin(a) - 56
    vx, vy = SPEED * np.cos(a), SPEED * np.sin(a)
    xs, ys = [x], [y]
    for _ in range(ticks):
        x, y = x + vx, y + vy
        vy = vy + GRAVITY + wind[1] * WIND_Y
        vx = np.maximum(1.0, vx + wind[0] * WIND_X)
        xs.append(x)
        ys.append(y)
        if (x >= BOARD_X).all():
            break
    return np.array(xs), np.array(ys)


def landing_heights(platform: tuple[int, int], angles: np.ndarray, wind: tuple[float, float]) -> np.ndarray:
    """Height at which each dart reaches the board; far below it if it never does."""
    xs, ys = fly(platform, angles, wind)
    there = xs >= BOARD_X
    first = there.argmax(axis=0)
    y = ys[first, np.arange(len(angles))]
    return np.where(there.any(axis=0), y, 9999.0)


def ring_at(y: float, hits: int) -> int | None:
    """0 gray, 1 tan, 2 green, 3 red; None for a miss (off the board or bust)."""
    if not BOARD_TOP <= y <= BOARD_BOTTOM:
        return None
    ring = int(RING[np.searchsorted(WIRES, y, side="right")])
    return ring if ring >= (hits >= GRAY_BUSTS_AT) + (hits >= TAN_BUSTS_AT) else None


def _worth(hits: int) -> np.ndarray:
    """What landing at each window row is worth, blurred by the height spread."""
    rows = np.arange(0, 1000)
    rings = [ring_at(float(y), hits) for y in rows]
    worth = np.array([_MISS_WORTH if r is None else _RING_WORTH[r] for r in rings])
    for wire in WIRES:  # a dart that meets a wire bounces off one time in ten
        near = np.abs(rows - wire) < 2
        worth[near] = 0.9 * worth[near] + 0.1 * _MISS_WORTH
    k = np.exp(-0.5 * (np.arange(-12, 13) / HEIGHT_SPREAD_PX) ** 2)
    return np.convolve(np.pad(worth, 12, mode="edge"), k / k.sum(), mode="valid")


class Plan(NamedTuple):
    click_at: float
    worth: float
    angle: float
    height: float                # where the dart should reach the board


def plan_throw(swing: Swing, platform: tuple[int, int], wind: tuple[float, float],
               start: float, horizon: float, delay: float) -> Plan:
    """The tick to throw in, with the click in [start, start + horizon], worth
    most on average. The click goes to its middle, as far as possible from the
    ticks around it."""
    angles = np.arange(-20 - swing.amp - 0.5, -20 + swing.amp + 0.5, 0.25)
    heights = landing_heights(platform, angles, wind)
    first = math.ceil((start + delay - swing.tick) / TICK_S)
    ticks = swing.tick + TICK_S * (first + np.arange(-1, int(horizon / TICK_S) + 2))
    y = np.interp(swing.at(ticks), angles, heights)
    worth = _worth(swing.hits)[np.clip(np.rint(y), 0, 999).astype(int)]
    expected = np.convolve(worth, [NEXT_TICK, 1 - 2 * NEXT_TICK, NEXT_TICK], mode="valid")
    i = int(np.argmax(expected - 0.05 * TICK_S * np.arange(len(expected))))
    t = float(ticks[i + 1])
    return Plan(t - delay, float(expected[i]), float(swing.at(t)), float(y[i + 1]))


def track_dart(before: np.ndarray, frames: list[np.ndarray], platform: tuple[int, int]) -> list[tuple[float, float]]:
    """The flying dart's tip in each frame that shows it, in game position."""
    x0, x1, y0 = platform[0] + 105, 919, 92
    still = before[y0:, x0:x1]
    tips, last = [], 0
    for frame in frames:
        moved = (cv2.absdiff(frame[y0:, x0:x1], still).max(axis=2) > 28).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(moved, np.ones((5, 5), np.uint8)))
        best = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], default=None)
        if best is None or stats[best, cv2.CC_STAT_AREA] < 250 or stats[best, cv2.CC_STAT_WIDTH] < 45:
            continue
        ys, xs = np.nonzero((labels == best) & (moved > 0))
        tip = xs.max()
        if xs.min() <= 1 or tip + x0 >= 850 or tip + x0 <= last + 5:
            continue  # still leaving the hand, near the board's darts, or a repeated frame
        last = tip + x0
        tips.append((float(last - _TRACK_DX), float(ys[xs >= tip - 2].mean() + y0 - _TRACK_DY)))
    return tips


class Thrown(NamedTuple):
    angle: float
    height: float                # where it reached the board, 9999 if it didn't
    wind: tuple[float, float]
    rms: float


def fit_throw(tips: list[tuple[float, float]], platform: tuple[int, int], wind: tuple[float, float]) -> Thrown | None:
    """The angle a dart left at, from its path. The wind may move a little from
    the panel's reading, which is rounded. None when the path doesn't fit."""
    if len(tips) < 6:
        return None
    tx, ty = np.array(tips).T

    def error(q):
        xs, ys = fly(platform, q[0], (q[1], q[2]))
        off = np.interp(tx, xs[:, 0], ys[:, 0]) - ty
        return np.append(off, [(q[1] - wind[0]) / 3, (q[2] - wind[1]) / 3])

    grid = np.arange(-75.0, 35.0, 3.0)
    first = min(grid, key=lambda a: float((error((a, *wind)) ** 2).sum()))
    fit = least_squares(error, [first, *wind], diff_step=1e-3)
    rms = float(np.sqrt(np.mean(fit.fun[:-2] ** 2)))
    if rms > 2.0:
        return None
    angle, wx, wy = (float(v) for v in fit.x)
    return Thrown(angle, float(landing_heights(platform, np.array([angle]), (wx, wy))[0]), (wx, wy), rms)


def measure_delay(swing: Swing, click_at: float, angle: float) -> float | None:
    """Seconds from the click to the middle of the tick the dart was thrown in.
    None when no tick near the click has that angle, or two have."""
    middle = swing.tick + TICK_S * round((click_at + DEFAULT_DELAY_S - swing.tick) / TICK_S)
    ticks = middle + TICK_S * np.arange(-2, 3)
    off = np.abs(swing.at(ticks) - angle)
    best, second = np.argsort(off)[:2]
    if off[best] > 0.6 or off[second] < off[best] + 0.5:
        return None
    return float(ticks[best] - click_at)
