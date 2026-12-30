"""The hoops minigame's own rules, and a planner that picks the click time.

The formulas are read from the game's script, not fitted to shots. Offsets
between game and window pixels, and the jump height, are measured from
recorded flights. docs/hoops_findings.md ("The game's own physics") has the
derivation and how well it replays past shots.

Everything runs on one game clock of 65 degrees per second:

    platform y   sin(1.1 T), always
    platform x   cos(1.1 T), from score 20
    hoop x       sin(f T), from score 10
    hoop y       cos(g T), from score 30

A click starts a jump. The ball leaves 0.5 s later with a fixed sideways
speed; its height follows the platform 0.4 s before release, and its upward
speed follows the bob's phase at release.

shortcut: pixel constants are for the 960x572 game window, scale them when
the game is played at another size (`fits_window` gates this).
"""
import math
from typing import NamedTuple

import numpy as np

CLOCK = math.radians(65.0)       # game clock, rad/s
BOB_W = 1.1 * CLOCK
BOB_AMP = 110.0
TICK_S = 0.01                    # the game's physics step

# Rim template centre minus the hoop sprite's corner, window px.
HOOP_DX, HOOP_DY = 64.5, 150.0
# Platform template centre minus the game's platform y.
PLATFORM_DY = 65.0
BALL_R = 21.0                    # ball sprite corner to its centre
TITLE_BAR = 32.0

LAUNCH_X = 122.0                 # ball sprite corner at release
LAUNCH_VX = 3.9                  # px per tick
GRAVITY = 0.069                  # px per tick^2
# Ball corner above the platform at release: player height, ball height, and
# the jump's 73 px (measured).
LAUNCH_RISE = 49.0 + 97.0 + 73.0
JUMP_S = 0.4                     # the player leaves the platform this long before release

# (x, y) from the hoop sprite's corner, in the game's test order: the net,
# the right rim, the backboard's top, the left rim.
_NET, _RIM_R, _BOARD_TOP, _RIM_L = (39, 113), (78, 90), (88, 4), (4, 90)

DEFAULT_DELAY_S = 0.55           # click -> release, until shots have measured it

STEP_S = 0.02                    # click times tried
AIM_SLOP_PX = 3                  # a shot must also score with the hoop this far off
SAFE_MAKE_STEPS = 10             # margins beyond these don't make a shot better
SAFE_SWISH_STEPS = 7


def fits_window(width: int, height: int) -> bool:
    return abs(width - 960) <= 2 and abs(height - 572) <= 2


class Sine(NamedTuple):
    """centre + amp * sin(w * t + phase), t in time.time() seconds."""
    centre: float
    amp: float
    w: float
    phase: float
    rms: float = 0.0

    def at(self, t: float) -> float:
        return self.centre + self.amp * math.sin(self.w * t + self.phase)


def still(value: float) -> Sine:
    return Sine(value, 0.0, 0.0, 0.0)


def fit_sine(samples: list[tuple[float, float]], w: float, amp: float) -> Sine:
    """Best centre and phase for (time, value) samples of a sine whose speed
    and amplitude are known. Knowing both keeps the fit stable when the
    samples cover less than half a period."""
    t = np.array([s[0] for s in samples])
    v = np.array([s[1] for s in samples], float)
    t0 = t[0]
    phases = np.arange(0.0, 2 * math.pi, 0.01)
    wave = amp * np.sin(w * (t - t0)[None, :] + phases[:, None])
    centres = (v - wave).mean(axis=1)
    rms = np.sqrt(((v - wave - centres[:, None]) ** 2).mean(axis=1))
    i = int(rms.argmin())
    return Sine(float(centres[i]), amp, w, float(phases[i] - w * t0), float(rms[i]))


def hoop_x_motion(score: int) -> tuple[float, float]:
    """(rad/s, px) of the hoop's sideways slide, which starts at score 10."""
    grow = score / (score + 40)
    return (0.5 + grow * 2.1) * CLOCK, 40 + grow * 50


def hoop_y_motion(score: int) -> tuple[float, float]:
    """(rad/s, px) of the hoop's vertical slide, which starts at score 30."""
    grow = score / (score + 40)
    return (0.3 + grow * 2.4) * CLOCK, 30 + grow * 40


def launch(bob: Sine, click_t: float, delay: float, moving_x: bool) -> tuple[float, float, float]:
    """Ball corner (x, y) in game px and vertical speed at release."""
    release = bob.w * (click_t + delay) + bob.phase
    y = bob.at(click_t + delay - JUMP_S) - PLATFORM_DY - LAUNCH_RISE
    x = LAUNCH_X + (50 * math.cos(release) if moving_x else 0.0)
    return x, y, 0.7 * math.cos(release) - 2.9


def simulate(x: float, y: float, vy: float, hoop_x: Sine, hoop_y: Sine,
             release_t: float, dx: float = 0.0) -> tuple[int, float]:
    """Fly the ball. Returns (points, seconds): 0 on a miss, 1 on a make,
    2 when it touched neither rim nor backboard first."""
    vx, clean = LAUNCH_VX, True
    for n in range(500):
        t = release_t + n * TICK_S
        hx = hoop_x.at(t) - HOOP_DX + dx
        hy = hoop_y.at(t) - HOOP_DY
        vy += GRAVITY
        cx, cy = x + vx + BALL_R, y + vy + BALL_R
        hit = None
        for point in (_NET, _RIM_R, _BOARD_TOP, _RIM_L):
            px, py = hx + point[0], hy + point[1]
            if (cx - px) ** 2 + (cy - py) ** 2 < 625 and not (point is _BOARD_TOP and vy < 0):
                hit = point
                break
        if hit is _NET:
            return (2 if clean else 1), n * TICK_S
        if hit is not None:
            towards = 90 - math.degrees(math.atan2(px - cx, py - cy))
            speed = 0.58 * max(2.0, math.hypot(vx, vy))
            out = 2 * towards + 180 - math.degrees(math.atan2(vy, vx))
            if hit is _RIM_R:
                out = min(out, 260.0)
            x = px - 25 * math.cos(math.radians(towards)) - BALL_R
            y = py - 25 * math.sin(math.radians(towards)) - BALL_R
            vx = speed * math.cos(math.radians(out))
            vy = speed * math.sin(math.radians(out))
            if towards > 0 or hit is _BOARD_TOP:
                clean = False
        elif vx > 0 and x + vx > hx + 39 and x < hx + 40 and hy - 25 < y < hy + 100:
            clean = False    # backboard
            x = hx + 40
            y += vy
            vx *= -0.84
        elif y > 600:
            break
        else:
            x += vx
            y += vy
    return 0, n * TICK_S


class Plan(NamedTuple):
    click_at: float
    points: int
    margin_s: float     # how early or late the click may be and still score
    arrival_x: float    # where the rim will be when the ball drops in


def _margins(ok: list[bool]) -> list[int]:
    """Steps from each entry to the nearest failing one; the ends count as failing."""
    left, run = [], 0
    for v in ok:
        run = run + 1 if v else 0
        left.append(run)
    run = 0
    for i in range(len(ok) - 1, -1, -1):
        run = run + 1 if ok[i] else 0
        left[i] = min(left[i], run)
    return left


def plan_shot(bob: Sine, hoop_x: Sine, hoop_y: Sine, start: float, horizon: float,
              delay: float, moving_x: bool = False) -> Plan | None:
    """The first click time in [start, start + horizon] that scores with time
    to spare, preferring a clean 2-pointer; None when nothing scores."""
    times = [start + i * STEP_S for i in range(int(horizon / STEP_S))]
    slops = (0.0, -AIM_SLOP_PX, AIM_SLOP_PX)

    def worst(t: float) -> int:
        points = 2
        for dx in slops:
            points = min(points, simulate(*launch(bob, t, delay, moving_x), hoop_x, hoop_y, t + delay, dx)[0])
            if not points:
                break
        return points

    points = [worst(t) for t in times]
    make = _margins([p > 0 for p in points])
    swish = _margins([p == 2 for p in points])
    if not any(make):
        return None
    i = max(range(len(times)),
            key=lambda i: (min(make[i], SAFE_MAKE_STEPS), min(swish[i], SAFE_SWISH_STEPS), -i))
    t = times[i]
    flight = simulate(*launch(bob, t, delay, moving_x), hoop_x, hoop_y, t + delay)[1]
    return Plan(t, points[i], make[i] * STEP_S, hoop_x.at(t + delay + flight))


def measure_delay(balls: list[tuple[float, float]], bob: Sine, click_t: float, moving_x: bool = False,
                  max_rms: float = 6.0) -> float | None:
    """Seconds from click to release that best explain a flight, from the
    ball's centre (x, y) in window px before it reached the hoop. None when
    there are too few points or no delay fits."""
    if len(balls) < 6:
        return None
    bx = np.array([b[0] for b in balls])
    by = np.array([b[1] for b in balls])
    best = (math.inf, None)
    for delay in np.arange(0.40, 0.90, 0.005):
        x, y, vy = launch(bob, click_t, float(delay), moving_x)
        n = (bx - x - BALL_R) / LAUNCH_VX
        path = y + BALL_R + TITLE_BAR + vy * n + GRAVITY * n * (n + 1) / 2
        rms = float(np.sqrt(np.mean((path - by) ** 2)))
        best = min(best, (rms, float(delay)))
    return best[1] if best[0] <= max_rms else None
