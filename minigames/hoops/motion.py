"""Platform and hoop motion for the hoops bot, read from its sample buffers.

Pure functions over (timestamp, x, y) samples: bob period, velocities, the
20-make oval, and the launch states the platform is about to pass through.
"""
from collections import deque


def _estimate_bob_period_ms(
    samples: list[tuple[float, int, int]],
    min_prominence_px: int = 8,
    window: int = 5,
) -> int | None:
    """Mean ms between consecutive bob peaks in (timestamp, px, py) samples.

    Detects local maxima in the py series (largest y is the bottom of
    the bob, since y grows downward) and averages the time deltas
    between consecutive peaks. Returns None when fewer than 2 distinct
    peaks are visible — typically because the buffer is too short or
    the platform isn't moving (e.g. clamped at an extreme).

    `min_prominence_px` rejects spurious peaks created by detector
    jitter: a real peak must rise at least N px from the local minima
    on either side within `window` samples.
    """
    if len(samples) < 5:
        return None
    pys = [s[2] for s in samples]
    n = len(pys)
    peak_times: list[float] = []
    for i in range(1, n - 1):
        if pys[i] > pys[i - 1] and pys[i] >= pys[i + 1]:
            left = pys[max(0, i - window): i]
            right = pys[i + 1: min(n, i + window + 1)]
            left_min = min(left) if left else pys[i]
            right_min = min(right) if right else pys[i]
            prominence = pys[i] - max(left_min, right_min)
            if prominence >= min_prominence_px:
                peak_times.append(samples[i][0])
    if len(peak_times) < 2:
        return None
    deltas = [peak_times[k + 1] - peak_times[k] for k in range(len(peak_times) - 1)]
    return int(sum(deltas) / len(deltas) * 1000)


def _platform_velocity(
    samples: list[tuple[float, int, int]],
    window_s: float = 1.5,
    min_span_s: float = 0.2,
    axis: int = 2,
) -> float | None:
    """Platform vertical velocity (px/s, positive = downward) at the time
    of the newest sample, from the (timestamp, px, py) buffer.

    Least-squares slope of py over the samples inside `window_s` of the
    newest timestamp. The window is wide because the main loop's actual
    sample cadence is ~200-1000ms per tick (observed session 2026-06-09
    20:06 — fire-window diag showed 3-17 cycles per 3s), far slower than
    the 15-30ms the POLL_INTERVAL comment suggests; a 300ms window
    usually held a single sample and the helper always returned None.
    At 1.5s the window is still ~15% of the ~10s bob period, so the
    slope is a meaningfully local velocity.

    Requires at least 2 samples spanning at least `min_span_s` — slopes
    over shorter spans are dominated by the ±1-2px detector jitter.

    `axis` is the sample column the slope is taken over (2 = py, 1 = px).
    """
    if not samples:
        return None
    t_end = samples[-1][0]
    recent = [(s[0], s[axis]) for s in samples if t_end - s[0] <= window_s]
    if len(recent) < 2 or (recent[-1][0] - recent[0][0]) < min_span_s:
        return None
    n = len(recent)
    mean_t = sum(t for t, _ in recent) / n
    mean_v = sum(v for _, v in recent) / n
    denom = sum((t - mean_t) ** 2 for t, _ in recent)
    if denom == 0:
        return None
    return sum((t - mean_t) * (v - mean_v) for t, v in recent) / denom


def _platform_velocity_x(samples: list[tuple[float, int, int]]) -> float | None:
    """Platform HORIZONTAL velocity (px/s, positive = rightward) at the
    newest sample — the oval-phase counterpart of _platform_velocity, same
    least-squares slope but over px instead of py. ~0 during the fixed-x
    vertical bob; non-zero once the oval starts (#59)."""
    return _platform_velocity(samples, axis=1)


# 20-make oval phase (#59). After ~20 makes the shooting platform stops
# being a fixed-x vertical bobber and traces a clockwise oval, so its
# x-sample spread opens from ~0 to ~100px. make_prob (platform_y/vy, fixed
# x) can't satisfy its 1-D target there (fire-window -> 0%), so the bot
# stalls and false-bails at make ~20. These gate an oval "fire-to-collect"
# mode that keeps firing (logging the full 2-D platform state) instead of
# stalling, so the data for a 2-D aim model accrues.
OVAL_X_RANGE_PX = 40        # platform x-spread above this = oval phase


def _platform_x_range(range_samples) -> int:
    """Horizontal spread (max-min) of the buffered platform x samples."""
    xs = [p[1] for p in range_samples]
    return (max(xs) - min(xs)) if xs else 0


def _hoop_motion(
    hoop_samples,
) -> tuple[float | None, int | None, int | None, int | None]:
    """(hoop_vx, hoop_xmin, hoop_xmax, hoop_x_at_fire) from the
    (timestamp, hoop_x, hoop_y) rim buffer at the newest sample (#76).

    The hoop oscillates horizontally, but the aim locks hoop_x once at
    target-set and the ball is airborne ~1.5s more, so a moving hoop is
    elsewhere by arrival. These per-shot diagnostics quantify that:
    hoop_vx is the horizontal velocity (px/s, + = rightward) — the
    generic least-squares px-slope, reused from _platform_velocity_x;
    xmin/xmax the observed oscillation range; hoop_x_at_fire the freshest
    detected x, whose delta from the logged (target-set) hoop_x is the
    lining-up staleness. Instrumentation only — the aim is unchanged."""
    vx = _platform_velocity_x(list(hoop_samples)) if hoop_samples else None
    xmin = xmax = None
    if len(hoop_samples) >= 5:
        xs = [p[1] for p in hoop_samples]
        xmin, xmax = int(min(xs)), int(max(xs))
    x_at_fire = int(hoop_samples[-1][1]) if hoop_samples else None
    return vx, xmin, xmax, x_at_fire


def _platform_recently_moving(
    range_samples, n: int = 15, min_motion_px: int = 8
) -> bool:
    """Whether the platform has actually moved over the last `n` samples
    (x OR y spread above `min_motion_px`, i.e. beyond detector jitter).

    Guards oval-fire against an UNDETECTED game-over where find_platform
    false-positives on a now-static screen: the 200-deep buffer still holds
    real oval samples (wide spread) but nothing is moving, so without this
    `oval_active` would stay True, fire-to-collect would keep refreshing
    last_fired_at_ms, and the no-shot runaway bail would never arm (#59
    review). A live oval always has recent motion, so this never blocks it.
    Returns True when there aren't `n` samples yet (don't claim 'stuck')."""
    recent = list(range_samples)[-n:]
    if len(recent) < n:
        return True
    xs = [p[1] for p in recent]
    ys = [p[2] for p in recent]
    return (max(xs) - min(xs)) > min_motion_px or (max(ys) - min(ys)) > min_motion_px


def _oval_active(range_samples, min_samples: int = 40) -> bool:
    """True once the platform is tracing the post-20-make clockwise oval:
    its x samples have a sustained spread exceeding OVAL_X_RANGE_PX (the
    spread is ~0 during the fixed-x bob) AND the platform is still moving.

    Uses the 10th-90th percentile spread, NOT raw max-min: a single
    detector x-glitch (e.g. the 136->374 jump in the 2026-05-24 session)
    would blow up max-min and falsely trip oval-fire mode during normal
    play, since one outlier lingers in the 200-deep buffer. The real oval
    moves the platform across the whole x-range continuously, so the
    percentile spread is large; a lone outlier sits past the 90th pct and
    barely moves it. The recent-motion gate (see _platform_recently_moving)
    drops oval mode the moment the platform stops, so a stale buffer on an
    undetected game-over can't hold off the runaway bail. Requires >=
    min_samples (#59)."""
    if len(range_samples) < min_samples:
        return False
    xs = sorted(p[1] for p in range_samples)
    lo = xs[int(len(xs) * 0.1)]
    hi = xs[int(len(xs) * 0.9)]
    if (hi - lo) <= OVAL_X_RANGE_PX:
        return False
    return _platform_recently_moving(range_samples)


def _crossing_candidates(
    samples: list[tuple[float, int, int]],
    bucket_px: int = 8,
    max_age_s: float = 40.0,
) -> list[tuple[int, float, str]]:
    """Candidate (target_y, expected_vy, direction) triples from the live
    platform buffer (#38).

    Each consecutive sample pair sweeps a y-band in one direction; the
    bob is periodic, so the platform will cross those ys again next
    cycle at a similar phase — meaning the trailing-window vy observed
    during the sweep is the expected vy of a future fire at that y.
    This is what lets the make-probability model choose a (y, vy, dir)
    state empirically instead of from bob physics. Bucketed by y band
    and direction; the newest observation of a bucket wins.
    """
    if len(samples) < 3:
        return []
    t_end = samples[-1][0]
    buckets: dict[tuple[int, str], tuple[int, float]] = {}
    for i in range(1, len(samples)):
        t1, _, y1 = samples[i]
        t0, _, y0 = samples[i - 1]
        if t_end - t1 > max_age_s or y1 == y0:
            continue
        direction = "up" if y1 < y0 else "down"
        mid_y = (y0 + y1) // 2
        vy = _platform_velocity(samples[: i + 1])
        if vy is None:
            continue
        buckets[(mid_y // bucket_px, direction)] = (mid_y, vy)
    return [(y, vy, d) for (_b, d), (y, vy) in buckets.items()]


def _direction(history: deque) -> str:
    if len(history) < 2:
        return "any"
    delta = history[-1] - history[0]
    if delta < -1:
        return "up"  # screen y decreases upward
    if delta > 1:
        return "down"
    return "flat"


def _motion_columns(range_samples, hoop_samples) -> dict:
    """Platform and hoop motion at fire time, keyed by shots.db column."""
    samples = list(range_samples)
    # Capture bob range from the recent platform samples for #16 and the
    # bob period for #13.
    bob_ymin = bob_ymax = None
    if len(samples) >= 10:
        ys = [p[2] for p in samples]
        bob_ymin, bob_ymax = int(min(ys)), int(max(ys))
    # Hoop horizontal motion at fire (#76): the aim's hoop_x is the
    # target-set snapshot; the hoop has kept oscillating since. hoop_vx +
    # the observed x-range + the freshest x quantify how stale the aim's
    # hoop_x is (hoop_x_at_fire - hoop_x), feeding a later lead-the-target fix.
    hoop_vx, hoop_xmin, hoop_xmax, hoop_x_at_fire = _hoop_motion(list(hoop_samples))
    return {
        "bob_ymin": bob_ymin,
        "bob_ymax": bob_ymax,
        "bob_period_ms": _estimate_bob_period_ms(samples),
        # Velocity at fire: range_samples hasn't been appended to since the
        # sample that triggered the shot, so the window ends exactly at fire
        # time.
        "platform_vy": _platform_velocity(samples),
        # Horizontal velocity (#59): ~0 during the normal fixed-x bob, populated
        # once the platform traces the post-20-make oval.
        "platform_vx": _platform_velocity_x(samples),
        "hoop_vx": hoop_vx,
        "hoop_xmin": hoop_xmin,
        "hoop_xmax": hoop_xmax,
        "hoop_x_at_fire": hoop_x_at_fire,
    }
