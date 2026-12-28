"""Where the hoops bot aims, and how a miss moves the next aim.

The predictor's offset for a hoop, the miss-driven sweep around it (with the
back-rim recovery A/B), and keeping the target inside the platform's bob.
"""
import random
from dataclasses import dataclass

from minigames.hoops.shot_log import MAX_BACK_DRIFT_PX


# Offset is learned from past shots in shots.db at session start (see the
# fit_* factories in common.predictor).
#
# Cold-start fallback: when there are <3 confirmed makes for the active
# REQUIRED_DIRECTION, use this constant offset. Picked from the cluster of
# makes in dir=up data (platform_y at make ≈ hoop_y + 5..20).
COLD_START_OFFSET = 20


def _compute_offset(hoop_y: int, hoop_x: int, predictor) -> int:
    """Compute the offset the bot will fire with.

    With a predictor: KNN over past makes returns the predicted optimal
    platform_y; offset = target_y - hoop_y. The KNN approach naturally
    adapts to local curvature in the (hoop_y, hoop_x) → optimal_py
    surface, so we no longer need hardcoded overrides for regions
    where a linear fit was wrong.

    Cold start: constant offset until we have enough makes for KNN.
    """
    if predictor is None:
        return COLD_START_OFFSET
    target_y = predictor.predict(hoop_y, hoop_x)
    return int(round(target_y - hoop_y))


def _predicted_std(hoop_y: int, hoop_x: int, predictor) -> float | None:
    """Posterior std of the prediction, or None if the predictor doesn't
    expose one. Used to scale perturbation magnitudes by confidence:
    sparse-region predictions (high σ) take bigger first steps."""
    if predictor is None or not hasattr(predictor, "predict_with_std"):
        return None
    try:
        _, sigma = predictor.predict_with_std(hoop_y, hoop_x)
        return float(sigma)
    except Exception:
        return None


# When a hoop position is missed, sweep offsets around the predicted value
# on subsequent shots. Hoop only respawns on makes, so without perturbation
# we'd burn every life trying the same wrong offset.
#
# First 9 entries: ±32 in 8px steps — dense around the predicted value
# (where most makes live). Beyond that: jump to ±48, ±64, ±80 in larger
# steps to cover stuck regions whose make zone is outside the predicted
# neighborhood. (617, 372) has been swept across 56px of fired_py without
# a make — the make zone there is genuinely far from where the regression
# predicts.
#
# Sweep used to continue -48, 48, -64, 64, -80, 80 — trimmed 2026-06-09
# (#37): across 269 logged shots every perturbed shot beyond ±32 landed
# >120px from the hoop with zero makes. Combined with σ scaling (up to
# 3×) the old tail produced ±240px swings — guaranteed misses.
PERTURBATION_SEQUENCE = [
    0, -8, 8, -16, 16, -24, 24, -32, 32,
]

# Hard cap on |perturbation| after σ scaling. shots.db shows landing
# position responds incoherently to offset changes beyond ~±32px (#37);
# revisit once platform_vy data settles the velocity question.
PERTURBATION_MAX = 32


def _perturbation_for(miss_count: int, sigma: float | None = None) -> int:
    """Pixels to add to the predicted offset on the (miss_count+1)-th shot at
    a given hoop. miss_count=0 → no perturbation; subsequent misses cycle
    through the sweep, with magnitudes scaled by predictor uncertainty so a
    high-σ (sparse-region) prediction takes bigger steps to reach the make
    zone before lives run out. The scaled value is clamped to
    ±PERTURBATION_MAX.

    σ buckets chosen 2026-05-23 from a (710, 415) failure mode where the
    predictor was ~12px off and ±8 perturbations were too narrow to walk
    there in the 2-life window. Thresholds rough — tighten when we have
    more σ data per outcome.
    """
    # Past the end of the sweep, cycle through it again rather than pin at
    # the last entry — pinning fired 25 IDENTICAL +32 shots at one hoop
    # (session 2026-06-09 20:43) where the outcome was pure velocity luck.
    # Cycling keeps sampling the whole neighborhood, which both varies the
    # bob phase the platform crosses each target at and feeds the predictor
    # diverse rows instead of duplicates.
    base = PERTURBATION_SEQUENCE[miss_count % len(PERTURBATION_SEQUENCE)]
    if sigma is None or sigma < 10:
        scale = 1.0
    elif sigma < 20:
        scale = 1.5
    elif sigma < 40:
        scale = 2.0
    else:
        scale = 3.0
    scaled = int(round(base * scale))
    return max(-PERTURBATION_MAX, min(PERTURBATION_MAX, scaled))


# Margin (px) inside the platform's observed bob range that target_y must
# stay within after perturbation. Prevents a stuck loop where target_y
# lands exactly at the bob extreme — at the apex the platform only kisses
# that y for a single ephemeral sample, which the bot reliably misses
# with the tight Y_TOLERANCE. Observed 2026-05-09 session 20:18:44.
PERTURBATION_BOB_MARGIN = 5  # px


def _explore_target(
    ys: list[int],
    margin: int = PERTURBATION_BOB_MARGIN,
    rng=random,
) -> int | None:
    """Uniform-random target inside the observed bob range (margin-inset),
    or None when the range is degenerate.

    Free-shot exploration: while the pre-game "Make a shot to start"
    prompt is up, misses cost nothing — so after the first
    (predictor-aimed) free shot misses, the bot samples targets across
    the whole bob range instead of grinding the predictor's ±32px
    neighborhood. Each sample fires at a different bob phase, sweeping
    (platform_y, platform_vy) space and feeding the make-probability
    model (#37) far faster than live play can.
    """
    lower = min(ys) + margin
    upper = max(ys) - margin
    if upper <= lower:
        return None
    return rng.randint(lower, upper)


def _retarget_within_bob(
    target_y: int,
    ys: list[int],
    margin: int = PERTURBATION_BOB_MARGIN,
) -> int:
    """Pull a target that sits inside the observed bob range but within
    `margin` of an extreme back to margin-distance from that extreme.

    At the extremes the platform is at its turnaround: it never crosses
    the target (no sign-flip trigger) and the direction history straddles
    the reversal, reading flat/down — so a dir=up gate never opens.
    Observed 2026-06-09 20:37: first hoop of the session, target_y=509 =
    exact bob bottom, bot hovered >60s without firing. The detection-time
    cap can't cover that case (no bob samples exist yet at first
    detection).

    Targets OUTSIDE the range are left alone — the clamp path handles
    those with a direction bypass and widened tolerance.
    """
    ymin, ymax = min(ys), max(ys)
    upper, lower = ymax - margin, ymin + margin
    if upper < lower or not (ymin <= target_y <= ymax):
        return target_y
    return min(max(target_y, lower), upper)


def _clamp_to_bob(target_y: int, ys: list[int]) -> tuple[int, bool]:
    """Clamp target_y to platform's observed reachable range. If the hoop
    repositions outside the platform's bob, we still want to fire — even
    a miss forces the hoop to reposition, breaking the deadlock.
    Returns (effective_target_y, clamped)."""
    effective = min(max(target_y, min(ys)), max(ys))
    return effective, effective != target_y


# A miss whose ball still arrived SHORT of hoop_x by no more than this was a
# launch/rim outcome, not an aim error — shots arriving short in this band
# make at ~64% (front-rim luck), so the sweep must NOT step away from a
# target that produced one. The hold is SHORT-side only (#97): a miss that
# arrived PAST hoop_x by more than BACK_RIM_LO_PX clanked the back rim and
# bounced out — re-firing the same launch just grinds the back rim, so those
# advance the sweep instead (see _sweep_should_advance).
IN_BAND_RESIDUAL_PX = 60

# Back-rim notch geometry (#97), all in px of bounce-aware arrival residual
# (arrival_x - hoop_x; arrival_x per _shot_arrival_x). Calibrated from
# shots.db (n=840 clean shots): make-rate falls off the swish plateau
# (residual [-50,-15] make 0.78) once the ball arrives past center —
# residual [15,110] makes only ~0.40-0.53, a notch flanked by swish below
# and far-bank backboard banks (residual >120, make ~0.79) above.
# - BACK_RIM_LO_PX: positive-side onset; past this the sweep advances and the
#   recovery nudge may fire.
# - BACK_RIM_HI_PX: upper edge; above it is far-bank (productive banks) which
#   must NOT be nudged shorter.
BACK_RIM_LO_PX = 15
BACK_RIM_HI_PX = 110

# Directional shorter-step applied to the recovery shot's perturbation after a
# detected back-rim bounce-out, on the "nudge" A/B arm (#97). Negative lowers
# target_y → the bot waits for a lower platform crossing → flatter/shorter arc
# → arrival walks from the back-rim notch toward the swish band. Within
# PERTURBATION_MAX=32. Geometry-calibrated, not fitted — the A/B's tunable knob.
BACK_RIM_NUDGE_PX = -16


def _shot_arrival_x(
    ball_x_at_rim: int | None,
    peak_x: int | None,
    landing_x: int | None,
) -> int | None:
    """Best estimate of where the shot arrived at the hoop, bounce-aware.

    When the ball deflects backward off the hoop structure (peak_x well
    past landing_x), ball_x_at_rim_height catches the post-bounce descent
    and reads as a huge short miss. Observed session 2026-06-09 20:59:
    9 of 14 shots at hoop (579,350) had peak_x within 26px of hoop_x —
    on-target clanks — but rim-height residuals of -111..-325 drove the
    sweep away from correct aim. The rightmost x the ball reached is the
    honest arrival measure for those; for unobstructed flights
    (peak ≈ landing) the rim-height crossing stays the better estimate.
    """
    if (
        peak_x is not None
        and landing_x is not None
        and (peak_x - landing_x) > MAX_BACK_DRIFT_PX
    ):
        return peak_x
    return ball_x_at_rim


def _is_back_rim_bounceout(
    peak_x: int | None,
    landing_x: int | None,
    hoop_x: int | None,
) -> bool:
    """True when a miss clanked the BACK rim and bounced out: the ball was
    flung backward (peak_x - landing_x > MAX_BACK_DRIFT_PX) AND its rightmost
    reach landed BACK_RIM_LO_PX..BACK_RIM_HI_PX past hoop center (#97).

    Direction-safe by construction. It excludes:
    - backward bounces that peaked SHORT of center (peak_x - hoop_x < LO):
      those hit the FRONT rim and need MORE reach — nudging them shorter would
      push toward the airball zone;
    - far-bank shots reaching past HI (peak_x - hoop_x > 110): productive
      backboard banks that score and must not be steered shorter;
    - clean rim-drops with no backward bounce (peak ≈ landing).

    This is the trigger for the recovery shorter-nudge — only launch states
    that overshot into the back rim get steered shorter.
    """
    if peak_x is None or landing_x is None or hoop_x is None:
        return False
    if (peak_x - landing_x) <= MAX_BACK_DRIFT_PX:
        return False
    return BACK_RIM_LO_PX <= (peak_x - hoop_x) <= BACK_RIM_HI_PX


def _apply_back_rim_nudge(perturbation: int, arm: str | None) -> int:
    """Recovery-shot perturbation override (#97). On the 'nudge' A/B arm,
    force the perturbation to BACK_RIM_NUDGE_PX (a directional shorter step)
    regardless of the sweep value; on 'control' or None, leave it unchanged.
    Pure so the one-sided, bounded override is unit-testable in isolation."""
    if arm == "nudge":
        return BACK_RIM_NUDGE_PX
    return perturbation


# An in-band miss is worth re-firing (rim luck converts at ~64%), but only
# a couple of times: at clank-prone hoops the flat-arc arrival reads
# "in-band" every single shot and never drops — session 2026-06-09 21:23
# re-fired the same target through 20 holds across a 54-shot loop at
# (691,550) before the user killed it. After this many consecutive holds
# without a make, assume the geometry (not luck) is the problem and let
# the sweep move.
MAX_CONSECUTIVE_HOLDS = 2


def _sweep_should_advance(arrival_x: int | None, hoop_x: int | None) -> bool:
    """After a miss, decide whether the perturbation sweep steps to the
    next entry. The hold band is ASYMMETRIC (#97):

    - Arrived SHORT of hoop_x by <= IN_BAND_RESIDUAL_PX (residual in
      [-60, 0]): HOLD — re-fire the same target. Short/center in-band
      misses are front-rim luck that converts on a re-fire.
    - Arrived just PAST hoop_x but within the notch onset (residual in
      (0, BACK_RIM_LO_PX]): HOLD — still essentially on-center.
    - Arrived PAST hoop_x by > BACK_RIM_LO_PX (back-rim zone): ADVANCE —
      the ball clanked the back rim and bounced out; re-firing the same
      launch just grinds the back rim instead of stepping toward the make.
    - Arrived SHORT by > IN_BAND_RESIDUAL_PX (big short miss): ADVANCE.

    `arrival_x` should come from _shot_arrival_x so structure clanks aren't
    misread as short misses. No trajectory data → advance (can't tell a
    mislaunch from a near-miss, and standing still forever on an unmeasured
    target risks a stuck loop).
    """
    if arrival_x is None or hoop_x is None:
        return True
    resid = arrival_x - hoop_x
    return resid > BACK_RIM_LO_PX or resid < -IN_BAND_RESIDUAL_PX


def _sweep_step(
    arrival_x: int | None,
    hoop_x: int | None,
    consecutive_holds: int,
) -> tuple[bool, int]:
    """Combine the in-band hold rule with the hold cap. Returns
    (advance, new_consecutive_holds)."""
    if (
        _sweep_should_advance(arrival_x, hoop_x)
        or consecutive_holds >= MAX_CONSECUTIVE_HOLDS
    ):
        return True, 0
    return False, consecutive_holds + 1


@dataclass
class _HoopTracking:
    """Per-hoop state: which hoop we're shooting at and how the
    miss-driven sweep is doing there. Reset whenever the hoop moves."""
    key: tuple[int, int] | None = None
    misses: int = 0   # sweep position (advances on way-off misses)
    holds: int = 0    # consecutive in-band re-fires since the sweep moved
    shots: int = 0    # total fired at this hoop (gates free-shot exploration)
    # A/B arm armed for the NEXT shot at this hoop after a detected back-rim
    # bounce-out (#97): "nudge" | "control" | None. Reset on make / new hoop
    # so a stale arm never leaks across hoops.
    pending_nudge_arm: str | None = None

    def reset_for_new_hoop(self, key: tuple[int, int] | None) -> None:
        self.key = key
        self.misses = 0
        self.holds = 0
        self.shots = 0
        self.pending_nudge_arm = None

    def after_shot(self, made: bool | None, shot_idx: int, hoop_x: int, trajectory: dict) -> None:
        """Made → reset (next hoop will be in a new position anyway). Miss →
        advance the sweep, unless the ball arrived in-band (aim was right;
        re-fire the same target rather than stepping away from it)."""
        if made:
            self.reset_for_new_hoop(None)
            return
        at_rim = trajectory["ball_x_at_rim_height"]
        peak = trajectory["ball_peak_x"]
        landing = trajectory["ball_landing_x"]
        arrival_x = _shot_arrival_x(at_rim, peak, landing)
        advance, self.holds = _sweep_step(arrival_x, hoop_x, self.holds)
        if advance:
            self.misses += 1
        else:
            bounce_tag = " [bounce-aware: peak_x]" if arrival_x == peak and arrival_x != at_rim else ""
            print(f"  [perturb] miss but ball arrived {arrival_x - hoop_x:+d}px from hoop_x{bounce_tag} — re-firing same target (hold {self.holds}/{MAX_CONSECUTIVE_HOLDS})")
        # Arm the NEXT shot's back-rim recovery A/B (#97). When this miss
        # clanked the BACK rim and bounced out, the next shot at this hoop
        # alternates a directional shorter nudge ("nudge") vs normal sweep
        # ("control") by shot-index parity (~50/50, mirrors darts #48) so a
        # powered nudge-vs-control comparison accumulates before the nudge
        # becomes the default. Any non-bounce-out miss clears a stale arm.
        self.pending_nudge_arm = None
        if _is_back_rim_bounceout(peak, landing, hoop_x):
            self.pending_nudge_arm = "nudge" if shot_idx % 2 == 0 else "control"
            print(f"  [back-rim] bounce-out (peak_x={peak}, hoop_x={hoop_x}, "
                  f"drift={peak - landing}px) — next shot armed '{self.pending_nudge_arm}'")
