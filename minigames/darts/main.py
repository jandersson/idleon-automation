import math
import os
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.input import click, check_failsafe, press_key
from common.monitor import make_shot_dir, save_frame, save_meta
from common.regions import get_region
from common.score_diff import capture_region_gray, score_changed, score_region
from common.session_log import session_log
from common.window import get_bounds, window_covered_by, WindowNotFoundError
from common.dart_trajectory import analyse_throw_dir, summarise_trajectory
from common.git_info import current_code_commit
from common.auto_commit import commit_file_if_changed
from common.vision import to_bgr
from minigames.darts import physics
from minigames.darts.arm_motion import ArmTracker
from minigames.darts.detector import find_release_pose, find_game_over, find_celebration
from minigames.darts.score import read_throw_score
from minigames.darts.shot_log import open_db, log_throw, log_poll, calm_ab_counts
from minigames.darts.stripe_model import (
    GRAY_DEAD_AFTER_HITS,
    MIN_SAMPLES as STRIPE_MIN_SAMPLES,
    RegimeStripeModel,
    TAN_DEAD_AFTER_HITS,
    fetch_stripe_rows,
    fit_regime_models,
    model_vy_band,
    regime_for_hits,
)
from minigames.darts.wind import (
    crop_wind,
    describe_wind,
    load_wind_samples,
    match_or_save_wind_sample,
    parse_wind,
    wind_diff,
)

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
THROW_DB_PATH = _HERE / "assets" / "darts.db"
REPO_ROOT = _HERE.parent.parent

WINDOW_TITLE = "Legends Of Idleon"
POLL_INTERVAL = 0.02

# How the bot picks the moment to throw:
#   "physics" — the game's own formulas (physics.py): follows the arm, works
#               out where a dart thrown at each moment lands, and clicks at the
#               best one. The aim below takes over for a throw when the arm or
#               the wind can't be read.
#   "model"   — release-pose template plus the vy bands and the E[stripe] GP.
# The launcher sets the DARTS_AIM env var; this is the default without it.
AIM = os.environ.get("DARTS_AIM", "physics")
PHYSICS_WATCH_S = 0.45        # follow the arm this long before planning
PHYSICS_MAX_RMS_DEG = 1.0     # a worse fit means the swing isn't what we think
PHYSICS_LOOK_AHEAD_S = 3.0    # wait up to this long for a clock tick that shows red
PHYSICS_LEAD_S = 0.06         # plan clicks no sooner than this
PHYSICS_WAIT_CLICK_S = 0.12   # this close to the click, stop watching and wait
PHYSICS_PATIENCE_S = 8.0      # without a throw for this long, use the other aim
MAX_MISSES_IN_A_ROW = 5       # then something is being misread: stop, and leave the game its lives
PHYSICS_HIDDEN_S = 60.0       # wait this long while a notice from the game covers the thrower
PHYSICS_COUNT_HITS_S = 5.0    # watch a game that was already running this long to count its hits

# Template-match confidence threshold for the release pose. The hand sweeps
# through other angles where the template matches weakly; threshold gates
# firing to the moments when it's in the captured release angle.
RELEASE_THRESHOLD = 0.7

# Mean Otsu-binarized pixel-diff threshold for "the score digits changed".
# Was 3.0 (the common.score_diff default); spot-check on 30 recent throws
# found two real hits at diff=2.25 (3→8) and diff=2.63 (5→6) being marked
# as misses. Real misses sit at exactly 0.0, so the floor for "something
# happened" is well below 1.0. Single-digit score region (40×17 px) means
# even a full digit change only flips a small fraction of pixels.
# Darts previously used a non-binarized diff with threshold
# 5.0; the common version is binarized with threshold 3.0 (same as hoops post-
# noise-fix). Keeping the same behavior is preferable since both bots crop the
# same kind of in-game UI text.
SCORE_CHANGE_THRESHOLD = 1.0

# Steam screenshot on Nine Dart Finish completion. When enabled, the bot
# presses F12 (Steam's default screenshot binding) after detecting 9
# consecutive hits — the requirement for the in-game Nine Dart Finish
# trophy. Limitation: counts any hit as a streak-keeper; if the trophy
# strictly requires *bullseyes* (and a non-bullseye hit resets the
# streak in-game), we'd false-fire on a 9-hit run that wasn't all
# bullseyes. Tighten to bullseye-only via score-magnitude or visual
# streak-counter detection if false fires happen.
STEAM_SCREENSHOT_ON_NINE_DART = False
NINE_DART_STREAK = 9

# Consecutive red/bullseye hits that grant +1 life (#56, Throwy Darts:
# "Red | +5 | 3 consecutive hits grant +1 life"). Tracked distinctly from
# the any-hit streak above. Instrumentation only — the bot does not bias
# aim toward red to bank lives (the mechanic is effectively dormant: ~1
# three-red chain in 993 throws; see docs/darts_lives_analysis.md).
RED_CHAIN_FOR_LIFE = 3

# Wait after throwing for: dart to land, score/animation to settle, new dart to
# load, and the player+platform to teleport to a new spawn position.
POST_THROW_COOLDOWN = 1.5

# Score region for make/miss diff. Calibrate via darts-pick-score-region (TODO)
# or set to None to skip score logging.
# Score and wind regions are loaded fresh from regions.json each call (using
# current window dims) so they survive the user resizing the game window.
# Pick via darts-pick-score-region / darts-pick-wind-region.
WIND_DEDUP_THRESHOLD = 5.0  # mean pixel diff above this = new wind state

# When enabled, every throw writes a per-throw subfolder under assets/monitor/
# with pre/post screenshots, the wind crop, and a metadata file. User can zip
# and share for offline review (since the bot can't watch the screen live).
MONITOR_MODE = True
MONITOR_DIR = Path(__file__).parent / "assets" / "monitor"
POST_LAND_DELAY = 0.6  # how long to wait after the cooldown before post-screenshot

# Capture flight frames during the post-throw cooldown so we can later
# extract dart-landing position relative to the bullseye and study how
# wind state correlates with landing offset. Heavyweight (~50KB/frame
# × ~30 frames per throw) but the data is what unlocks any future
# release-angle predictor. Mirrors hoops' MONITOR_FLIGHT pattern.
MONITOR_FLIGHT = True
FLIGHT_POLL = 0.05

# If no release pose has matched in this many seconds, assume the game-over
# screen has replaced the dartboard scene (the entire scene is replaced at
# game over, so the player avatar disappears and the template can't match).
# 10s was too tight — false-fired between normal throws after a 7-throw run
# while the game was still active. 25s gives plenty of headroom for slow
# cycles (wind change, score animations) while still terminating quickly
# when the dartboard is actually gone.
GAME_OVER_NO_POSE_SEC = 25.0

# Streak celebration handling ("...one hundred and EIGHTY!", appears at
# 4 bullseyes in a row): the celebration animation replaces the throwing
# pose, so no release match happens until it's dismissed — without
# detection the no-pose timeout bails mid-game (observed session
# 2026-06-10 11:52). Start checking for the banner once the pose has
# been missing this long, and click periodically to continue (clicks
# are button-presses in Idleon).
CELEBRATION_CHECK_AFTER_S = 6.0
CELEBRATION_CLICK_EVERY_S = 4.0

# Generic unknown-overlay handling: a second stuck-mid-game report
# (2026-06-10 12:01) was NOT the 180 banner — some other popup replaced
# the throwing pose and the bot bailed blind. Templating popups one at a
# time is whack-a-mole; instead, when the pose has been missing this
# long AND the frame is definitely not the game-over screen (conf well
# below threshold), probe-click the center a few times — Idleon popups
# dismiss on click. A diagnostic frame is saved on the first probe and
# at bail time so the next unknown overlay arrives with evidence.
UNKNOWN_OVERLAY_PROBE_AFTER_S = 10.0
MAX_OVERLAY_PROBE_CLICKS = 3
OVERLAY_PROBE_GO_CONF_MAX = 0.5  # only probe when clearly not game over
# Probe only when the player's swing is NOT visible in the arm-motion
# mask. Session 2026-06-10 12:08: a sub-threshold spawn looked like a
# stall, the probes threw two blind darts into live play and burned two
# lives (the diagnostic frames show hearts going 3 -> 1). Live swings
# show arm_pixel_count ~150-330 every poll; a scene-covering or
# scene-freezing popup collapses it. Visible-but-unmatched swings are
# the adaptive threshold's job, not the probes'.
OVERLAY_PROBE_MAX_ARM_MOTION = 80
DIAGNOSTICS_DIR = Path(__file__).parent / "assets" / "diagnostics"

# Per-spawn adaptive threshold (#26, the original complaint): the player
# teleports between spawns, and at some spawns the release template
# peaks BELOW the fixed threshold — the 2026-06-10 12:01 stall watched
# the swing cycle at conf 0.62-0.66 for 25s without firing. When no
# pose has matched for a while but a credible sub-threshold match has
# been seen, drop the effective threshold to just under that observed
# ceiling. Safe now that the dy-gate (not the threshold) is what
# prevents wrong-moment fires.
ADAPT_THRESHOLD_AFTER_S = 8.0
MIN_RELEASE_THRESHOLD = 0.55  # never adapt below this — noise floor headroom
ADAPT_MARGIN = 0.03           # fire at (observed ceiling - this)
# Two still images match at a constant, low conf. Scenery at (146, 38) and
# (592, 90) scores 0.563-0.586 (85% of the 51,829 polls since 2026-06-10),
# and a pose the player holds for up to 2.6s scores 0.597-0.611. A
# threshold adapted below that matches them poll after poll, which would
# use up the aim skips within 0.3s and set off a blind throw. So a skip at
# or under this conf puts the full threshold back.
STILL_CONF_MAX = 0.62


def _effective_release_threshold(
    drought_s: float,
    best_recent_conf: float,
    base: float,
) -> float:
    """The release threshold for the current poll. Normally `base`; after
    a long pose drought (see DartsRun.drought_start) with a credible
    best-recent match, adapt down to just under that spawn's observed
    match ceiling."""
    if (
        drought_s > ADAPT_THRESHOLD_AFTER_S
        and best_recent_conf >= MIN_RELEASE_THRESHOLD + ADAPT_MARGIN
    ):
        return max(MIN_RELEASE_THRESHOLD, min(base, best_recent_conf - ADAPT_MARGIN))
    return base

# Swing-pass fire gate (#26): skip the fire when the arm-centroid
# vertical velocity is positive — the up-swing pass signature.
# Validated against launch-angle ground truth across every instrumented
# fire (sessions 2026-05-24 .. 2026-06-10): vy > 0 fires hit ~0/15
# (launch angles +20..26°, the guaranteed up-swing miss), vy <= ~-28
# px/s fires hit ~21/24 with all exceptions explained by the #40
# high-streak zone shift. vy=None (first poll, or arm-motion dropout)
# fires rather than starves — the signal is an instrument, not a
# precondition.
#
# UNITS (since 2026-06-10): px/second, cadence-invariant. Historical
# arm_centroid_dy_at_fire was px/poll at the ~250ms compute-bound
# cadence — multiply by ~4 to compare. The change unblocks poll-loop
# speedups: per-poll units would silently rescale with every tick-cost
# optimization.
#
# Replaces the #25 arm-area apex gate (MAX_ARM_AREA_AT_FIRE=210): its
# N=16 calibration ("HIT 174..197, MISS 204..1665") did not survive more
# data — both classes span 174..220 in the fuller record — so it both
# missed most up-swings and risked skipping good releases.
VY_GATE_MAX = 0  # fire only when arm_centroid_vy <= this (or is None)


def _is_upswing_fire(arm_centroid_vy: int | None) -> bool:
    """True when the centroid-vy signal says this match is the up-swing
    pass (skip it); False fires — including when vy is unavailable."""
    return arm_centroid_vy is not None and arm_centroid_vy > VY_GATE_MAX


# Motion-mask noise ceiling (logs 2026-06-17). The arm centroid at a real
# release pass moves slowly: every one of 574 logged fires has |vy| <=
# 112 px/s (p99.5), with the bulk near 30-60. But the motion mask
# occasionally latches a different bright moving object (a score flash,
# the dart in flight, UI) and reports a physically impossible centroid
# jump — one such spike (vy=-1303 px/s, ~326px of travel in a 0.25s diff)
# passed the vy<=0 release gate and fired, breaking a 31-hit streak. Treat
# any |vy| beyond this ceiling as "not a trustworthy release sample" and
# skip the pass; the next poll (~250ms later) gives a clean read, and the
# aim-skip fallback still fires within budget if needed. 200 px/s leaves
# every observed sane fire untouched (1.8x the p100 sane value of 112) and
# sits 6.5x below the noise spike, so there is no historical false reject.
VY_NOISE_MAX_PX_S = 200


def _is_noise_vy(arm_centroid_vy: int | None) -> bool:
    """True when the centroid-vy magnitude is implausibly large — a
    motion-mask spike/dropout, not a real arm sweep. These passes are
    skipped: firing on a noise frame samples the wrong moment. None (no
    centroid this poll) is not noise — that path is handled by the
    aim-skip budget in _aim_fire_decision."""
    return arm_centroid_vy is not None and abs(arm_centroid_vy) > VY_NOISE_MAX_PX_S


# vy-band aim (#41 step 1): WITHIN the release pass, where the click
# lands steers the arc — vy near 0-from-below = late-pass = flat arc =
# mid-board red/bullseye (see AGENTS.md darts findings). Prefer fires
# inside the band; skip up to MAX_AIM_SKIPS passes waiting for one (a
# skipped pass costs one ~2-4s swing cycle), then take any valid pass
# rather than starve. Every EXPLORE_EVERY_N-th throw fires on the
# first valid pass regardless, so the vy→outcome surface keeps getting
# sampled outside the band — darts has no free shots, so exploration
# is budgeted rather than free (unlike hoops).
#
# [-32, -20] px/s is the exact px/s image of the original [-8, -5]
# px/poll band: the 90 recorded band fires span -38..-19 px/s with
# median -28 (per-fire dt from the polls table; median gap 253ms).
VY_AIM_LO = -32
VY_AIM_HI = -20
MAX_AIM_SKIPS = 2
EXPLORE_EVERY_N = 8

# Calm-air A/B (#48): below this wind speed (mph) the static band and the
# wind-conditioned model are alternated throw by throw (band_ab/model_ab)
# so a powered band-vs-model-in-calm comparison can accumulate. Matches
# the wind_speed < 2 cut the n=16 calm analysis used.
CALM_WIND_MAX = 2.0


def _calm_ab_arm(
    next_throw_idx: int,
    wind_speed: float | None,
    model_band: tuple[int, int] | None,
    explore_throw: bool,
) -> str | None:
    """Calm-air A/B selector (#48). When the wind is calm (speed <
    CALM_WIND_MAX) and the model band is available, return which arm this
    throw fires — 'band' (static [-32,-20] px/s, tagged band_ab) or
    'model' (wind-conditioned band, tagged model_ab). The arms alternate
    over the throws that don't explore, so the split is even and
    reconstructable from the log: 'band' when idx - idx // EXPLORE_EVERY_N
    is even, else 'model'. (Until 2026-12-28 the parity of idx itself
    decided, and every explore throw took a band slot: 3 band to 4 model.)
    Returns None outside the calm A/B (explore throw, no model band, or
    wind unparsed / >= CALM_WIND_MAX), leaving the normal aim path in
    place."""
    if explore_throw or model_band is None or wind_speed is None:
        return None
    if wind_speed >= CALM_WIND_MAX:
        return None
    aimed_idx = next_throw_idx - next_throw_idx // EXPLORE_EVERY_N
    return "band" if aimed_idx % 2 == 0 else "model"


def _aim_fire_decision(
    arm_centroid_vy: int | None,
    aim_skips: int,
    explore_throw: bool,
    model_band: tuple[int, int] | None = None,
    calm_ab_arm: str | None = None,
) -> tuple[bool, str | None]:
    """Decide whether a valid (non-up-swing) match should fire, and tag
    the intent. Returns (fire, aim_mode):
      'model'    — vy inside the wind-conditioned E[stripe] band
                   (#41 step 3; supplied by the caller when the GP is
                   fitted and the wind parse succeeded this poll)
      'band'     — vy inside the static calm-air EV band (model
                   unavailable)
      'model_ab' / 'band_ab' — calm-air A/B arms (#48). When wind is
                   calm and both aims are available the caller alternates
                   throw by throw (calm_ab_arm); 'model_ab' fires the
                   model band, 'band_ab' the static band. Tagged
                   distinctly so the A/B is separable from organic
                   model/band fires in darts.db.
      'explore'  — ε-exploration throw, fires on any valid pass
      'fallback' — band (or a vy reading) not seen within the skip
                   budget
      (False, None) — wait for the next pass.
    Up-swing rejection happens before this (see _is_upswing_fire).

    vy=None passes consume the skip budget instead of firing instantly
    (changed 2026-06-11): the original "instrument dropout must not
    starve" rule predates the budget and turned toxic at the faster
    poll cadence — post-sprint blind fires hit 3/10 vs ~75% for
    vy-known fires, and the 01:06 session threw three of them in 9s at
    a near-static pose right after a wind change. Starvation is still
    impossible: the budget fallback below fires after MAX_AIM_SKIPS
    passes regardless of whether vy ever came back.
    """
    if explore_throw and arm_centroid_vy is not None:
        return True, "explore"
    if arm_centroid_vy is not None:
        if calm_ab_arm == "band":
            if VY_AIM_LO <= arm_centroid_vy <= VY_AIM_HI:
                return True, "band_ab"
        elif calm_ab_arm == "model":
            if model_band is not None and model_band[0] <= arm_centroid_vy <= model_band[1]:
                return True, "model_ab"
        elif model_band is not None:
            if model_band[0] <= arm_centroid_vy <= model_band[1]:
                return True, "model"
        elif VY_AIM_LO <= arm_centroid_vy <= VY_AIM_HI:
            return True, "band"
    if aim_skips >= MAX_AIM_SKIPS:
        return True, "fallback"
    return False, None


def _describe_band(model_aim: tuple | None, calm_ab_arm: str | None) -> str:
    """The band a skipped pass was held against, for the log. `model_aim`
    is model_vy_band's result, None when the static band applies."""
    if model_aim is None or calm_ab_arm == "band":
        tag = "band_ab" if calm_ab_arm == "band" else "band"
        return f"{tag} [{VY_AIM_LO},{VY_AIM_HI}] px/s"
    (lo, hi), best_vy, best_ev = model_aim
    tag = "model_ab" if calm_ab_arm == "model" else "model"
    return f"{tag} band [{lo},{hi}] px/s (best vy={best_vy}, ev={best_ev:.2f})"


def _next_red_streak(prev: int, bullseye: int | None) -> int:
    """Consecutive-bullseye (red) counter for the +1-life chain (#56).
    Increments only on a confirmed bullseye (score_increment == 5); any
    other outcome — a non-red hit, a miss, or an unreadable score
    (bullseye is None) — breaks the chain. Distinct from the any-hit
    `streak`: Throwy Darts grants +1 life for RED_CHAIN_FOR_LIFE reds in a
    row, not consecutive hits. An unconfirmed throw resets rather than risk
    over-counting a chain we can't verify (score OCR drops ~10%)."""
    return prev + 1 if bullseye == 1 else 0


def _click_center(bounds: tuple[int, int, int, int]) -> None:
    left, top, width, height = bounds
    click(left + width // 2, top + height // 2)


def _save_diagnostic(prefix: str, frame: np.ndarray) -> Path:
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    diag = DIAGNOSTICS_DIR / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.png"
    save_frame(diag, frame)
    return diag


def _crop_score(frame: np.ndarray, region: dict | None) -> np.ndarray | None:
    """Score crop of a grabbed frame, or None when the region isn't picked."""
    if region is None:
        return None
    return score_region(frame, region["left"], region["top"], region["width"], region["height"])


def _watch_flight(
    bounds: tuple[int, int, int, int], flight_dir: Path | None, region: dict | None,
) -> list:
    """Wait out the post-throw cooldown; return the score crops seen in it."""
    # Sample flight frames during the cooldown instead of just sleeping.
    # Frames go to the throw folder so a later trajectory module can
    # extract dart-landing-x without a second live session.
    # Also accumulate score-region crops from those same frames for
    # multi-pass OCR after the cooldown — costs nothing extra in
    # capture latency since we've already grabbed the full frame.
    score_crops = []
    if MONITOR_FLIGHT and flight_dir is not None:
        flight_deadline = time.time() + POST_THROW_COOLDOWN + POST_LAND_DELAY
        flight_idx = 0
        while time.time() < flight_deadline:
            check_failsafe()
            flight_idx += 1
            frame = grab_region(*bounds)
            save_frame(flight_dir / f"flight_{flight_idx:03d}.png", frame)
            score_crops.append(_crop_score(frame, region))
            time.sleep(FLIGHT_POLL)
    else:
        time.sleep(POST_THROW_COOLDOWN)
        time.sleep(POST_LAND_DELAY)
    return score_crops


def _analyse_flight(flight_dir: Path | None) -> dict:
    """Trajectory analysis on the captured flight frames — angle, apex,
    landing. The empty summary if no flight frames were captured this
    throw or the dart wasn't detected in any frame."""
    if MONITOR_FLIGHT and flight_dir is not None:
        try:
            return analyse_throw_dir(flight_dir)
        except Exception as e:
            print(f"  [trajectory] analysis failed (non-fatal): {e}")
    return summarise_trajectory([])


def _print_stripe(score_columns: dict, hit: bool | None) -> None:
    # Surface the detected band in the live log so the launcher GUI
    # logger (which streams the bot's stdout line-by-line) shows which
    # stripe the dart landed in, not just hit/miss.
    if score_columns["stripe_color"] is not None:
        print(f"  [band] {score_columns['stripe_color']} (+{score_columns['score_increment']})")
    elif hit:
        print("  [band] hit — band unresolved (score OCR)")


@dataclass
class Poll:
    """What one tick of the main loop saw."""
    bounds: tuple[int, int, int, int]  # window left, top, width, height
    frame: np.ndarray  # BGRA
    go_conf: float  # game-over template confidence
    pose: tuple[int, int] | None  # best release-pose match, however weak
    conf: float
    time: float  # wall clock, just after the grab was matched
    arm_centroid_y: int | None
    arm_pixel_count: int
    arm_centroid_vy: int | None  # px/s


@dataclass
class Aimed:
    """A throw the physics aim made."""
    platform: tuple[int, int]
    wind: tuple[float, float]
    swing: physics.Swing
    plan: physics.Plan
    clicked_at: float


def _wind_columns(wind: tuple[float, float]) -> dict:
    """The physics aim's wind in parse_wind's terms: whole mph, and the
    direction the arrow comes from."""
    mph = math.hypot(*wind)
    if mph == 0:
        return {"wind_speed": 0, "wind_angle_deg": None, "wind_x": 0.0, "wind_y": 0.0}
    speed = math.ceil(mph - 1e-6)
    x, y = (-speed * v / mph for v in wind)
    return {"wind_speed": speed, "wind_angle_deg": math.degrees(math.atan2(y, x)), "wind_x": x, "wind_y": y}


def _read_wind_panel(frame: np.ndarray) -> tuple:
    """parse_wind's (speed, angle, wind_x, wind_y). physics.read_wind also
    knows the orange arrow and the hearts, but only at the usual window size."""
    bgr = to_bgr(frame)
    wind = physics.read_wind(bgr) if physics.fits_window(bgr.shape[1], bgr.shape[0]) else None
    return parse_wind(crop_wind(frame)) if wind is None else tuple(_wind_columns(wind).values())


def _platform_moved(before: np.ndarray, after: np.ndarray) -> bool | None:
    """The thrower's platform never moves on a miss. It moves on a hit, but may
    land where it was: late in a game it is pinned to the left edge. None when
    it isn't in both frames."""
    if not physics.fits_window(before.shape[1], before.shape[0]):
        return None
    a, b = physics.find_platform(to_bgr(before))[0], physics.find_platform(to_bgr(after))[0]
    return None if a is None or b is None else max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1


def _save_monitor_throw(
    sub: Path,
    poll: Poll,
    wind_crop: np.ndarray | None,
    post_frame_bgra: np.ndarray,
    score_diff: float | None,
    score_changed_flag: bool | None,
) -> None:
    save_frame(sub / "pre_throw.png", poll.frame)
    save_frame(sub / "post_throw.png", post_frame_bgra)
    if wind_crop is not None and wind_crop.size > 0:
        cv2.imwrite(str(sub / "wind.png"), wind_crop)
    save_meta(
        sub / "meta.txt",
        timestamp=datetime.now().isoformat(),
        release_pose=f"({poll.pose[0]},{poll.pose[1]})" if poll.pose else "n/a",
        release_conf=f"{poll.conf:.3f}",
        score_diff=score_diff if score_diff is not None else "n/a",
        score_changed=score_changed_flag if score_changed_flag is not None else "n/a",
    )
    print(f"  [monitor] saved {sub.name}")


@dataclass
class DartsRun:
    """One session: the state the steps of a tick share, and those steps."""
    session_started: str
    throw_db: sqlite3.Connection
    code_commit: str | None
    ev_model: RegimeStripeModel | None
    wind_seen: list  # (name, image) of every known wind state

    makes: int = 0
    attempts: int = 0
    streak: int = 0  # consecutive hits
    misses_in_a_row: int = 0
    red_streak: int = 0  # consecutive bullseyes
    throws_taken: int = 0  # increments every throw, independent of score detection
    best_recent_conf: float = 0.0  # for visibility into how close the matcher is getting between shots
    last_pose_time: float = field(default_factory=time.time)  # for the overlay and bail timers
    # For the adaptive release threshold: the last throw, celebration or
    # skip, but not a skipped pass that needed the adapted threshold.
    drought_start: float = field(default_factory=time.time)
    last_wind_crop: np.ndarray | None = None
    last_wind_parse: tuple | None = None  # (speed, rounded angle) last announced
    # Temporal diagnostics for the apex-vs-forward-release discriminator
    # (see STRATEGY.md "Game-physics assumptions"). match_streak_len counts
    # consecutive POLL_INTERVAL frames where pose was detected; prev_match_y
    # is the dart y from the immediately preceding matched frame in the
    # current streak. Both reset whenever pose drops below threshold.
    match_streak_len: int = 0
    prev_match_y: int | None = None
    # Wall-clock anchor for the polls table. Every poll's t_ms is
    # relative to this so we can correlate poll rows with throws rows
    # post-hoc without a perfectly synced clock.
    session_t0: float = field(default_factory=time.time)
    arm: ArmTracker = field(default_factory=ArmTracker)
    last_celebration_click: float = 0.0  # rate-limits dismiss-clicks during the streak banner
    overlay_probe_clicks: int = 0  # unknown-overlay probes since the last real pose match
    aim_skips: int = 0  # out-of-band passes skipped since the last fire (#41 dy-band aim)
    last_regime: str = regime_for_hits(0)  # throw-count stripe regime (#51); print on change
    # Physics aim: what it has seen of the arm since the last throw.
    arm_samples: list = field(default_factory=list)  # (time, angle)
    platform: tuple[int, int] | None = None
    wind: tuple[float, float] | None = None
    plan: physics.Plan | None = None
    aiming_since: float = field(default_factory=time.time)
    throw_delays: list = field(default_factory=list)  # click -> throw, measured, s
    told_wind: bool = False  # said that the wind can't be read, for this throw

    def wait_until_uncovered(self, bounds: tuple[int, int, int, int]) -> bool:
        """Wait while another window is in front of the game: the bot would
        read that window and click on it. True when it had to wait."""
        cover = window_covered_by(WINDOW_TITLE, bounds)
        if cover is None:
            return False
        print(f"  [window] {cover!r} is in front of the game — waiting")
        while window_covered_by(WINDOW_TITLE, bounds) is not None:
            check_failsafe()
            time.sleep(0.2)
        print("  [window] the game is visible again")
        self.arm_samples.clear()
        self.last_pose_time = self.drought_start = self.aiming_since = time.time()
        return True

    def announce_wind_change(self, frame: np.ndarray) -> None:
        # Wind-change watch. The game flips the wind panel (plus a "The
        # wind has changed" toast just below it — outside the wind
        # region, so no occlusion) during the PREVIOUS throw's cooldown;
        # see monitor/throw_012_233144 flight_008->014. The per-poll
        # model band and the at-fire DB snapshot both read the live
        # panel, so aim and attribution were already fresh — but the
        # change used to be printed only as post-click bookkeeping of
        # the NEXT throw, which read in the log as one-throw-late
        # detection (user report, 2026-06-10 23:30 session). Announce it
        # the poll it appears instead. The pixel diff gates the ~ms
        # parse; comparing the parsed (speed, angle) suppresses repeat
        # announcements from panel animation frames.
        wind_now = crop_wind(frame)
        if wind_now is None or not wind_now.size:
            return
        if self.last_wind_crop is None or wind_now.shape != self.last_wind_crop.shape:
            self.last_wind_crop = wind_now
            return
        diff = wind_diff(wind_now, self.last_wind_crop)
        if diff < WIND_DEDUP_THRESHOLD:
            return
        self.last_wind_crop = wind_now
        wind = _read_wind_panel(frame)
        speed, angle = wind[:2]
        parse_key = (speed, None if angle is None else round(angle))
        if parse_key != self.last_wind_parse:
            self.last_wind_parse = parse_key
            print(f"  [wind] changed (diff={diff:.1f}): {describe_wind(*wind)}")

    def read_poll(self, bounds: tuple[int, int, int, int], frame: np.ndarray, go_conf: float) -> Poll:
        # threshold=0 so we get a position+conf for every poll, including
        # sub-threshold ones — required for the polls table. The fire
        # decision still gates on RELEASE_THRESHOLD below.
        pose, conf = find_release_pose(frame, threshold=0.0)
        now = time.time()
        return Poll(
            bounds, frame, go_conf, pose, conf, now,
            *self.arm.update(now, cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)),
        )

    def _log_poll(self, poll: Poll, threw: int) -> None:
        match_x, match_y = poll.pose or (0, 0)
        t_ms = int((poll.time - self.session_t0) * 1000)
        log_poll(
            self.throw_db, self.session_started, t_ms, poll.conf, match_x, match_y, threw=threw,
            arm_centroid_y=poll.arm_centroid_y, arm_pixel_count=poll.arm_pixel_count,
        )

    def _log_pose(self, poll: Poll, threw: int) -> None:
        """Log a poll that matched the release pose, fired on or not. Either
        way the player is on screen, so the no-pose timers start over."""
        self._log_poll(poll, threw)
        self.match_streak_len += 1
        self.prev_match_y = int(poll.pose[1])
        self.last_pose_time = poll.time
        self.overlay_probe_clicks = 0
        # A skipped pass that only cleared the adapted threshold leaves it
        # adapted: the release pass that follows peaks just as low.
        if threw or not STILL_CONF_MAX < poll.conf < RELEASE_THRESHOLD:
            self.drought_start = poll.time

    def handle_no_pose(self, poll: Poll) -> bool:
        """No release match this poll: click away whatever may be covering
        the scene. True when the pose has been gone long enough to call
        the game over."""
        self._log_poll(poll, threw=0)
        self.best_recent_conf = max(self.best_recent_conf, poll.conf)
        # Streak ends whenever pose drops below threshold — reset both
        # diagnostic state vars so the next match starts a fresh streak.
        self.match_streak_len = 0
        self.prev_match_y = None
        elapsed_no_pose = time.time() - self.last_pose_time
        if elapsed_no_pose > CELEBRATION_CHECK_AFTER_S:
            self._dismiss_overlay(poll, elapsed_no_pose)
        # Game-over signal: the entire dartboard scene is replaced when
        # the trial ends, so the player avatar disappears and the release
        # template can't match. If we haven't seen the player in a while,
        # bail.
        if time.time() - self.last_pose_time <= GAME_OVER_NO_POSE_SEC:
            return False
        diag = _save_diagnostic("bail", poll.frame)
        print(f"No release pose detected for {GAME_OVER_NO_POSE_SEC:.0f}s — "
              f"assuming game over (bail frame: {diag}). Final session: "
              f"{self.makes}/{self.attempts} makes.")
        return True

    def _dismiss_overlay(self, poll: Poll, elapsed_no_pose: float) -> None:
        # Streak celebration check: the banner replaces the throwing
        # pose, so a long no-pose stretch may be a celebration, not
        # game over. Keep the timeout from bailing while it's up and
        # click periodically to continue.
        celebrating, celeb_conf = find_celebration(poll.frame)
        click_due = time.time() - self.last_celebration_click > CELEBRATION_CLICK_EVERY_S
        if celebrating:
            self.last_pose_time = self.drought_start = time.time()
            if click_due:
                print(f"  [celebration] streak banner up (conf={celeb_conf:.2f}) — clicking to continue")
                _click_center(poll.bounds)
                self.last_celebration_click = time.time()
        elif (
            elapsed_no_pose > UNKNOWN_OVERLAY_PROBE_AFTER_S
            and poll.go_conf < OVERLAY_PROBE_GO_CONF_MAX
            and self.overlay_probe_clicks < MAX_OVERLAY_PROBE_CLICKS
            and click_due
            and poll.arm_pixel_count < OVERLAY_PROBE_MAX_ARM_MOTION
            # With the thrower in view nothing covers the scene, and the
            # click would throw a dart.
            and physics.find_platform(to_bgr(poll.frame))[0] is None
        ):
            # Unknown overlay: not the celebration, clearly not the
            # game-over screen, and the pose is long gone. Save
            # evidence, then probe-click — Idleon popups dismiss
            # on click. The pose reappearing resets the budget.
            if self.overlay_probe_clicks == 0:
                diag = _save_diagnostic("nopose", poll.frame)
                print(f"  [overlay] saved diagnostic frame to {diag}")
            self.overlay_probe_clicks += 1
            print(f"  [overlay] unknown screen state (no pose {elapsed_no_pose:.0f}s, "
                  f"go_conf={poll.go_conf:.2f}) — probe click {self.overlay_probe_clicks}/{MAX_OVERLAY_PROBE_CLICKS}")
            _click_center(poll.bounds)
            self.last_celebration_click = time.time()

    def aim_by_physics(self, bounds: tuple[int, int, int, int], frame: np.ndarray, seen_at: float) -> bool:
        """Follow the arm and throw at the planned moment. False when this
        aim can't be used now, True when it needs the next frame."""
        if (
            AIM != "physics"
            or not physics.fits_window(*bounds[2:])
            or seen_at - self.aiming_since > PHYSICS_PATIENCE_S
        ):
            return False

        bgr = to_bgr(frame)
        if not self.arm_samples:
            self.platform, _ = physics.find_platform(bgr)
            self.plan = None
            if (
                self.platform is None and self.throws_taken
                and seen_at - self.last_pose_time < PHYSICS_HIDDEN_S
                and physics.read_wind(bgr) is not None
                and not find_celebration(frame)[0]
            ):
                # The game is running, but one of its notices ("Ding, that's
                # time!") covers the thrower. A click now would throw blind.
                self.aiming_since = seen_at
                return True
        if self.plan is None:  # the arrow may still be turning in the first frames
            self.wind = physics.read_wind(bgr)
            if self.platform is not None and self.wind is None and not self.told_wind:
                self.told_wind = True
                print("  [physics] can't read the wind — the older aim takes this throw")
        angle = None
        if self.platform is not None and self.wind is not None:
            angle = physics.read_arm(bgr, self.platform)
        if angle is None:
            return False
        self.arm_samples.append((seen_at, angle))
        self.last_pose_time = self.drought_start = seen_at  # the player is on screen
        self.overlay_probe_clicks = 0
        if seen_at - self.arm_samples[0][0] < PHYSICS_WATCH_S or len(self.arm_samples) < 8:
            return True
        swing = physics.fit_swing(self.arm_samples, self.makes)
        if swing.rms > PHYSICS_MAX_RMS_DEG:
            if self.throws_taken == 0 and seen_at - self.arm_samples[0][0] > PHYSICS_COUNT_HITS_S:
                running = physics.count_hits(self.arm_samples)
                if running is not None:
                    print(f"  [physics] this game was already running: about {running.hits} hits made")
                    self.makes = self.attempts = running.hits
                self.arm_samples.clear()
                self.aiming_since = time.time()
            return True
        plan = self.plan = self._plan_click(swing)
        if plan.click_at - time.time() > PHYSICS_WAIT_CLICK_S:
            return True
        time.sleep(max(0.0, plan.click_at - time.time()))
        aimed = Aimed(self.platform, self.wind, swing, plan, time.time())
        _click_center(bounds)
        print(f"  [physics] threw at {plan.angle:+.1f} deg for height {plan.height:.0f} (red is {physics.RED_Y:.0f}), "
              f"{self.makes} hits so far, fit {swing.rms:.2f} deg over {len(self.arm_samples)} frames")
        self.aim_skips = 0
        poll = Poll(bounds, frame, 0.0, None, 0.0, seen_at, None, 0, None)
        self.record_throw(poll, {
            "fired_at": datetime.fromtimestamp(aimed.clicked_at).isoformat(timespec="seconds"),
            "aim_mode": "physics",
        }, aimed)
        return True

    def _plan_click(self, swing: physics.Swing) -> physics.Plan:
        """The best click in the next few seconds; once there is a plan, only
        adjust it to what the newer frames say."""
        start, horizon = time.time() + PHYSICS_LEAD_S, max(PHYSICS_LOOK_AHEAD_S, 360 / swing.speed)
        if self.plan is not None and self.plan.click_at > start:
            end = self.plan.click_at + 0.08
            start = max(start, self.plan.click_at - 0.08)
            horizon = end - start
        # A mean, because a click in the planned tick measures as the delay it
        # was planned with. Only the ones a tick off can move it.
        delay = statistics.fmean([physics.DEFAULT_DELAY_S] * 10 + self.throw_delays)
        return physics.plan_throw(swing, self.platform, self.wind, start, horizon, delay)

    def _check_aim(self, aimed: Aimed, before: np.ndarray, flight_dir: Path | None) -> dict:
        """Compare the flight with the plan and learn the click -> throw
        delay. Returns the physics columns of the throw's DB row."""
        columns = {"aim_angle_deg": aimed.plan.angle, "aim_board_y": aimed.plan.height}
        if flight_dir is None:
            return columns
        try:
            frames = [cv2.imread(str(p)) for p in sorted(flight_dir.glob("flight_*.png"))[:22]]
            tips = physics.track_dart(to_bgr(before), frames, aimed.platform)
            thrown = physics.fit_throw(tips, aimed.platform, aimed.wind)
        except Exception as e:
            print(f"  [physics] measuring the flight failed (non-fatal): {e}")
            return columns
        if thrown is None:
            print(f"  [physics] flight not measured ({len(tips)} dart positions)")
            return columns
        delay = physics.measure_delay(aimed.swing, aimed.clicked_at, thrown.angle)
        if delay is not None:
            self.throw_delays.append(delay)
        delay_text = "too slow to time" if delay is None else f"thrown {delay * 1000:.0f}ms after the click"
        print(f"  [physics] left at {thrown.angle:+.1f} deg, reached height {thrown.height:.0f}, {delay_text}")
        return columns | {
            "throw_angle_deg": thrown.angle,
            "board_y": thrown.height,
            "throw_delay_ms": None if delay is None else round(delay * 1000),
        }

    def skip_wrong_moment(self, poll: Poll) -> bool:
        """Skip (and log) a match that isn't the release pass."""
        # Motion-mask noise gate (logs 2026-06-17). A physically impossible
        # centroid velocity (|vy| > VY_NOISE_MAX_PX_S) is the mask latching a
        # non-arm object, not a release pass — skip it like an up-swing
        # rather than fire on garbage (a -1303 px/s spike once broke a
        # 31-streak). Doesn't consume the aim-skip budget: a noise frame
        # isn't a considered pass, so it shouldn't push toward fallback.
        if _is_noise_vy(poll.arm_centroid_vy):
            self._log_pose(poll, threw=0)
            print(f"  [skip] noise-gate: centroid_vy={poll.arm_centroid_vy:+d} px/s "
                  f"|vy|>{VY_NOISE_MAX_PX_S} — motion-mask spike, waiting for a clean pass")
            return True
        # Swing-pass skip-gate (#26). Bot's about to fire but centroid-vy
        # says this match is the up-swing pass — a guaranteed +20° launch
        # into the bottom of the screen. Logs the candidate as threw=0 so
        # the polls table reflects the skip, then waits for the release
        # pass (~250ms later).
        if _is_upswing_fire(poll.arm_centroid_vy):
            self._log_pose(poll, threw=0)
            print(f"  [skip] vy-gate: centroid_vy={poll.arm_centroid_vy:+d} px/s > "
                  f"{VY_GATE_MAX} — up-swing pass, waiting for release")
            return True
        return False

    def choose_aim(self, poll: Poll) -> str | None:
        """The aim_mode to fire this release pass with, or None (skipped
        and logged) to wait for a better one."""
        # vy-band aim (#41): valid release pass, but is it the arc we
        # want? Band fires hit mid-board red/bullseye; out-of-band passes
        # get skipped within a budget; ε-exploration keeps sampling the
        # whole surface. With the E[stripe] GP fitted, the band is
        # wind-conditioned (step 3): parse the wind panel from the
        # current frame (a ~ms template-OCR on a small crop — acceptable
        # pre-click latency) and scan the model for the near-argmax vys.
        # Unparseable wind or no model falls back to the static band.
        explore_throw = (self.throws_taken + 1) % EXPLORE_EVERY_N == 0
        model_aim, calm_ab_arm = self._model_aim(poll, explore_throw)
        fire, aim_mode = _aim_fire_decision(
            poll.arm_centroid_vy, self.aim_skips, explore_throw,
            model_aim[0] if model_aim else None, calm_ab_arm,
        )
        if not fire:
            self._log_pose(poll, threw=0)
            self.aim_skips += 1
            vy_desc = f"{poll.arm_centroid_vy:+d}" if poll.arm_centroid_vy is not None else "?"
            print(f"  [aim] vy={vy_desc} px/s outside {_describe_band(model_aim, calm_ab_arm)} — "
                  f"waiting for a better pass (skip {self.aim_skips}/{MAX_AIM_SKIPS})")
        return aim_mode

    def _model_aim(self, poll: Poll, explore_throw: bool) -> tuple[tuple | None, str | None]:
        """(model_vy_band's result, calm-air A/B arm) for this pass; both
        None when the static band applies."""
        if self.ev_model is None:
            return None, None
        # Throw-count stripe gate (#51): select the EV surface whose dead-
        # stripe set matches the hits made so far. `makes` is the cumulative
        # scoring-hit count (same score-change signal as the logged `hit`
        # column), so at fire time it's the hits from prior throws — exactly
        # the count the gray@10 / tan@25 thresholds key on. The gray/tan-dead
        # surfaces re-score those stripes to 0, so the band scan below walks
        # off the now-doomed vys toward green/red.
        active_model = self.ev_model.for_hits(self.makes)
        # Announce regime transitions only when a model is live — without
        # one the gate has no effect (the static band already targets the
        # mid-board) and the message would mislead.
        regime = regime_for_hits(self.makes)
        if regime != self.last_regime:
            print(f"  [gate] {self.makes} hits made — stripe regime now "
                  f"'{regime}' (model re-targets green/red)")
            self.last_regime = regime
        pose_y = float(poll.pose[1])
        if (
            poll.arm_centroid_vy is None
            or explore_throw
            # Outside the training data's pose_y support the band is GP
            # mean-reversion junk — seen live when the (146, 38) phantom
            # match slipped past the adapted conf gate. Static band
            # handles those passes.
            or not active_model.supports_pose(pose_y)
        ):
            return None, None
        wind_speed, _, wind_x, wind_y = _read_wind_panel(poll.frame)
        if wind_x is None:
            return None, None
        model_aim = model_vy_band(active_model, wind_x, wind_y, pose_y)
        # Calm-air A/B (#48): in dead calm the static band beats
        # the model on stripe value (n=16: 4.5 vs 2.52 pts) but
        # the sample is too thin to flip the validated default.
        # Alternate band vs model throw by throw so band-in-calm
        # accumulates under the same conditions as model-in-calm,
        # tagged band_ab/model_ab for a powered comparison later.
        # Only the calm regime is touched; the wind-conditioned
        # model path (validated #41) is unchanged.
        return model_aim, _calm_ab_arm(
            self.throws_taken + 1, wind_speed, model_aim[0], explore_throw,
        )

    def fire(self, poll: Poll, aim_mode: str, effective_threshold: float) -> dict:
        """Click. Returns the fire-time columns of the throw's DB row."""
        # Fire immediately. Bookkeeping (poll row, log line, score capture,
        # wind crop + diff + sample save) runs after the click — every ms
        # between pose detection and click landing drifts the arm a few
        # degrees off the captured release angle. Same principle as hoops;
        # see AGENTS.md "Click timing".
        fired_at = datetime.now()
        _click_center(poll.bounds)
        self.aim_skips = 0
        prev_match_y = self.prev_match_y  # _log_pose moves it on to this poll
        self._log_pose(poll, threw=1)
        px, py = poll.pose
        # Lead-up gate (commit da45a41) reverted 2026-05-24: it
        # consistently fired the up-swing/apex matches (all 7 throws at
        # +20-23° launch angle), exactly the wrong half. The hypothesis
        # was built on N=2 captured streaks at one player position; the
        # live bot at a different spawn showed the OPPOSITE pattern.
        # Insufficient data to commit to a directional rule.
        vy_desc = f"{poll.arm_centroid_vy:+d} px/s" if poll.arm_centroid_vy is not None else "?"
        print(f"Release pose at ({px},{py}), conf={poll.conf:.2f}, centroid_vy={vy_desc} [{aim_mode}] "
              f"(recent best while waiting={self.best_recent_conf:.2f}, streak={self.match_streak_len}"
              + (f", adapted thr={effective_threshold:.2f}" if effective_threshold < RELEASE_THRESHOLD else "")
              + ") — throwing")
        return {
            "fired_at": fired_at.isoformat(timespec="seconds"),
            "release_pose_x": int(px),
            "release_pose_y": int(py),
            "release_conf": float(poll.conf),
            "arm_centroid_vy_at_fire": poll.arm_centroid_vy,
            "aim_mode": aim_mode,
            "match_streak_len_before_fire": self.match_streak_len,
            "prev_match_y": prev_match_y,
        }

    def record_throw(self, poll: Poll, fire_columns: dict, aimed: Aimed | None = None) -> None:
        """Everything after the click: watch the dart land, read the
        outcome, log the throw."""
        width, height = poll.bounds[2:]
        # Snapshot wind state from the pre-click frame (still valid —
        # `frame` is the BGRA buffer captured before the pose match).
        wind_crop = crop_wind(poll.frame)
        # Capture the score region post-click: the in-game score only
        # updates after the dart lands, so the region still shows the
        # pre-throw value here.
        score_before = capture_region_gray(_HERE, "score", *poll.bounds)
        wind_columns = self._attribute_wind(poll.frame, wind_crop)
        if aimed is not None:
            wind_columns |= _wind_columns(aimed.wind)
        # Per-throw monitor folder is allocated up-front so flight frames
        # have a destination. throws_taken hasn't been incremented yet —
        # do it now so the folder index matches the meta written below.
        self.throws_taken += 1
        flight_dir: Path | None = None
        if MONITOR_MODE:
            flight_dir = make_shot_dir(MONITOR_DIR, self.throws_taken, prefix="throw")
        region = get_region(_HERE, "score", width, height)
        flight_crops = _watch_flight(poll.bounds, flight_dir, region)
        self.wait_until_uncovered(poll.bounds)
        post_frame = grab_region(*poll.bounds)
        # Read the post-throw score from THIS frame (the one saved as
        # post_throw.png) rather than a fresh grab. A separate grab can
        # catch the score one render-frame before the leading digit lands,
        # dropping it (13 -> 3) and faking a negative increment — the #40
        # "busts" were all this artifact, while the saved post_throw.png
        # always read correctly (verified across 545 throws).
        score_after = _crop_score(post_frame, region)
        # Compute the diff once so we can log AND save it to meta.
        diff_val = None
        diff_changed = None
        if score_before is not None and score_after is not None:
            diff_changed, diff_val = score_changed(score_before, score_after, threshold=SCORE_CHANGE_THRESHOLD)
        moved = _platform_moved(poll.frame, post_frame)
        if moved is not None:
            diff_changed = moved or bool(diff_changed)
        if diff_changed is not None:
            self._count_result(diff_changed, diff_val)
        score_columns = read_throw_score(score_before, flight_crops, score_after)
        trajectory = _analyse_flight(flight_dir)
        physics_columns = self._check_aim(aimed, poll.frame, flight_dir) if aimed else {}
        self._update_red_chain(score_columns["bullseye"])
        _print_stripe(score_columns, diff_changed)
        log_throw(
            self.throw_db,
            session_started=self.session_started,
            throw_idx=self.throws_taken,
            **fire_columns,
            **wind_columns,
            **trajectory,
            **score_columns,
            **physics_columns,
            hit=int(diff_changed) if diff_changed is not None else None,
            streak=self.streak,
            red_streak=self.red_streak,
            throw_dir=str(flight_dir) if flight_dir is not None else None,
            window_w=int(width),
            window_h=int(height),
            code_commit=self.code_commit,
            source="bot",
        )
        if flight_dir is not None:
            _save_monitor_throw(flight_dir, poll, wind_crop, post_frame, diff_val, diff_changed)
        self.best_recent_conf = 0.0
        # Reset streak state after the cooldown — the next match is the
        # start of a fresh swing cycle, not a continuation of this one.
        self.match_streak_len = 0
        self.prev_match_y = None
        self.arm_samples.clear()
        self.told_wind = False
        self.aiming_since = time.time()

    def _attribute_wind(self, frame: np.ndarray, wind_crop: np.ndarray | None) -> dict:
        """The wind columns of a throw's DB row, from its fire frame."""
        # (Wind-change announcements happen in the per-poll watch at the
        # top of the loop, the poll the panel flips — not here. This
        # block only attributes the fire-frame wind to the throw row.)
        n_wind_before = len(self.wind_seen)
        sample_name = match_or_save_wind_sample(wind_crop, self.wind_seen, WIND_DEDUP_THRESHOLD)
        wind = _read_wind_panel(frame)
        speed, angle, wind_x, wind_y = wind
        if speed:
            print(f"  [wind] {describe_wind(*wind)}")
        if len(self.wind_seen) > n_wind_before:
            print(f"  [wind] new wind state saved (total samples: {len(self.wind_seen)})")
        return {
            "wind_sample": sample_name,
            "wind_speed": speed,
            "wind_angle_deg": angle,
            "wind_x": wind_x,
            "wind_y": wind_y,
        }

    def _count_result(self, changed: bool, diff: float | None) -> None:
        """Count a throw as hit or miss."""
        self.attempts += 1
        diff = float("nan") if diff is None else diff
        self.misses_in_a_row = 0 if changed else self.misses_in_a_row + 1
        if changed:
            self.makes += 1
            self.streak += 1
            suffix = f" | streak {self.streak}" if self.streak >= 2 else ""
            print(f"  [score] HIT (diff={diff:.1f}) | session {self.makes}/{self.attempts}{suffix}")
            if STEAM_SCREENSHOT_ON_NINE_DART and self.streak == NINE_DART_STREAK:
                print(f"  [nine-dart] {NINE_DART_STREAK}-hit streak reached — pressing F12 for Steam screenshot")
                press_key("f12")
                # Don't reset — Steam dedupes its own screenshot key, but we
                # also don't want to spam if the streak continues past 9.
                # Reset the counter so the next screenshot only fires after
                # another full streak.
                self.streak = 0
        else:
            if self.streak > 0:
                print(f"  [streak] reset (was {self.streak})")
            self.streak = 0
            print(f"  [score] miss (diff={diff:.1f}) | session {self.makes}/{self.attempts}")

    def _update_red_chain(self, bullseye: int | None) -> None:
        # Consecutive-red chain (#56): Throwy Darts grants +1 life for
        # RED_CHAIN_FOR_LIFE bullseyes in a row. Track it distinctly from
        # the any-hit streak so a future life-banking aim policy (and the
        # analysis in docs/darts_lives_analysis.md) can key on it. Updated
        # here, where the bullseye flag exists, rather than in
        # _count_result (which runs before score_increment is known).
        # Instrumentation only — no aim change.
        self.red_streak = _next_red_streak(self.red_streak, bullseye)
        if self.red_streak and self.red_streak % RED_CHAIN_FOR_LIFE == 0:
            print(f"  [red-chain] {self.red_streak} consecutive bullseyes "
                  f"— +1 life granted (Throwy Darts: {RED_CHAIN_FOR_LIFE} reds in a row)")


def run():
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        session_started = datetime.now().isoformat(timespec="seconds")
        code_commit = current_code_commit(REPO_ROOT)
        if code_commit:
            print(f"Code commit: {code_commit}")
        throw_db = open_db(THROW_DB_PATH)
        ev_model = _fit_ev_model(throw_db)
        try:
            _run_inner(session_started, throw_db, code_commit, ev_model)
        finally:
            try:
                # log_poll doesn't commit: keep the polls since the last
                # throw, however the session ended.
                throw_db.commit()
            finally:
                throw_db.close()
                # The DB is tracked so other machines get session data via
                # `git pull`. Safe to commit here: the connection is closed.
                commit_file_if_changed(
                    REPO_ROOT,
                    "minigames/darts/assets/darts.db",
                    "chore(darts): refresh darts.db (auto)",
                )


def _fit_ev_model(throw_db: sqlite3.Connection) -> RegimeStripeModel | None:
    # E[stripe] GP (#41 step 3): wind-conditioned dy band. Fitted
    # once per session — the training set only grows between
    # sessions, and a startup fit keeps the poll loop allocation-free.
    ev_rows = fetch_stripe_rows(throw_db)
    ev_model = fit_regime_models(ev_rows)
    if ev_model is None:
        print(f"stripe EV model: data floor not met ({len(ev_rows)} rows "
              f"< {STRIPE_MIN_SAMPLES}) — static vy band [{VY_AIM_LO},{VY_AIM_HI}] px/s")
        return None
    print(f"stripe EV model: fitted on {len(ev_rows)} throws — "
          f"wind-conditioned dy band live (#41 step 3)")
    print(f"  throw-count gate (#51): gray (+1) -> 0 after hit "
          f"{GRAY_DEAD_AFTER_HITS}, tan (+2) -> 0 after hit "
          f"{TAN_DEAD_AFTER_HITS} — model re-targets green/red late-game")
    print(f"  calm-air A/B (#48): wind < {CALM_WIND_MAX} mph alternates "
          f"static band (band_ab) vs model (model_ab) over the throws that don't explore")
    n_band_ab, n_model_ab = calm_ab_counts(throw_db, CALM_WIND_MAX)
    print(f"    progress: {n_band_ab} band_ab / {n_model_ab} model_ab "
          f"calm throws logged so far (~50 band_ab needed to compare)")
    return ev_model


def _run_inner(
    session_started: str,
    throw_db: sqlite3.Connection,
    code_commit: str | None,
    ev_model: RegimeStripeModel | None,
):
    print(f"Darts bot starting — tracking window {WINDOW_TITLE!r}. Move mouse to a corner to abort.")
    time.sleep(2)
    wind_seen = load_wind_samples()
    if wind_seen:
        print(f"Loaded {len(wind_seen)} existing wind samples; will only save new states.")
    bot = DartsRun(session_started, throw_db, code_commit, ev_model, wind_seen)

    while True:
        check_failsafe()
        try:
            bounds = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(1)
            continue

        if bot.wait_until_uncovered(bounds):
            continue
        if AIM == "physics" and bot.misses_in_a_row >= MAX_MISSES_IN_A_ROW:
            print(f"{MAX_MISSES_IN_A_ROW} misses in a row — stopping, something is being misread. "
                  f"The game is still open. Final session: {bot.makes}/{bot.attempts} hits.")
            return

        seen_at = time.time()
        frame = grab_region(*bounds)

        # Mid-swing every frame counts, so the slow checks below wait until
        # the arm is out of sight or the dart is thrown.
        if bot.arm_samples:
            if not bot.aim_by_physics(bounds, frame, seen_at):
                bot.arm_samples.clear()
            continue

        # Fast template check for the game-over screen first. Returns
        # (False, 0.0) if the template hasn't been captured yet — falls
        # through to the no-pose timeout heuristic below.
        is_over, go_conf = find_game_over(frame)
        if is_over:
            print(f"Game over detected (conf={go_conf:.2f}). Final session: "
                  f"{bot.makes}/{bot.attempts} hits.")
            return

        bot.announce_wind_change(frame)
        if bot.aim_by_physics(bounds, frame, seen_at):
            continue
        poll = bot.read_poll(bounds, frame, go_conf)
        effective_threshold = _effective_release_threshold(
            time.time() - bot.drought_start, bot.best_recent_conf, RELEASE_THRESHOLD,
        )
        if poll.conf < effective_threshold:
            if bot.handle_no_pose(poll):
                return
        elif not bot.skip_wrong_moment(poll):
            aim_mode = bot.choose_aim(poll)
            if aim_mode is not None:
                fire_columns = bot.fire(poll, aim_mode, effective_threshold)
                bot.record_throw(poll, fire_columns)
                continue
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    run()
