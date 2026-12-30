"""Hoops bot: main loop and per-minigame config.

The targeting/outcome design (bounce-aware arrival, per-hoop firing
direction, velocity instrumentation, respawn-corrected make detection,
free-shot exploration) is the product of the June 2026 miss
investigation — rationale and evidence in docs/hoops_findings.md and
issue #37.
"""
import os
import sqlite3
import statistics
import time
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.input import click, random_delay, check_failsafe
from common.monitor import make_shot_dir, save_frame, save_meta
from common.score_diff import capture_region_gray
from common.session_log import session_log
from common.git_info import current_code_commit
from minigames.hoops import physics
from minigames.hoops.shot_log import (
    open_db, log_shot, set_make, fetch_makes, fetch_clean_trajectories, fetch_release_delays,
    fetch_vy_labeled,
)
from common.predictor import fit_knn, fit_bivariate, fit_gp, fit_trajectory_knn, fit_trajectory_gp, fit_trajectory_rf, fit_make_prob
from common.auto_commit import commit_file_if_changed
from minigames.hoops.review_nag import maybe_print_nag
from common.ball_trajectory import analyse_shot_dir, summarise_trajectory
from common.score_ocr import template_then_tesseract
from common.window import get_bounds, WindowNotFoundError
from minigames.hoops.aim import (
    COLD_START_OFFSET, PERTURBATION_BOB_MARGIN, _HoopTracking, _apply_back_rim_nudge,
    _clamp_to_bob, _compute_offset, _explore_target, _perturbation_for, _predicted_std,
    _retarget_within_bob,
)
from minigames.hoops.detector import (
    count_lives, find_rim, find_platform, find_game_over, find_game_prompt, track_ball_to_hoop,
)
from minigames.hoops.make_detection import (
    _classify_clean_make, _log_shot_result, _respawn_implies_make,
    _score_implies_prev_make,
)
from minigames.hoops.motion import (
    OVAL_X_RANGE_PX, _crossing_candidates, _direction, _motion_columns, _oval_active,
    _platform_x_range,
)

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
SHOT_DB_PATH = _HERE / "assets" / "shots.db"

read_score = template_then_tesseract(_HERE / "assets" / "digit_templates")

WINDOW_TITLE = "Legends Of Idleon"
POLL_INTERVAL = 0.005  # Tight loop: each find_platform call already takes
                       # ~15-30ms (multi-scale matching), so this sleep is
                       # mostly irrelevant — we're CPU-bound on the matcher.
                       # Lowered from 0.02 anyway to make sure sleep isn't
                       # the bottleneck on cycles where matching is fast.

# Run find_game_over only every Nth main-loop tick — it's a full-frame
# multi-scale match (112ms profiled) for a persistent terminal screen.
# Worst-case added detection latency is (N-1) ticks (~a quarter second);
# the 5s rim-missing bail is the backstop either way.
GAME_OVER_CHECK_EVERY = 5

# Game-over near-miss capture: a banner that scores in [floor, 0.7) almost
# matched but fell under find_game_over's threshold — the suspected
# higher-score-variant failure. Save the first such frame per run so the
# failing banner can be inspected and the template re-picked / the threshold
# re-set from real data (we currently have no frame of a failing banner — the
# rim-missing diagnostics are all post-banner overworld views). The floor is
# above the ~0.59 whole-frame noise seen on the overworld, so overworld noise
# isn't logged as a candidate banner.
GAME_OVER_NEARMISS_FLOOR = 0.6

OVAL_FIRE_INTERVAL_MS = 1000  # min gap between collect-fires in the oval

# Throttle (s) for the hoop horizontal-motion sampler (#76). The poll loop
# is CV-bound at ~POLL_INTERVAL, so re-running find_rim every tick would
# roughly double per-tick CV cost; 100ms bounds the extra rim matches to
# ~10/s while still giving ~15 samples over the ~1.5s flight window — ample
# for a hoop_vx slope and the oscillation range.
HOOP_SAMPLE_INTERVAL_S = 0.1

# Score>=10 hoop drift (measured 2026-06-10 from flight frames: the hoop
# sweeps horizontally at ~15-35 px/s, oscillating at constant y with
# occasional vertical steps). Aim read at target acquisition is stale by
# seconds at fire time — good aim at a ghost. When the platform closes
# on the target, refresh the hoop fix and carry the chosen offset to the
# fresh position. The refresh happens during the wait, never between the
# fire decision and the click (AGENTS.md click-timing rule), and only at
# 10+ where drift exists (find_rim costs ~30-80ms per call).
DRIFT_SCORE_MIN = 10
DRIFT_REDETECT_APPROACH_PX = 60

# Accepted window around target_y (pixels) when deciding to fire. Was 2,
# bumped to 6 — at 2, the in_window branch almost never fires and we rely
# entirely on "crossed", which catches the cross between samples and
# reports a sample-after-cross platform_y that's variably 0-20px past
# target. Wider in_window catches more shots near target with consistent
# platform_y, reducing variance in fire timing.
Y_TOLERANCE = 6

# Which predictor implementation to use for the make-zone target_y:
#   "knn"             — KNN over past makes, inverse-distance weighted
#                       (k=3). Adapts to local curvature; recommended
#                       baseline.
#   "bivariate"       — linear OLS for target_y = a*hoop_y + b*hoop_x + c.
#                       Faster but biased in regions far from the
#                       training-data cluster (needed hardcoded overrides
#                       historically).
#   "gp"              — Gaussian Process regression (sklearn, anisotropic
#                       RBF). Same interface as KNN/bivariate via
#                       predict(); also exposes predict_with_std() so
#                       future logic can gate or perturb based on
#                       uncertainty. See docs/predictors.md.
#   "trajectory_knn"  — 3D KNN on (hoop_y, hoop_x, platform_y) → ball_
#                       landing_x, fit on every shot (make or miss). At
#                       predict time scans candidate platform_y values
#                       and picks the one whose modelled landing_x is
#                       closest to hoop_x. Lets the predictor learn from
#                       misses as well as makes. See GitHub issue #17.
#   "trajectory_gp"   — Same trajectory-regression shape as
#                       trajectory_knn but uses a 3D GP for the landing
#                       surface. Smoother fit than KNN in sparse 3D
#                       regions; exposes posterior variance for future
#                       uncertainty-aware logic. See GitHub issue #21.
#   "trajectory_rf"   — Same shape with a sklearn random forest. Trees
#                       handle interactions naturally and are robust
#                       on noisy small data; complementary to GP
#                       (smooth) and KNN (local).
#   "make_prob"       — GP classifier P(make | hoop pos, platform_y,
#                       platform_vy); ranks live (platform_y, vy, dir)
#                       candidates and fires the argmax. Falls back to
#                       the per-direction regressors until the labeled-
#                       vy data floor is met. See GitHub issue #38.
#
#   "physics"         — the game's own formulas (physics.py): simulates
#                       the shot for every click time ahead and clicks
#                       in the middle of a scoring stretch. Handles the
#                       sliding hoop (score 10+) and the circling
#                       platform (20+). Falls back to make_prob while
#                       it can't fit the motion or the window is
#                       another size.
#
# The launcher's Bots tab exposes a Predictor dropdown that sets the
# HOOPS_PREDICTOR_KIND env var; this constant is the default when the
# env var is unset (e.g. running `uv run hoops` directly).
#
# Default promoted "make_prob" → "physics" 2026-12-30 (#76): 51/51 in its
# first live game, Wilson 95% CI [93.0%, 100%], against 49.7-67.6% for
# make_prob's model picks (n=112). docs/hoops_findings.md has the replays.
# Before that, "gp" → "make_prob" 2026-06-10 (#38): 55/83 = 66.3%
# post-policy non-explore makes, Wilson 95% CI [0.556, 0.755] — lower
# bound clear of the #37 policy stack's entire CI [0.273, 0.433]
# (n=132). Per-session rates 57-77% with no decay. Measured by
# scripts/check_38_promotion.py.
PREDICTOR_KIND = os.environ.get("HOOPS_PREDICTOR_KIND", "physics")

# Physics aim: how much motion to watch before planning, how far ahead to
# look, and when to give up and let make_prob take the shot.
PHYSICS_BOB_SPAN_S = 1.5
PHYSICS_HOOP_STILL_SPAN_S = 0.6
PHYSICS_HOOP_SLIDE_SPAN_S = 2.5
PHYSICS_MAX_RMS_PX = 5.0
PHYSICS_LEAD_S = 0.6         # planning takes up to ~0.3s; never plan a click sooner
PHYSICS_HORIZON_S = 8.0      # with the watching before it, stays inside the patience
PHYSICS_REPLAN_S = 1.5       # refresh a sliding hoop's plan this often
PHYSICS_WAIT_CLICK_S = 0.35  # sleep to the click when it is this close
PHYSICS_PATIENCE_S = 15.0    # leaves make_prob time to shoot before NO_SHOT_BAIL_S

# Required direction of platform motion to fire. "up", "down", or "any".
# Back to "up" after dir=down sweep on hoop_y=448: offsets 60->10 all hit
# the front of the rim (5px short, plateaued). Hypothesis: launch inherits
# platform velocity, so dir=down imparts downward bias → flat arc. dir=up
# adds upward bias → higher arc → more time aloft → more horizontal range.
# Earlier "dir=up overshot" note was at hoop_y=337 (much higher hoop, easier
# to overshoot); at lower hoops it should land closer to right.
REQUIRED_DIRECTION = "up"

# Per-hoop direction override: at very low hoops, dir=up is PROVEN futile —
# a 56-shot exploration sweep at (691,550) (session 2026-06-09 21:41)
# covered the full bob range (platform_y 294-502, vy -175..+66) and every
# shot landed at least ~68px past the hoop; the only launch state that even
# reaches the hoop's x is the bob-bottom flat arc, which clanks off the
# structure. dir=down imparts downward bias → flatter, shorter arc — the
# 2026-05 dir=down sweep plateaued "5px short of the rim front" at
# hoop_y=448, and SHORTER is exactly what y>=530 hoops need. Threshold set
# from the sessions where up was mapped futile (hoop_y 534-550); the
# 480-529 band stays on "up" until data says otherwise.
LOW_HOOP_DOWN_THRESHOLD = 530

# The near "clank band" (x<=640) briefly fired dir=down too
# (2026-06-09 b757b85, reverted 2026-06-10): a 39-shot exploration sweep
# at (631,326) reached the hoop from the whole bob range without one
# make (peaks 531-733, 0/39), and the all-time record says dir=up DOES
# make in the band (~18%, 36 makes incl. at (630,325)/(634,322)) — the
# 2/36 that justified the override was the vy-instrumented slice only.
# Band clanks are probabilistic under dir=up, not categorical; that's
# #38's job, with both direction curves now mapped for free.

# Click position is fixed at the hoop (hoop_x, hoop_y). Earlier experiments
# (May 3 click_sweep + click_extreme) confirmed click position has no
# measurable effect on ball trajectory — the only thing that matters is
# the platform's position at click time (driven by the offset). Keeping
# click-at-hoop as a sane default; could click anywhere with the same
# result.

# Wait after clicking so the ball can travel, land, and the score animation
# completes. Was 2.0 — but observed ball arrival at the rim is ~2.9s and the
# score updates after that. With 2.0s the post_shot snapshot consistently
# captured the OLD score, so every make was logged as miss (the next shot's
# pre_shot would show the updated score, but we don't compare across shots).
POST_SHOT_COOLDOWN = 4.0

# Monitor mode: per-shot subfolder under assets/monitor/ with pre/post-shot
# screenshots, all flight frames captured during the post-shot cooldown (so
# we can see the full ball flight for offline review and ball-template
# extraction), and a meta.txt with shot details. Heavyweight (~200KB per
# shot) but invaluable for tuning offline. Toggle off in production.
MONITOR_MODE = True
MONITOR_DIR = _HERE / "assets" / "monitor"

# Capture flight frames during the post-shot cooldown. Used to record the
# actual ball trajectory for offline offset tuning and the trajectory
# predictors.
MONITOR_FLIGHT = True
FLIGHT_POLL = 0.05

# Backstop for any fire-gate deadlock: if a target has been set this long
# without a shot, drop it and re-detect/recompute. The known deadlock is a
# target at the exact bob extreme on the session's first hoop (see
# _retarget_within_bob), but the watchdog also catches modes we haven't met.
STALE_TARGET_TIMEOUT_S = 60.0

# Final catch-all session-bail: once the game has actually started (>=1 shot
# fired), if NO shot fires for this long the run is stuck and must end. The
# other watchdogs can all be defeated together when the game-over screen is up
# but its template variant doesn't match AND find_rim returns a phantom
# low-confidence "rim": the rim-missing 5s bail never fires (rim "present"),
# the platform-not-found path only clears the target, and the stale-target
# 60s watchdog never accumulates (the target keeps getting cleared and reset).
# That looped forever on 2026-06-15 (session_20260615_035159: platform-not-
# found / rim@0.48 repeating). This bail depends on nothing but wall-clock
# since the last shot, so it always exits.
NO_SHOT_BAIL_S = 30.0


def _required_direction_for(hoop_y: int, hoop_x: int) -> str:
    """Direction policy: dir=down at very low hoops (exhaustively
    validated in both directions — see LOW_HOOP_DOWN_THRESHOLD), the
    default direction everywhere else."""
    if hoop_y >= LOW_HOOP_DOWN_THRESHOLD:
        return "down"
    return REQUIRED_DIRECTION


def _should_refresh_hoop(session_score: int, py: int, target_y: int) -> bool:
    """True when the drifting-hoop re-aim should run this poll: score in
    drift territory and the platform closing on the target."""
    return (
        session_score >= DRIFT_SCORE_MIN
        and abs(py - target_y) <= DRIFT_REDETECT_APPROACH_PX
    )


def _save_diagnostic(name: str, frame) -> Path:
    """Save a frame the bot couldn't make sense of to assets/diagnostics/."""
    diag_dir = _HERE / "assets" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    path = diag_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.png"
    save_frame(path, frame)
    return path


def _flight_trajectory(shot_dir: Path | None, hoop_x: int, hoop_y: int) -> dict:
    """Ball trajectory metrics from the captured flight frames; all None when
    there are no frames or the analysis fails."""
    if shot_dir is not None and MONITOR_FLIGHT:
        try:
            return analyse_shot_dir(shot_dir, hoop_x, hoop_y)
        except Exception as e:
            print(f"  [trajectory] analysis failed (non-fatal): {e}")
    return summarise_trajectory([], hoop_x, hoop_y)


class _Hoop(NamedTuple):
    """A rim fix: where find_rim saw the hoop."""
    x: int
    y: int
    conf: float
    scale: float


def _hoop_moved(a: tuple, b: tuple) -> bool:
    """Whether two (x, y) hoop positions differ. Use ±2px tolerance to absorb
    detector jitter — a hoop "in the same place" matches if both x and y are
    within a couple of pixels."""
    return abs(a[0] - b[0]) > 2 or abs(a[1] - b[1]) > 2


@dataclass
class _Target:
    """Everything _select_target decided for the current hoop."""
    target_y: int
    offset: int
    perturbation: int
    predicted_offset: int
    target_source: str   # "predictor" | "sweep" | "explore" | "model" | "physics"
    required_dir: str
    predictor_fit: bool  # whether a fitted predictor (vs cold start) aimed this
    # Back-rim recovery A/B arm (#97): "nudge" | "control" | None. Non-None
    # only on a shot fired right after a detected back-rim bounce-out at this
    # hoop. Logged to shots.back_rim_recovery for the nudge-vs-control gate.
    back_rim_recovery: str | None = None

    def move_to(self, target_y: int, hoop_y: int) -> None:
        self.target_y = target_y
        self.offset = target_y - hoop_y


@dataclass
class _Fire:
    """The platform sample that opened the fire gate."""
    px: int
    py: int
    eff_target_y: int
    clamped: bool
    direction: str


@dataclass
class _FiredShot:
    """Everything known at fire time about a shot that was just clicked.
    _record_shot_outcome fills in the rest (score, trajectory, verdict)."""
    idx: int
    fired_at: str
    time_since_last_shot_ms: int | None
    prompt_visible_before: bool
    score_before: object
    lives_before: int
    shot_dir: Path | None
    fire: _Fire
    clicked_at: float


@dataclass
class _Session:
    """One bot session: the state the main loop's steps share, and the steps."""
    session_started: str
    shot_db: sqlite3.Connection
    predictors: dict
    code_commit: str | None

    window: tuple[int, int, int, int] = (0, 0, 0, 0)  # left, top, width, height
    frame_at: float = 0.0  # when the current frame was grabbed
    tick: int = 0  # for the every-Nth-tick game-over check
    go_nearmiss_saved: bool = False  # one game-over near-miss frame saved per run
    oval_announced: bool = False  # print the 20-make oval transition once (#59)

    hoop: _Hoop | None = None
    target: _Target | None = None
    target_set_at: float = 0.0  # for the stale-target watchdog
    hoop_missing_since: float | None = None  # for exit-when-stuck
    platform_missing_since: float | None = None  # no-platform bail (00:40 runaway)

    platform_history: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    prev_py: int | None = None
    # range_samples is (timestamp, px, py) — the timestamp lets us
    # estimate bob_period_ms via _estimate_bob_period_ms.
    range_samples: deque[tuple[float, int, int]] = field(default_factory=lambda: deque(maxlen=200))
    # Hoop horizontal-motion buffer (#76): (ts, hoop_x, hoop_y), the rim
    # counterpart of range_samples. Sampled on a throttle (HOOP_SAMPLE_INTERVAL_S)
    # so hoop_vx + the oscillation range can be logged per shot — the aim
    # path that locks hoop_x at target-set is unchanged.
    hoop_samples: deque[tuple[float, int, int]] = field(default_factory=lambda: deque(maxlen=200))
    last_hoop_sample: float = 0.0
    # Physics aim: the bob fit, the planned click, and measured click->release
    # delays (newest last).
    bob: physics.Sine | None = None
    plan: physics.Plan | None = None
    planned_at: float = 0.0
    release_delays: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    # Fire-window diagnostics. Reset every range-log window so we see a rate
    # rather than a monotonically-growing total. y_open = py near target_y.
    last_range_log: float = field(default_factory=time.time)
    cycles_window: int = 0
    y_open_window: int = 0

    stats: dict = field(default_factory=lambda: {"makes": 0, "attempts": 0, "session_score": 0})
    # Per-hoop sweep state — reset when the hoop position changes (after
    # a make, the game spawns a new hoop).
    tracking: _HoopTracking = field(default_factory=_HoopTracking)
    # State of the most recent logged shot, kept so a hoop respawn can
    # retroactively correct a make the OCR failed to confirm.
    last_shot: dict | None = None
    last_fired_at_ms: float | None = None  # for time_since_last_shot_ms

    # --- when to stop -----------------------------------------------------

    def game_is_over(self, frame) -> bool:
        # Stop cleanly when the trial ends. Checked every Nth tick only:
        # the full-frame match is the single largest per-tick cost
        # (112ms, profiled 2026-06-10). CORRECTION (2026-06-11, the
        # 00:40 runaway): the game-over BANNER is a ~3-4s timed window,
        # not a persistent terminal state — and the bot spends most of
        # it blind inside _record_shot_outcome (~6s of flight capture +
        # OCR per shot). The banner matches the template at conf ~0.92
        # (true-positive frames now on disk: monitor/shot_007_004117/);
        # the old "no true positive above 0.574" record was measured on
        # NON-banner frames. After the banner, the rim/platform remain
        # rendered (rim matched 0.98 on the banner screen), so the
        # rim-missing bail can't catch it either. Hence: every shot
        # outcome resets `tick` below so the FIRST post-shot iteration
        # always runs this check, inside the banner window.
        self.tick += 1
        if self.tick % GAME_OVER_CHECK_EVERY != 1:
            return False
        is_over, go_conf = find_game_over(frame)
        if is_over:
            print(f"Game over detected (conf={go_conf:.2f}). Final session: {self.stats['makes']}/{self.stats['attempts']} makes.")
            return True
        # A near-miss (almost matched but under threshold) is the prime
        # suspect for an unrecognised game-over variant — capture it once.
        if not self.go_nearmiss_saved and GAME_OVER_NEARMISS_FLOOR <= go_conf < 0.7:
            self.go_nearmiss_saved = True
            path = _save_diagnostic(f"go_nearmiss_{go_conf:.2f}", frame)
            print(f"  [game-over near-miss] conf={go_conf:.2f} (<0.70) — saved "
                  f"{path.name}; re-pick the template (hoops-pick-game-over) if it's a banner.")
        return False

    def stuck_without_shots(self, frame) -> bool:
        # Catch-all stuck-bail: the game has started (>=1 shot) but nothing has
        # fired for NO_SHOT_BAIL_S — the run is wedged (e.g. an unmatched
        # game-over screen variant + a phantom low-conf rim defeating the other
        # bails; see NO_SHOT_BAIL_S). Save the frame so the unrecognised screen
        # can be inspected / re-picked, then exit.
        if (self.last_fired_at_ms is None
                or time.time() * 1000.0 - self.last_fired_at_ms <= NO_SHOT_BAIL_S * 1000.0):
            return False
        path = _save_diagnostic("noshot", frame)
        print(f"No shot fired in {NO_SHOT_BAIL_S:.0f}s — bailing out (game over "
              f"likely undetected; saved {path.name} — if it's a new "
              f"game-over variant, re-run hoops-pick-game-over). "
              f"Final session: {self.stats['makes']}/{self.stats['attempts']} makes.")
        return True

    def rim_gone_too_long(self, frame, best_conf: float) -> bool:
        if self.hoop_missing_since is None:
            self.hoop_missing_since = time.time()
            # Save the very first frame where the rim isn't found,
            # for offline review. Goes to assets/diagnostics/.
            print(f"Saved diagnostic frame to {_save_diagnostic('missing', frame)}")
        elapsed = time.time() - self.hoop_missing_since
        print(f"Rim not found (best confidence={best_conf:.2f}, missing for {elapsed:.0f}s)")
        # 5s (was 20): if the rim is gone for more than a few seconds,
        # we're almost certainly out of the minigame — either the
        # game-over screen is up (template may not match the higher-
        # score variant) or a stray click has dropped us back to the
        # world view. Either way, 20s of dead-time polling is wasted.
        # See diagnostics/missing_20260523_230553.png for the canonical
        # "back in world" failure that motivated tightening.
        if elapsed > 5:
            print("Rim invisible for >5s — bailing out (likely game over or exited minigame).")
            return True
        return False

    # --- picking a target -------------------------------------------------

    def drop_stale_target(self) -> None:
        if self.target is not None and time.time() - self.target_set_at > STALE_TARGET_TIMEOUT_S:
            print(
                f"  [stale] no shot for {STALE_TARGET_TIMEOUT_S:.0f}s at target_y={self.target.target_y} — "
                f"re-detecting hoop and recomputing target"
            )
            self.target = None

    def aim_at(self, hoop: _Hoop, frame) -> None:
        self.hoop_missing_since = None
        self.hoop = hoop
        # Reset miss tracking if the hoop has moved (i.e., last shot made
        # and a new hoop spawned).
        new_key = (hoop.x, hoop.y)
        if self.tracking.key is None or _hoop_moved(new_key, self.tracking.key):
            self._retro_make_from_respawn(new_key)
            self.tracking.reset_for_new_hoop(new_key)
        self.target = self._select_target(frame)
        self.target_set_at = time.time()

    def _bob_ys(self) -> list[int] | None:
        """Buffered platform y samples, or None until there are enough of
        them to know the bob range."""
        if len(self.range_samples) < 40:
            return None
        return [p[2] for p in self.range_samples]

    def _select_target(self, frame) -> _Target:
        """Pick this hoop's firing direction, predictor, and target_y —
        predictor aim plus the miss-driven sweep, overridden by free-shot
        exploration while the start prompt is up, then capped inside the
        observed bob range."""
        hoop, tracking = self.hoop, self.tracking
        required_dir = _required_direction_for(hoop.y, hoop.x)
        predictor = self.predictors.get(required_dir)
        base_offset = _compute_offset(hoop.y, hoop.x, predictor)
        predictor_sigma = _predicted_std(hoop.y, hoop.x, predictor)
        # Back-rim recovery (#97): on the "nudge" A/B arm, force a directional
        # shorter step after the prior shot back-rimmed at this hoop. The arm was
        # set in the miss branch (_HoopTracking.after_shot); it flows through both the
        # predictor offset (below) and the model offset, since both add
        # `perturbation`. The make_prob argmax itself is NOT touched — only the
        # offset added around the chosen state shifts. Cleared in the explore
        # branch so free pre-game shots are never nudged or tagged.
        perturbation = _apply_back_rim_nudge(
            _perturbation_for(tracking.misses, predictor_sigma), tracking.pending_nudge_arm,
        )
        offset = base_offset + perturbation
        target = _Target(
            target_y=hoop.y + offset,
            offset=offset,
            perturbation=perturbation,
            predicted_offset=base_offset,
            target_source="sweep" if perturbation else "predictor",
            required_dir=required_dir,
            predictor_fit=predictor is not None,
            back_rim_recovery=tracking.pending_nudge_arm,
        )
        model_tag = self._aim_with_model(target)
        if self._explore_free_shot(target, frame):
            model_tag = ""  # exploration overrides the model's pick
        cap_tag = self._cap_target(target)

        if target.target_source == "explore":
            tag = f", explore (free shot, {tracking.shots} fired at this hoop)"
        else:
            tag = f", perturb={target.perturbation:+d} (miss #{tracking.misses})" if target.perturbation else ""
        override_tag = f" [override: predicted={target.predicted_offset}]" if base_offset != target.predicted_offset else ""
        sigma_tag = f" (σ={predictor_sigma:.1f})" if predictor_sigma is not None else ""
        dir_tag = f", dir={target.required_dir}" if target.required_dir != REQUIRED_DIRECTION else ""
        back_rim_tag = f" [back-rim recovery: {target.back_rim_recovery}]" if target.back_rim_recovery else ""
        print(f"Hoop rim at ({hoop.x},{hoop.y}) (conf={hoop.conf:.2f}){sigma_tag}, offset={target.offset}{tag}{override_tag}{cap_tag}{model_tag}{dir_tag}{back_rim_tag}, target launch y={target.target_y}")
        return target

    def _aim_with_model(self, target: _Target) -> str:
        """Make-probability override (#38): rank the live (platform_y, vy,
        dir) candidates from the bob buffer and fire at the most makeable
        state — direction included, so the model can out-vote the
        hand-drawn direction policy where it has the data. Falls through
        to the per-direction predictor when the model or buffer is thin.
        The miss-sweep perturbation still applies around the model's pick.
        Returns the log tag, empty when the model didn't aim."""
        model = self.predictors.get("make_prob")
        if model is None or not self._bob_ys():
            return ""
        cands = _crossing_candidates(list(self.range_samples))
        if not cands:
            return ""
        probs = model.score_candidates(
            self.hoop.y, self.hoop.x, [(y, vy) for y, vy, _d in cands],
        )
        best_i = max(range(len(cands)), key=lambda i: probs[i])
        best_y, best_vy, best_dir = cands[best_i]
        target.required_dir = best_dir
        target.predicted_offset = best_y - self.hoop.y
        target.move_to(best_y + target.perturbation, self.hoop.y)
        target.target_source = "model"
        target.predictor_fit = True
        return f" [model p={probs[best_i]:.2f} @ y={best_y} vy~{best_vy:+.0f} dir={best_dir}]"

    def _explore_free_shot(self, target: _Target, frame) -> bool:
        """Free-shot exploration: pre-game misses cost no lives, so once the
        predictor-aimed first shot has missed, sample targets across the
        whole bob range instead of grinding the predictor's neighborhood —
        every free shot becomes a (platform_y, vy) → outcome training row
        (#37). The prompt check costs one template match, only on shots
        where the target is being (re)computed."""
        ys = self._bob_ys()
        if self.tracking.shots < 1 or not ys or not find_game_prompt(frame)[0]:
            return False
        explore_y = _explore_target(ys)
        if explore_y is None:
            return False
        target.move_to(explore_y, self.hoop.y)
        target.perturbation = target.offset - target.predicted_offset
        target.target_source = "explore"
        target.back_rim_recovery = None  # free shots are never nudged or A/B-tagged
        return True

    def _cap_target(self, target: _Target) -> str:
        """Cap target_y inside the platform's observed bob range with a small
        margin so the platform passes through (rather than only kissing at
        the apex). Without this, a perturbation that lands target_y exactly
        at ymin/ymax produces a stuck loop: the dir=up + position-matched
        sample is ephemeral at the bob extreme, and the bot spins waiting
        for it (observed 2026-05-09 in session 20:18:44, perturb +16 →
        target=510, bob ymax=510, never fired).
        Returns the log tag, empty when the target was already inside."""
        ys = self._bob_ys()
        if not ys:
            return ""
        ymin_seen, ymax_seen = min(ys), max(ys)
        upper = ymax_seen - PERTURBATION_BOB_MARGIN
        lower = ymin_seen + PERTURBATION_BOB_MARGIN
        wanted = target.target_y
        if upper >= lower and wanted > upper:
            target.move_to(upper, self.hoop.y)
            return f" [capped target_y {wanted}->{upper}, bob ymax={ymax_seen}]"
        if upper >= lower and wanted < lower:
            target.move_to(lower, self.hoop.y)
            return f" [capped target_y {wanted}->{lower}, bob ymin={ymin_seen}]"
        return ""

    # --- waiting for the platform -----------------------------------------

    def locate_platform(self, frame) -> tuple[int, int] | None:
        """Find the platform and buffer the sample; None when it isn't seen."""
        platform_pos, platform_conf = find_platform(frame)
        if platform_pos is None:
            # No-platform bail (2026-06-11): this path used to sleep and
            # continue forever, silently — with a target set the rim
            # check above is skipped too, so a screen with neither
            # platform nor a way to detect game over kept the bot alive
            # ~65s until the stale-target watchdog (the 00:40 runaway).
            # Mirror the rim-missing rule: platform continuously gone
            # for >5s clears the target, handing control back to the
            # rim-seek path, whose own 5s bail ends the session.
            if self.platform_missing_since is None:
                self.platform_missing_since = time.time()
            elif time.time() - self.platform_missing_since > 5:
                print(f"Platform not found for >5s (best conf={platform_conf:.2f}) — "
                      f"clearing target and re-seeking the rim.")
                self.target = None
                self.platform_missing_since = None
            return None
        self.platform_missing_since = None
        px, py = platform_pos
        self.platform_history.append(py)
        self.range_samples.append((self.frame_at, px, py))
        return px, py

    def sample_hoop_motion(self, frame) -> None:
        # Hoop horizontal-motion sampler (#76). The aim locks hoop_x once at
        # target-set (~find_rim above) and the ball flies ~1.5s more, so a
        # horizontally-oscillating hoop is stale by arrival. Sample the rim
        # on a throttle into its own buffer — purely for the hoop_vx /
        # oscillation-range diagnostics logged per shot; the aim is untouched.
        # Reuses `frame` already grabbed this tick (no extra capture).
        now = self.frame_at
        if now - self.last_hoop_sample >= HOOP_SAMPLE_INTERVAL_S:
            pos, _conf, _scale = find_rim(frame)
            if pos is not None:
                self.hoop_samples.append((now, int(pos[0]), int(pos[1])))
            self.last_hoop_sample = now

    def log_platform_range(self) -> None:
        if time.time() - self.last_range_log <= 3.0:
            return
        xs = [p[1] for p in self.range_samples]
        ys = [p[2] for p in self.range_samples]
        y_pct = (100 * self.y_open_window / self.cycles_window) if self.cycles_window else 0
        print(
            f"  [diag] platform last 200 samples: x={min(xs)}..{max(xs)}, "
            f"y={min(ys)}..{max(ys)}, target_y={self.target.target_y} | "
            f"fire-window {self.cycles_window} cyc: y={y_pct:.0f}%"
        )
        self.last_range_log = time.time()
        self.cycles_window = 0
        self.y_open_window = 0

    def follow_drifting_hoop(self, frame, py: int) -> None:
        # Drifting-hoop re-aim (score >= 10): refresh the hoop fix while
        # the platform closes on the target, carrying the chosen offset
        # to the fresh position (see DRIFT_SCORE_MIN rationale).
        target = self.target
        if not _should_refresh_hoop(self.stats["session_score"], py, target.target_y):
            return
        pos, conf, scale = find_rim(frame)
        if pos is not None and conf >= 0.9 and _hoop_moved(pos, self.hoop):
            fresh = _Hoop(*pos, conf, scale)
            print(f"  [drift] hoop ({self.hoop.x},{self.hoop.y}) -> ({fresh.x},{fresh.y}) — re-aiming with offset {target.offset:+d}")
            self.hoop = fresh
            target.target_y = fresh.y + target.offset

    def pull_target_off_bob_extreme(self) -> None:
        # Re-apply the bob-margin cap now that bob samples exist. The cap at
        # hoop-detection time can't fire on the session's first hoop (no
        # samples yet) — a target at the exact bob extreme deadlocks the
        # fire gate (see _retarget_within_bob).
        ys = self._bob_ys()
        if not ys:
            return
        old_target = self.target.target_y
        new_target = _retarget_within_bob(old_target, ys)
        if new_target != old_target:
            print(
                f"  [cap] target_y {old_target} within {PERTURBATION_BOB_MARGIN}px of bob extreme "
                f"({min(ys)}..{max(ys)}) -> {new_target}"
            )
            self.target.move_to(new_target, self.hoop.y)

    def fire_decision(self, px: int, py: int) -> _Fire | None:
        """Whether to shoot on this platform sample; None = keep waiting."""
        target = self.target
        ys = self._bob_ys()
        effective_target_y, clamped = _clamp_to_bob(target.target_y, ys) if ys else (target.target_y, False)
        # Either py is inside the tolerance window, OR the platform crossed the
        # target between this sample and the previous one (catches the fast
        # mid-bob region where ±tolerance is narrower than per-sample movement).
        # When clamped, target_y is unreachable; the platform only kisses
        # effective_target_y (its bob max) for a single sample per cycle. The
        # tolerance is the same there; only the direction gate below is bypassed.
        in_window = abs(py - effective_target_y) <= Y_TOLERANCE
        crossed = self.prev_py is not None and (
            (self.prev_py - effective_target_y) * (py - effective_target_y) < 0
        )
        # Fire-window diagnostic counter (per-cycle, reset each 3s log).
        self.cycles_window += 1
        # 20-make oval phase (#59): once the platform's x-spread opens up it's
        # tracing the clockwise oval, where the fixed-x make_prob target is
        # never satisfied (fire-window -> 0%) so the bot stalls and false-
        # bails. Fire-to-collect: fire on a cooldown to log oval shots
        # (platform_x/y/vx/vy + outcome) for the future 2-D aim, rather than
        # stalling. Entirely gated on oval_active, so the validated pre-oval
        # path is unchanged. (Aim here is still the bob target, so these
        # mostly miss — the value is the logged 2-D state, not the make.)
        oval_active = self._in_oval_phase()
        oval_fire_due = oval_active and (
            self.last_fired_at_ms is None
            or time.time() * 1000.0 - self.last_fired_at_ms > OVAL_FIRE_INTERVAL_MS
        )
        if not (in_window or crossed or oval_fire_due):
            return None
        self.y_open_window += 1
        # Direction from the actual crossing if available, else from history.
        if crossed:
            direction = "up" if py < self.prev_py else "down"
        else:
            direction = _direction(self.platform_history)
        # When clamped, the platform only crosses the target at a bob extreme,
        # where direction is whatever-it-just-was → never matches. Bypass.
        # In the oval the y-direction gate is meaningless (2-D motion), so
        # bypass it too — the collect-fire must not be blocked by it.
        if not (clamped or oval_active or target.required_dir in ("any", direction)):
            return None
        tag = " [crossed]" if crossed and not in_window else ""
        if clamped:
            tag += " [clamped]"
        if oval_active:
            tag += " [oval-collect]"
        print(f"Platform at ({px},{py}) (target_y={target.target_y}, dir={direction}) — shooting{tag}")
        return _Fire(px, py, effective_target_y, clamped, direction)

    def _in_oval_phase(self) -> bool:
        oval_active = _oval_active(self.range_samples)
        if oval_active and not self.oval_announced:
            self.oval_announced = True
            print(f"  [oval] platform x-spread {_platform_x_range(self.range_samples)}px "
                  f"> {OVAL_X_RANGE_PX} — 20-make oval phase detected; firing to "
                  f"collect 2-D state (aim model TODO, #59)")
        return oval_active

    # --- physics aim ------------------------------------------------------

    def aiming_by_physics(self) -> bool:
        return (
            PREDICTOR_KIND == "physics"
            and physics.fits_window(self.window[2], self.window[3])
            and time.time() - self.target_set_at < PHYSICS_PATIENCE_S
        )

    def physics_fire(self) -> _Fire | None:
        """Plan the click, wait for it, and return the shot when it's time."""
        now = time.time()
        plan = self.plan
        if plan is not None and now > plan.click_at + 0.03:
            plan = self.plan = None  # a slow tick ran past it
        sliding = plan is not None and now - self.planned_at > PHYSICS_REPLAN_S and self._hoop_slides()
        if plan is None or (sliding and plan.click_at - now > PHYSICS_LEAD_S + 0.2):
            plan = self.plan = self._plan_click(now) or plan
        if plan is None or plan.click_at - time.time() > PHYSICS_WAIT_CLICK_S:
            return None
        time.sleep(max(0.0, plan.click_at - time.time()))
        py = round(self.bob.at(plan.click_at))
        direction = "down" if self.bob.at(plan.click_at + 0.05) > self.bob.at(plan.click_at) else "up"
        # The hoop is where the ball will meet it: that is what this shot was
        # aimed at, and what the outcome checks compare the ball with.
        self.hoop = self.hoop._replace(x=round(plan.arrival_x))
        self.target = _Target(
            target_y=py, offset=py - self.hoop.y, perturbation=0, predicted_offset=py - self.hoop.y,
            target_source="physics", required_dir=direction, predictor_fit=True,
        )
        return _Fire(self.range_samples[-1][1], py, py, False, direction)

    def _hoop_slides(self) -> bool:
        xs = [s[1] for s in self.hoop_samples]
        return self.stats["session_score"] >= DRIFT_SCORE_MIN or (bool(xs) and max(xs) - min(xs) > 4)

    def _platform_circles(self) -> bool:
        """Whether the platform moves sideways too (score 20+). _oval_active
        answers the same from the whole buffer, seconds later."""
        end = self.range_samples[-1][0]
        xs = [x for t, x, _y in self.range_samples if end - t <= 2.0]
        return max(xs) - min(xs) > 6

    def _plan_click(self, now: float) -> physics.Plan | None:
        """Fit the motion seen so far and plan a click; None = keep watching."""
        recent = [(t, y) for t, _x, y in self.range_samples if now - t <= 15.0]
        if not recent or recent[-1][0] - recent[0][0] < PHYSICS_BOB_SPAN_S or len(recent) < 12:
            return None
        # A pause for the last flight may sit inside the buffer; the bob runs
        # on through it, so the old samples still count.
        self.bob = physics.fit_sine(recent, physics.BOB_W, physics.BOB_AMP)
        sliding = self._hoop_slides()
        hoops = list(self.hoop_samples)
        need = PHYSICS_HOOP_SLIDE_SPAN_S if sliding else PHYSICS_HOOP_STILL_SPAN_S
        if len(hoops) < 4 or hoops[-1][0] - hoops[0][0] < need:
            return None
        hoop_x = physics.still(statistics.median(s[1] for s in hoops))
        hoop_y = physics.still(statistics.median(s[2] for s in hoops))
        score = max(self.stats["session_score"], DRIFT_SCORE_MIN)
        if sliding:
            hoop_x = physics.fit_sine([(t, x) for t, x, _y in hoops], *physics.hoop_x_motion(score))
            ys = [s[2] for s in hoops]
            if max(ys) - min(ys) > 4:
                hoop_y = physics.fit_sine([(t, y) for t, _x, y in hoops], *physics.hoop_y_motion(score))
        if max(self.bob.rms, hoop_x.rms, hoop_y.rms) > PHYSICS_MAX_RMS_PX:
            return None
        delay = statistics.median(self.release_delays) if self.release_delays else physics.DEFAULT_DELAY_S
        plan = physics.plan_shot(
            self.bob, hoop_x, hoop_y, time.time() + PHYSICS_LEAD_S, PHYSICS_HORIZON_S, delay,
            moving_x=self._platform_circles(),
        )
        self.planned_at = time.time()
        if plan is not None:
            print(f"  [physics] click in {plan.click_at - time.time():.1f}s for {plan.points} pt, "
                  f"margin {plan.margin_s * 1000:.0f}ms, hoop x {hoop_x.at(now):.0f} -> {plan.arrival_x:.0f}, "
                  f"fit bob {self.bob.rms:.1f}px hoop {hoop_x.rms:.1f}px, delay {delay * 1000:.0f}ms")
        return plan

    def _measure_release_delay(self, shot: _FiredShot) -> int | None:
        """Learn the click->release delay from this flight, in ms."""
        if self.target.target_source != "physics" or shot.shot_dir is None:
            return None
        balls = track_ball_to_hoop(shot.shot_dir, self.hoop.x)
        delay = physics.measure_delay(balls, self.bob, shot.clicked_at, self._platform_circles())
        if delay is None:
            print(f"  [physics] release delay not measured ({len(balls)} ball positions)")
            return None
        self.release_delays.append(delay)
        print(f"  [physics] release {delay * 1000:.0f}ms after the click")
        return round(delay * 1000)

    # --- shooting ---------------------------------------------------------

    def shoot(self, frame, fire: _Fire) -> None:
        # Fire immediately. Bookkeeping (disk writes, extra grabs,
        # randomized delay) happens after the click — anything done
        # before it shifts platform_y away from what the cross-detector
        # just sampled, biasing every shot by tens of pixels.
        left, top, width, height = self.window
        shot_idx = self.stats["attempts"] + 1
        self.tracking.shots += 1
        fired_at = datetime.now().isoformat(timespec="seconds")
        fired_at_ms = time.time() * 1000.0
        time_since_last_shot_ms = (
            int(fired_at_ms - self.last_fired_at_ms)
            if self.last_fired_at_ms is not None else None
        )
        self.last_fired_at_ms = fired_at_ms
        # Click at the center of the game window. Click coordinates
        # have no measurable effect on aim (verified 2026-05-03 via
        # CLICK_STRATEGY experiments — see docs/cleanup_backlog.md
        # "Hoops: click-position machinery"); the only thing that
        # determines launch trajectory is platform_y at click time.
        # Using a fixed center-of-window target instead of the
        # per-shot (hoop_x, hoop_y) means click position is constant
        # across shots — easier to reason about, removes the
        # implicit dependency on the rim detector for the click
        # target, and eliminates corner-case "click at extreme
        # screen position" risks.
        clicked_at = time.time()
        click(left + width // 2, top + height // 2)
        # "Make a shot to start the game!" prompt state at fire
        # time — the in-game signal that this is the first shot of
        # a fresh game (prompt up before + gone after = make,
        # regardless of OCR or trajectory checks). Computed AFTER
        # the click, from the frame already in memory: the match
        # result is identical (the frame predates the click either
        # way), but running it pre-click sat ~100ms of full-frame
        # template matching between the fire decision and the
        # click, scattering launch y by platform_vy * latency —
        # the exact bias the click-timing rule exists to prevent.
        # It crept in 2026-05-09 (cc42529), five days after the
        # original latency fix, and shipped with every shot since.
        prompt_visible_before = find_game_prompt(frame)[0]
        # Per-shot monitor folder: we'll save pre/post-shot screenshots
        # plus all flight frames captured during the cooldown.
        shot_dir = make_shot_dir(MONITOR_DIR, shot_idx, prefix="shot") if MONITOR_MODE else None
        if shot_dir is not None:
            save_frame(shot_dir / "pre_shot.png", frame)
        # The score "before" is captured post-click: the in-game
        # score only updates after the ball lands (~2.9s later), so
        # the region still shows the pre-shot value.
        # Score region is loaded fresh from regions.json each shot (using current
        # window dims) so it survives the user resizing the game window between runs.
        # Pick via hoops-pick-score-region (writes regions.json directly).
        score_before = capture_region_gray(_HERE, "score", *self.window)
        random_delay(10, 40)
        self._record_shot_outcome(_FiredShot(
            idx=shot_idx,
            fired_at=fired_at,
            time_since_last_shot_ms=time_since_last_shot_ms,
            prompt_visible_before=prompt_visible_before,
            score_before=score_before,
            lives_before=count_lives(frame),
            shot_dir=shot_dir,
            fire=fire,
            clicked_at=clicked_at,
        ))
        self.platform_history.clear()
        # Clear the hoop buffer too: the hoop teleports to a new x on
        # a make, so carrying samples across shots would mix two hoops
        # and inflate hoop_xmin/xmax. Each shot's window observes only
        # the current hoop's oscillation (#76).
        self.hoop_samples.clear()
        self.last_hoop_sample = 0.0
        self.prev_py = None
        self.target = None  # re-detect hoop after it repositions
        self.plan = None
        # Force the game-over check on the very next iteration:
        # a life-losing shot is the only thing that triggers the
        # ~3-4s game-over banner, and _record_shot_outcome just
        # consumed most of that window. Without this, detection
        # is a 1-in-5 tick lottery on the banner's last second
        # (lost in the 2026-06-11 00:40 session — ran dead until
        # manually killed).
        self.tick = 0

    def _record_shot_outcome(self, shot: _FiredShot) -> None:
        """Post-click bookkeeping: capture the flight, wait out the cooldown,
        read the score, classify the outcome, persist the row, and update the
        per-hoop sweep state. The click has already happened — nothing here is
        latency-sensitive."""
        hoop, target, fire, stats = self.hoop, self.target, shot.fire, self.stats
        self._capture_flight(shot.shot_dir)
        score_after = capture_region_gray(_HERE, "score", *self.window)
        # Re-check the prompt only if it was up before the shot — cheap to
        # skip the post grab + template match entirely when there's no
        # signal to derive.
        prompt_disappeared = (
            shot.prompt_visible_before and not find_game_prompt(grab_region(*self.window))[0]
        )
        # OCR the actual score numbers — used as the primary make signal
        # (the diff-based heuristic was noisy on the wider score region).
        # None if tesseract binary isn't installed. `score_increment` here is
        # just the per-shot pre→post diff for diagnostic logging; the actual
        # make-detection logic in _log_shot_result uses the running
        # session_score anchor, which is much more robust to pre-shot OCR
        # failures.
        score_before_int = read_score(shot.score_before) if shot.score_before is not None else None
        self._retro_make_from_score(score_before_int, shot.prompt_visible_before)
        score_after_int = read_score(score_after) if score_after is not None else None
        # Ball trajectory metrics from the captured flight frames — done
        # BEFORE _log_shot_result so we can cross-check OCR against physics:
        # a "make" with the ball flying 100+ px past the hoop is almost
        # certainly a tesseract misread.
        trajectory = _flight_trajectory(shot.shot_dir, hoop.x, hoop.y)
        # Hearts are counted this late on purpose: right after the flight a
        # slow miss may not have cost its life yet.
        life_lost = None
        if shot.lives_before and physics.fits_window(self.window[2], self.window[3]):
            life_lost = count_lives(grab_region(*self.window)) < shot.lives_before
        anchor_before = stats["session_score"]
        # Oval phase (#59): in the 20-make oval the ball launches from a shifted
        # x, so the fixed-x trajectory check would veto real makes — let
        # _log_shot_result trust the score increment there. Computed once and
        # reused for the logged oval_active column below.
        oval_active = _oval_active(self.range_samples)
        made, score_diff, score_increment = _log_shot_result(
            stats, shot.score_before, score_after,
            score_before_int=score_before_int,
            score_after_int=score_after_int,
            ball_x_at_rim=trajectory["ball_x_at_rim_height"],
            hoop_x=hoop.x,
            prompt_disappeared=prompt_disappeared,
            prompt_visible_before=shot.prompt_visible_before,
            oval_active=oval_active,
            life_lost=life_lost,
        )
        # Clean-make filter for predictor training — see _classify_clean_make.
        # The prompt-disappeared signal deliberately plays no role here: it
        # confirms the MAKE (handled in _log_shot_result), not the aim.
        clean_make, clean_reject_reason = _classify_clean_make(
            made, trajectory["ball_landing_x"], trajectory["ball_peak_x"], hoop.x,
        )
        if clean_reject_reason:
            print(f"  [clean] make rejected for predictor: {clean_reject_reason}")
        shot_row_id = log_shot(
            self.shot_db,
            session_started=self.session_started,
            shot_idx=shot.idx,
            fired_at=shot.fired_at,
            hoop_x=hoop.x,
            hoop_y=hoop.y,
            hoop_conf=float(hoop.conf),
            platform_x=int(fire.px),
            platform_y=int(fire.py),
            offset=int(target.offset),
            target_y=int(target.target_y),
            eff_target_y=int(fire.eff_target_y),
            clamped=int(fire.clamped),
            direction=fire.direction,
            required_direction=target.required_dir,
            score_diff=float(score_diff) if score_diff is not None else None,
            made=int(bool(made)) if made is not None else None,
            shot_dir=str(shot.shot_dir) if shot.shot_dir is not None else None,
            perturbation=int(target.perturbation),
            made_source="lives" if life_lost is not None else None,
            window_w=int(self.window[2]),
            window_h=int(self.window[3]),
            score_before_int=score_before_int,
            score_after_int=score_after_int,
            score_increment=score_increment,
            clean_make=clean_make,
            predicted_offset=int(target.predicted_offset),
            code_commit=self.code_commit,
            predictor_kind=PREDICTOR_KIND if target.predictor_fit else None,
            rim_match_scale=float(hoop.scale) if hoop.scale else None,
            time_since_last_shot_ms=shot.time_since_last_shot_ms,
            oval_active=int(oval_active),
            prompt_up=int(bool(shot.prompt_visible_before)),
            target_source=target.target_source,
            back_rim_recovery=target.back_rim_recovery,
            release_delay_ms=self._measure_release_delay(shot),
            **trajectory,
            **_motion_columns(self.range_samples, self.hoop_samples),
        )
        self.tracking.after_shot(made, shot.idx, hoop.x, trajectory)
        if shot.shot_dir is not None:
            self._save_post_shot(shot.shot_dir, fire)
        # Remember the row so a hoop respawn before the next shot can
        # retroactively correct an OCR-missed make.
        self.last_shot = {
            "id": shot_row_id,
            "made": made,
            "settled": life_lost is not None,
            "landing": trajectory["ball_landing_x"],
            "peak": trajectory["ball_peak_x"],
            "hoop_x": hoop.x,
            "hoop_key": (hoop.x, hoop.y),
            "anchor_advanced": stats["session_score"] > anchor_before,
        }

    def _capture_flight(self, shot_dir: Path | None) -> None:
        """Wait out the post-shot cooldown, saving flight frames meanwhile."""
        if not MONITOR_FLIGHT or shot_dir is None:
            time.sleep(POST_SHOT_COOLDOWN)
            return
        flight_deadline = time.time() + POST_SHOT_COOLDOWN
        flight_idx = 0
        while time.time() < flight_deadline:
            check_failsafe()
            flight_idx += 1
            save_frame(shot_dir / f"flight_{flight_idx:03d}.png", grab_region(*self.window))
            time.sleep(FLIGHT_POLL)

    def _save_post_shot(self, shot_dir: Path, fire: _Fire) -> None:
        save_frame(shot_dir / "post_shot.png", grab_region(*self.window))
        save_meta(
            shot_dir / "meta.txt",
            hoop=f"({self.hoop.x},{self.hoop.y})",
            platform=f"({fire.px},{fire.py})",
            offset=self.target.offset,
            target_y=self.target.target_y,
            eff_target_y=fire.eff_target_y,
            clamped=fire.clamped,
            direction=fire.direction,
        )

    # --- makes the score reading missed -----------------------------------

    def _retro_make_from_respawn(self, new_key: tuple[int, int]) -> None:
        """Hoop moved: if the respawn proves the last logged shot actually
        made (see _respawn_implies_make), retro-correct its row and the
        session stats."""
        last = self.last_shot
        if last is None or last["settled"] or not _respawn_implies_make(
            self.tracking.key, new_key, last["made"],
            self.stats["session_score"], self.hoop.conf,
        ):
            return
        clean_value = self._mark_last_shot_made("respawn")
        # Keep the anchor in step with the real score so the NEXT make's
        # increment doesn't get double-attributed — unless post-shot OCR
        # already advanced it (make was rejected on other grounds but the
        # score was seen).
        if not last["anchor_advanced"]:
            self.stats["session_score"] += 1
            self.stats["unread_points"] = 1  # it may have been a 2-pointer
        print(
            f"  [respawn] hoop {last['hoop_key']} -> {new_key} after an unconfirmed shot — "
            f"retro-marking shot id={last['id']} as MAKE (clean={clean_value}) | "
            f"confident makes {self.stats['makes']}/{self.stats['attempts']}"
        )
        self.last_shot = None

    def _retro_make_from_score(self, score_before_int: int | None, prompt_visible_before: bool) -> None:
        """Score-anchored retro-make: this shot's pre-read proves the PREVIOUS
        shot scored when the anchor advanced by a make's worth — the 10+
        counterpart of the respawn signal (which is disabled there, since
        drift makes every detection look like a respawn)."""
        last = self.last_shot
        if last is None or last["settled"] or not _score_implies_prev_make(
            last["made"], prompt_visible_before, score_before_int, self.stats["session_score"],
        ):
            return
        clean_value = self._mark_last_shot_made("score")
        print(
            f"  [score-retro] pre-read {score_before_int} proves the previous shot made — "
            f"retro-marking shot id={last['id']} (clean={clean_value}) | "
            f"confident makes {self.stats['makes']}/{self.stats['attempts']}"
        )

    def _mark_last_shot_made(self, source: str) -> int | None:
        """Turn the last logged shot into a make; returns its clean_make."""
        last = self.last_shot
        clean_value, _ = _classify_clean_make(True, last["landing"], last["peak"], last["hoop_x"])
        set_make(self.shot_db, last["id"], 1, clean_value, source)
        self.stats["makes"] += 1
        return clean_value


def _run_inner(session_started: str, shot_db, predictors: dict, code_commit: str | None):
    print(f"Hoops bot starting — tracking window {WINDOW_TITLE!r}. Move mouse to a corner to abort.")
    time.sleep(2)
    session = _Session(session_started, shot_db, predictors, code_commit)
    session.release_delays.extend(ms / 1000 for ms in fetch_release_delays(shot_db))

    while True:
        check_failsafe()
        try:
            session.window = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(1)
            continue

        session.frame_at = time.time()
        frame = grab_region(*session.window)
        if session.game_is_over(frame) or session.stuck_without_shots(frame):
            return

        session.drop_stale_target()
        if session.target is None:
            hoop_pos, hoop_conf, hoop_scale = find_rim(frame)
            if hoop_pos is None:
                if session.rim_gone_too_long(frame, hoop_conf):
                    return
                time.sleep(0.2)
                continue
            session.aim_at(_Hoop(*hoop_pos, hoop_conf, hoop_scale), frame)

        platform = session.locate_platform(frame)
        if platform is None:
            time.sleep(POLL_INTERVAL)
            continue
        px, py = platform

        session.sample_hoop_motion(frame)
        if session.aiming_by_physics():
            fire = session.physics_fire()
            if fire is not None:
                session.shoot(frame, fire)
            continue
        session.log_platform_range()
        session.follow_drifting_hoop(frame, py)
        session.pull_target_off_bob_extreme()

        fire = session.fire_decision(px, py)
        if fire is not None:
            session.shoot(frame, fire)
            continue
        session.prev_py = py
        time.sleep(POLL_INTERVAL)


REPO_ROOT = _HERE.parent.parent
SNAPSHOT_REL = "minigames/hoops/assets/shots_snapshot.json"
SHOT_DB_REL = "minigames/hoops/assets/shots.db"


def run():
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        session_started = datetime.now().isoformat(timespec="seconds")
        code_commit = current_code_commit(REPO_ROOT)
        if code_commit:
            print(f"Code commit: {code_commit}")
        shot_db = open_db(SHOT_DB_PATH)
        try:
            # One predictor per firing direction: training rows are
            # direction-filtered (launch physics differ between up- and
            # down-crossing fires), and the direction policy is per-hoop
            # (see _required_direction_for). The "down" fit usually
            # cold-starts until low-hoop sessions accumulate dir=down rows.
            predictors = {
                d: _fit_predictor(shot_db, d) for d in ("up", "down")
            }
            if PREDICTOR_KIND in ("make_prob", "physics"):
                # The classifier ranks live (platform_y, vy, dir)
                # candidates; the per-direction predictors above stay as
                # the cold-start / thin-buffer fallback.
                vy_rows = fetch_vy_labeled(shot_db)
                model = fit_make_prob(vy_rows)
                if model is None:
                    print(f"make_prob: data floor not met ({len(vy_rows)} labeled vy rows) — running on the per-direction fallback")
                else:
                    print(f"MAKE_PROB classifier fitted (n={model.n}, makes={sum(r[4] for r in vy_rows)}) — ranking live candidates")
                    predictors["make_prob"] = model
            _run_inner(session_started, shot_db, predictors, code_commit)
        finally:
            shot_db.close()
            _refresh_and_commit_snapshot()


def _fit_predictor(shot_db, direction: str):
    """Fit the PREDICTOR_KIND model on rows for one firing direction.
    Returns None (cold start) when too few samples exist. make_prob's
    per-direction fallback uses gp, and so does physics."""
    kind = "gp" if PREDICTOR_KIND in ("make_prob", "physics") else PREDICTOR_KIND
    if kind in ("trajectory_knn", "trajectory_gp", "trajectory_rf"):
        # All trajectory predictors learn from every shot (make or miss)
        # and use the same input schema (4-tuple with arrival_x) and
        # envelope clamp from nearby makes.
        rows = fetch_clean_trajectories(shot_db, direction)
        makes = fetch_makes(shot_db, direction)
        if kind == "trajectory_knn":
            predictor = fit_trajectory_knn(rows, makes=makes, k=5)
        elif kind == "trajectory_gp":
            predictor = fit_trajectory_gp(rows, makes=makes)
        else:
            predictor = fit_trajectory_rf(rows, makes=makes)
    else:
        rows = fetch_makes(shot_db, direction)
        if kind == "knn":
            # k=3 (was 5): smaller K is more local. With k=5 the
            # predictor over-smoothed in regions with sparse training
            # data — a single nearby make at hoop=(593,390) with
            # offset=78 got diluted to offset=23 by 4 distant
            # neighbours. k=3 lets the local data dominate more.
            predictor = fit_knn(rows, k=3)
        elif kind == "bivariate":
            predictor = fit_bivariate(rows)
        elif kind == "gp":
            predictor = fit_gp(rows)
        else:
            raise ValueError(f"Unknown PREDICTOR_KIND {PREDICTOR_KIND!r}")
    if predictor is None:
        print(f"No predictor fit ({kind!r}, too few samples in dir={direction!r}); using cold-start offset={COLD_START_OFFSET}")
    else:
        sample_kind = "shots" if kind in ("trajectory_knn", "trajectory_gp", "trajectory_rf") else "makes"
        print(f"{kind.upper()} target predictor (dir={direction!r}, n={predictor.n} {sample_kind})")
    return predictor


def _refresh_and_commit_snapshot() -> None:
    """Regenerate shots_snapshot.json from the DB, then commit the DB +
    snapshot together and push (if in window). The DB is tracked so other
    machines get session data via `git pull`. Best-effort — failures are
    reported but don't propagate."""
    try:
        from scripts import dump_shots
        dump_shots.main()
    except Exception as e:
        print(f"  [snapshot] dump failed (non-fatal): {e}")
        return
    commit_file_if_changed(
        REPO_ROOT,
        [SHOT_DB_REL, SNAPSHOT_REL],
        "chore(hoops): refresh shots.db + snapshot (auto)",
    )
    # Surface a nudge if many sessions have been played since the last
    # code-level review — keeps human-in-the-loop without external comms.
    maybe_print_nag(REPO_ROOT, SHOT_DB_PATH, SNAPSHOT_REL)


if __name__ == "__main__":
    run()
