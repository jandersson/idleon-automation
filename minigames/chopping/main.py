import argparse
import os
import time
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.input import click, random_delay, check_failsafe
from common.monitor import save_frame
from common.options import env_flag
from common.regions import get_region
from common.score_template_ocr import make_score_reader
from common.session_log import session_log
from common.git_info import current_code_commit
from common.auto_commit import commit_file_if_changed
from common.window import get_bounds, WindowNotFoundError
from minigames.chopping.chop_log import open_db, log_chop, log_poll, set_outcome, set_registered, set_pts
from minigames.chopping.gold_wait import update_gold_chase
from minigames.chopping.planner import parse_layout, plan_shot
from minigames.chopping.detector import (
    analyze_bar,
    bar_pixel_count,
    derive_overlay_regions,
    eased_time_to_red_ms,
    find_bar_rect,
    find_play_button,
    gold_distance_ahead,
    gold_window_ms,
    infer_vmax,
    leaf_vx_px_s,
    nearest_red_distance,
    red_distance_ahead,
    zone_layout,
)

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
CHOPPING_DB = _HERE / "assets" / "chopping.db"

WINDOW_TITLE = "Legends Of Idleon"

# Regions are loaded from assets/regions.json each iteration so they survive
# window resizes. Pick via chopping-pick-bar-region / chopping-pick-button-region.

POLL_INTERVAL = 0.01

# ---- Aiming mode (2026-07-06 refactor) ----------------------------------
# "plan"  — planned shots (minigames/chopping/planner.py): pick the
#           time-domain center of an upcoming zone crossing, schedule
#           the click for impact minus CLICK_LATENCY_S, re-plan every
#           poll, spin-wait to the exact moment, then fire. Fires from
#           ANY leaf position and works deep into the ~600-650 px/s
#           saturation where the reactive gate starves (a 74px green
#           crosses in ~116ms there — no moment ever has 120ms of
#           runway left). Center impacts also absorb the #110
#           hit-point offset and the ±3px click jitter.
# "gate"  — the legacy reactive time-to-red gate (fire only when the
#           leaf is already in-zone with MIN_TIME_TO_RED_MS of runway).
#           Kept as the validated fallback; the launcher's Aim toggle
#           sets CHOPPING_AIM.
AIM_MODE = os.environ.get("CHOPPING_AIM", "plan").strip().lower() or "plan"

# Decision->impact click latency the scheduler compensates for.
# pyautogui click (move+down+up) measured at 20-60ms on darts; the
# fishing hold-release chain implied ~76ms. Seeded at 40ms; raised to
# 55ms after the first planner run (23:44, 2026-07-06): 17/17 impacts
# landed in-zone (every gold paid +2 per the pts trail) but the one
# death, chop 18, had the session's thinnest margin (51ms) into a
# turnaround red sliver — consistent with true latency ~70-90ms
# eating a 51ms margin while 55-163ms margins absorbed it.
CLICK_LATENCY_S = 0.055

# Base timing-error budget for planned impacts, MID-BAR at short
# horizons. Run 6's fire-time residuals: mid-bar stdev ~11-12ms; the
# two big misses (+38/+41ms) were both edge targets, now priced by the
# planner's 1/sin(theta) position scale, and horizon growth is priced
# by HORIZON_ERR_FRAC — so the base must NOT double-count either
# (16 here with scale+horizon on top rejected mid-run golds that
# empirically hit 17/17).
PLAN_SIGMA_MS = 12.0
# Impacts must be this many sigmas from every red boundary — a LADDER
# keyed on drought time, because the cost of a death changes. EV: a
# 3-sigma one-sided miss is ~0.1%; even valuing a fresh death at the
# whole round's remaining ~25 points that's ~0.03 points of risk,
# versus 1-2 points for skipping a plannable gold — so even the fresh
# rung stays near 3. Deep in a drought a death and the coming starve
# exit both just end the round (deaths bank), so the rung drops.
# The chop-18 death prices at 2.2 sigma under the recalibrated model
# (scale 1.64 at sin 0.61) — rejected at every rung.
PLAN_RED_SIGMAS_FRESH = 3.0      # drought < 15s
PLAN_RED_SIGMAS_DROUGHT = 2.5    # 15-30s without a fire
PLAN_RED_SIGMAS_STARVING = 2.25  # 30s+ (starve exit at 60s anyway)

# Death cost for the planner's EV ranking (planner.death_risk): the
# remaining round's expected points, decaying with round age (the time
# ramp shortens what's left) and with drought (a starving round is
# nearly over regardless — deaths bank, so risk gets cheap). Runs
# 12-13 both died taking a floor-margin gold (+1 over a green) while
# ~10+ points of round remained — this prices that trade instead of
# letting value-first ranking take it blindly. Floor of 3: a death is
# never entirely free (it forfeits the drought's tail chance).
DEATH_COST_BASE = 28.0
DEATH_COST_PER_AGE_S = 0.3
DEATH_COST_PER_DROUGHT_S = 0.4
DEATH_COST_MIN = 3.0
# Commit to a shot (stop re-planning, spin-wait, fire) when the
# scheduled click is at most this far away. One loop iteration is
# ~15-25ms, so the final plan uses a sample at most ~one frame old.
PLAN_COMMIT_S = 0.08

# Overlay auto-location (2026-07-11): the minigame overlay anchors
# above the PLAYER, so its position changes per environment — a new-map
# run pointed the picked regions.json rectangles at scenery and the bot
# exited on 'bar dead' in 4 seconds. By default the bot now finds the
# bar visually at startup (detector.find_bar_rect — a wide thin band
# where zone green and red coexist) and derives the leaf/button/score
# regions from it (detector.derive_overlay_regions, offsets calibrated
# from the original hand-picked regions and verified on a second
# environment). Until the bar appears the bot WAITS (retrying ~1/s)
# instead of exiting — so it can be started before the round is opened.
# Set CHOPPING_AUTOREGIONS=off to use regions.json as before.
AUTO_REGIONS = env_flag("CHOPPING_AUTOREGIONS", default=True)
AUTO_LOCATE_EVERY_S = 1.0

# Auto-start (2026-07-11, maintainer request): while waiting for the
# bar, also template-match the 'Play Game' start prompt
# (detector.find_play_button) and click it — so `bot first, then just
# walk to the tree` starts the round with zero idle time (idle rounds
# accumulate the time ramp, see docs). Clicking Play consumes one of
# the SHARED daily attempts, so the clicks are capped per session and
# the launcher exposes a toggle (CHOPPING_AUTO_PLAY). A second click
# is allowed only after PLAY_RETRY_S without the bar appearing (a
# missed click); the round ending returns to the prompt only after
# the bot has exited, so a session can never chain rounds.
AUTO_PLAY = env_flag("CHOPPING_AUTO_PLAY", default=True)
PLAY_MAX_CLICKS = 2
PLAY_RETRY_S = 8.0

# Post-chop fire hold. A successful chop re-rolls the zone layout
# within 86-201ms (observed, 00:46 session) — that re-roll is the
# in-game ack the chop registered. But the re-roll is NOT the end of
# the game's own chop cooldown: clicks fired 198/201/225ms after a
# registered chop were silently IGNORED (no re-roll, no point), while
# 655/720/812ms gaps all registered. The hold releases only when BOTH
# the layout has re-rolled AND MIN_INTERCHOP_S has passed.
#
# Maintainer ground truth (2026-07-06, after runs 3-5): every click
# in those runs SCORED — the observed gaps down to 588ms all paid, so
# the registration boundary is below 588ms and the briefly-raised
# 0.66 floor (which blamed 609-631ms gaps for the missing points) was
# reverted the same evening. The score gaps are gold fires paying +1
# instead of +2 (see the gold-entry hitbox question, issue #110), not
# swallowed clicks. (225, 588)ms remains unbisected; the fire cadence
# is crossing-limited at ~600ms+ anyway, so 0.45 rarely binds.
# COOLDOWN_AFTER_CLICK is the fallback when no re-roll is ever seen
# (a 0px re-roll is possible — shifts run 1-3px).
MIN_INTERCHOP_S = 0.45
COOLDOWN_AFTER_CLICK = 0.70

# A registered chop's layout re-roll arrives within 86-201ms; a re-roll
# "seen" later than this isn't credited to the chop (it could be the
# round-end dissolve or an unrelated change). Only bounds the
# registered-flag bookkeeping, not the fire hold's release.
REROLL_ACK_MAX_S = 0.40

# Read the on-screen "N PTS" counter this long after each chop's click
# — inside the fire hold (which lasts >= MIN_INTERCHOP_S), so the read
# costs no throughput, and late enough for the counter's increment
# animation to settle.
PTS_READ_AFTER_S = 0.35

# PTS counter OCR is template-based (common.score_template_ocr), NOT
# tesseract — the pixel font reads digits as letters ('13 PTS' came
# back 'NS PTE'; 2026-07-06 21:30 run). Templates live in
# assets/digit_templates/<digit>.png, bootstrapped from --save-frames
# score crops with model-known values; missing digits read None until
# captured (the suffix-count rule makes that safe — see
# make_score_reader). The counter is white-fill glyphs on the sky
# background, hence the high binarize threshold.
SCORE_TEMPLATES_DIR = _HERE / "assets" / "digit_templates"
SCORE_BINARIZE_THRESHOLD = 200
_score_reader = make_score_reader(
    SCORE_TEMPLATES_DIR, suffix_components=(2, 3),
    threshold=SCORE_BINARIZE_THRESHOLD,
)

# Continuous PTS sampling cadence (2026-07-06, run 5). The counter
# updates INSTANTLY on a scoring chop (maintainer ground truth), so
# each read is the true score at read time — the step function of
# these samples over t_ms attributes every point to its click within
# one sample period, which is what settles the registration-boundary
# and latency-crossing questions per chop (single per-chop reads only
# give the value 0.35s post-click; steps give exact timing). Sampled
# on polls that CANNOT fire this iteration (hold active, leaf absent,
# or leaf over none/red), so the ~10ms grab+match never adds fire
# latency; logged raw to polls.pts_read.
PTS_POLL_EVERY_S = 0.25


def _read_pts(
    win_left: int, win_top: int, region: dict | None,
) -> tuple[int | None, np.ndarray | None]:
    """Read the live PTS counter via digit-template matching. `region`
    is window-relative (auto-derived from the bar, or regions.json when
    CHOPPING_AUTOREGIONS=off).

    Returns (pts, crop): pts is None when the region is unavailable or
    any digit lacks a template yet (see SCORE_TEMPLATES_DIR); crop is
    the raw BGRA frame so callers can persist it — the bootstrap source
    for missing digits (mining's digit_capture pattern).
    """
    if region is None:
        return None, None
    frame = grab_region(
        win_left + region["left"], win_top + region["top"],
        region["width"], region["height"],
    )
    return _score_reader(cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)), frame


# Exit-on-starve (2026-06-11): points bank as in-game tokens on a
# voluntary exit and each game starts fresh (maintainer ground truth),
# so once the speed ramp makes safe fire windows this rare the round
# has hit its natural ceiling — end the session and bank rather than
# wait out a marginal window.
# 60 -> 40 (2026-07-11): across the whole planner era the longest
# drought that ever produced another fire is 31.2s (run 13's tail
# chops came at 31s and 18s — those revivals are worth waiting for);
# nothing in (32, 60)s ever revived, and the user manually killed two
# rounds inside exactly that dead-air window (7s and ~15s before the
# auto-bank). 40s keeps every observed revival plus margin.
STARVE_EXIT_S = 40.0

# Cap on the same-sweep gold upgrade: defer a safe green fire only when
# the gold ahead is reachable within this long. Keeps a crawling leaf
# from stalling the chop rate; in practice a full bar sweep at the
# slowest observed speed (~257 px/s over 222px) is ~860ms, so this
# rarely binds mid-round.
GOLD_RIDE_MAX_MS = 1000

# Cross-pass gold wait (issue #46 thread 3, 2026-07-06): when a safe
# GREEN fire comes up but gold sits elsewhere on the bar (behind the
# leaf / past a red — the same-sweep ride declined it), hold fire and
# let the leaf come around to the gold on a later pass. Chops ramp the
# speed and waiting is free, so a round's score is bounded by chops,
# not time — upgrading a +1 green chop to a +2 gold chop is a pure +1
# point for a few seconds of wall clock. In the 2026-06-11 data 20 of
# 48 registered green chops fired with gold on the bar (~9 points left
# on the table in the best session alone). Decision logic + the
# starve-exit guard-rail reasoning live in gold_wait.py; set False to
# disable the experiment (the same-sweep ride keeps its chase deadline
# either way — see below).
GOLD_WAIT_ENABLED = True

# The ride and the wait share ONE chase clock with a give-up deadline
# (gold_wait.MAX_CHASE_S): the layout only re-rolls on a chop, so a
# gold that never shows a safe window is red-flanked at this speed and
# stays that way — chasing it defers greens forever. That's exactly
# how the first live run stalled (2026-07-06 18:32, chop 9: gold ~29ms
# from red, the deadline-less ride held every safe green for ~20s
# until the failsafe). On give-up the bot takes greens until the next
# re-roll.

# Chase viability (2026-07-06, after the 21:01 run): before chasing at
# all, price the gold with the SAME eased model the fire gate uses —
# detector.gold_window_ms gives the best time-to-red the gate could
# ever be offered entering this layout's gold. If even that can't
# clear the gate (plus margin), the chase is doomed from the start:
# that run spent four 6s deadline waits (~28s) on an 'r11 o33 r19'
# sandwich that priced ~60ms at the session's ~600 px/s. The margin
# covers V_max drift between pricing and arrival.
GOLD_VIABLE_MARGIN_MS = 10


def _gold_chase_viable(bar_frame, v_max: float | None, leaf_vx: float | None) -> bool:
    """Can this layout's gold ever offer the fire gate a safe window at
    the current speed? True when V_max isn't estimable yet — don't
    block a chase on missing data, the chase deadline still bounds it."""
    if v_max is None:
        return True
    if leaf_vx is not None:
        v_max = max(v_max, abs(leaf_vx))
    window = gold_window_ms(bar_frame, v_max)
    if window is None:
        return False  # no gold on the bar at all
    return window >= MIN_TIME_TO_RED_MS + GOLD_VIABLE_MARGIN_MS

# If the same pointer x is reported in the same zone this many clicks in a row,
# assume the minigame is over (a stationary post-game UI element looks like a
# leaf to the detector) and exit cleanly instead of spamming clicks.
STAGNATION_LIMIT = 5

# Round-end detector. While the round runs, the bar has hundreds of colored
# pixels (green + red + occasional gold). When the round ends the bar UI
# disappears entirely and the count collapses toward zero. If we see fewer
# than BAR_DEAD_PIXEL_THRESHOLD colored pixels for BAR_DEAD_GRACE_S
# consecutive seconds, the round is over.
#
# Replaces the previous game_over.png template match (the "JUST IDLE" world-
# map button) which fired inconsistently — caught session 1 but missed
# session 2 on 2026-05-24.
BAR_DEAD_PIXEL_THRESHOLD = 30
BAR_DEAD_GRACE_S = 1.5

# Skip the click if the leaf's left edge is within this many pixels of a red
# column. Click latency (~50ms pre-click delay + OS jitter) lets the leaf drift
# a few px between detection and click — landing in red ends the minigame.
# Kept as a direction-blind floor (covers detection jitter and bounce
# reversals); the load-bearing gate is the time-to-red one below.
RED_SAFETY_MARGIN_PX = 8

# Directional safety gate: skip the click when the nearest red column
# IN THE LEAF'S DIRECTION OF TRAVEL is closer than this many ms at the
# measured leaf speed. Calibrated from the 2026-06-11 00:13 session:
# chop #3 died with red 19px ahead at ~257-386 px/s (~50-75ms), while
# chop #2 survived 8px of red BEHIND a rightward leaf — the pixel
# margin can't represent that asymmetry.
#
# Since 2026-06-11 the time estimate is the position-aware eased model
# (detector.eased_time_to_red_ms with V_max from detector.infer_vmax)
# — the previous flat eff-speed floor (0.75 × recent-max |vx|) starved
# the bot at ~20 points: detection-jitter spikes of 1600-1800 px/s
# poisoned the recent-max for 3s at a time, pricing every window at
# ~190px of needed runway when greens are 70-110px wide. A human
# clicking greens reaches 66 points (maintainer's best), so windows
# clearly exist; the model just has to price them honestly. Budget
# 120ms: the two computable deaths come out at 47ms and 81ms under
# the eased model (validated in scripts/validate_chop_gate.py), while
# green-entry fires price at ~130-180ms — so 120 separates them with
# margin on both sides. The real decision→register latency is the
# ~40-80ms floor.
MIN_TIME_TO_RED_MS = 120

# Direction-unknown fires are banned (2026-06-11, the 00:46 death):
# the leaf read the same x twice 127ms apart (stale/frozen render),
# vx came out exactly 0.0, the old `abs(vx) > 1e-6` guard silently
# disarmed the time-to-red gate, and the click landed while the real
# leaf was doing ~355 px/s with red 31px (~87ms) ahead. Below this
# speed the direction signal is jitter/turnaround/stale — wait ~one
# poll for a clean read instead of firing blind.
MIN_VX_FOR_FIRE = 30.0

# Window of recent (x, |vx|) samples feeding detector.infer_vmax — the
# robust per-sweep peak-speed estimate for the eased time-to-red model.
SPEED_WINDOW_S = 3.0

# Frame persistence (--save-frames / CHOPPING_SAVE_FRAMES): the bot
# grabs the bar + leaf strip every poll for detection but normally
# persists nothing visual — the polls table's zone_layout RLE is a
# lossy stand-in, and the 2026-07-06 chop-9 stall had to be diagnosed
# by inference instead of by looking at the bar. When enabled, the
# (leaf strip + bar) composite the detector saw is written to
# assets/captures/botrun_<stamp>/ (gitignored) at this heartbeat
# cadence, plus one frame per chop (tagged chopNNN). Writes happen at
# the TOP of the FOLLOWING iteration so no imwrite ever sits between a
# sampled frame and its click (fire-first rule). ~2 Hz over a 2-min
# round is ~250 small PNGs — trivial disk.
SNAP_EVERY_S = 0.5

# Per-poll DB write rate cap. 0 = log every loop iteration (~40-80Hz).
# Raised from 10Hz to full rate 2026-06-11: attributing the speed ramp
# (per-chop? per-bounce? eased motion?) needs leaf positions at loop
# resolution — 10Hz aliases sweeps that bounce between samples. A 60s
# round is ~4k rows / ~quarter MB, fine for SQLite; rows are committed
# in batches (per fire + at round end), not per insert.
POLL_LOG_INTERVAL = 0.0


def _write_snap(
    frames_dir: Path,
    bar_frame: np.ndarray,
    leaf_frame: np.ndarray | None,
    tag: str,
) -> None:
    """Persist the (leaf strip + bar) composite the detector saw.

    Called at the TOP of the loop iteration AFTER the frame was used,
    so the imwrite never adds sample→click latency (fire-first rule)."""
    if leaf_frame is not None and leaf_frame.shape[1] == bar_frame.shape[1]:
        frame = np.vstack([leaf_frame, bar_frame])
    else:
        frame = bar_frame
    save_frame(frames_dir / f"{tag}.png", frame)


def run():
    parser = argparse.ArgumentParser(description="Chopping minigame bot")
    parser.add_argument(
        "--save-frames", action="store_true",
        help="Also write the (leaf+bar) composite the detector saw to "
             "assets/captures/botrun_<stamp>/ (gitignored) — ~2 Hz "
             "heartbeat plus one frame per chop, for offline diagnosis. "
             "The launcher's 'Save frames' toggle sets "
             "CHOPPING_SAVE_FRAMES instead.",
    )
    # parse_known_args so an import-and-call under pytest (or the GUI's
    # bare invocation) never trips over foreign argv.
    args, _ = parser.parse_known_args()
    bot = ChoppingBot()
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        try:
            bot.play(save_frames=args.save_frames or env_flag("CHOPPING_SAVE_FRAMES"))
        finally:
            # An abnormal exit (failsafe abort — how the user actually
            # ends most runs) still gets a summary; clean exits print
            # richer ones themselves.
            if bot.chops and not bot.summary_printed:
                pts = bot.last_pts
                print(f"Session result (aborted): {bot.tally()}, last in-game PTS "
                      f"read: {pts if pts is not None else 'unread'}. "
                      f"EXIT the minigame in-game to bank the points.")
            # The DB is tracked so other machines get session data via
            # `git pull`. Rollback-journal mode keeps the on-disk file
            # consistent between transactions, so this is safe even if
            # play() bailed before conn.close().
            commit_file_if_changed(
                _HERE.parent.parent,
                "minigames/chopping/assets/chopping.db",
                "chore(chopping): refresh chopping.db (auto)",
            )


class RoundOver(Exception):
    """The round ended and its summary is printed; leaves the poll loop."""


FIRED = "fired"  # an aim step's verdict when it clicked


@dataclass
class Tick:
    """What one poll saw. The tracking fields are filled in as the poll runs."""
    now: float
    win: tuple[int, int, int, int]
    regions: dict
    bar: np.ndarray
    leaf: np.ndarray | None
    pointer_x: int | None
    zone: str
    bar_px: int
    layout: str
    pts: int | None = None
    red_dist: int | None = None
    leaf_vx: float | None = None
    gold_viable: bool | None = None  # lazy per-poll cache


class ChoppingBot:
    """One session: finds the overlay, plays the round, logs it."""

    def __init__(self) -> None:
        self.conn = None
        self.session_started = ""
        self.start_t = 0.0
        self.code_commit = None
        self.summary_printed = False
        # Overlay auto-location state (see AUTO_REGIONS).
        self.regions: dict | None = None
        self.located_win_size: tuple[int, int] | None = None
        self.last_locate_t = 0.0
        self.locate_waiting_printed = False
        # Auto-start state (see AUTO_PLAY).
        self.play_clicks = 0
        self.last_play_click_t = -PLAY_RETRY_S

        self.chops = 0
        # 1 click = 1 point at human cadence (maintainer ground truth) — so
        # count the clicks the game actually accepted and estimate the score
        # for the session-end report (+1 green, +2 gold).
        self.registered_chops = 0
        self.estimated_points = 0
        # The last logged chop sits with outcome=NULL until the next iteration
        # tells us whether the bot survived (another successful chop) or the
        # round ended (bar disappeared). pending = (row_id, click_time, zone).
        self.pending: tuple[int, float, str] | None = None
        self.last_click: tuple[int, str] | None = None
        self.stagnation_count = 0
        # Did any pre-commit plan since the last fire target the next
        # sweep? Logged per chop as plan_saw_sweep1 (cross-sweep planning
        # re-labels to sweep 0 by commit time, so the committed plan's
        # sweep alone under-reports).
        self.saw_sweep1 = False
        self.last_poll_log = 0.0
        self.last_db_commit = 0.0
        self.bar_dead_since: float | None = None  # wall-clock t when bar first looked dead
        # (wall_time, leaf_x) at full poll rate, for the leaf-velocity
        # estimate feeding the time-to-red gate. Cleared whenever the leaf
        # isn't detected so a respawned leaf can't inherit stale direction.
        self.leaf_track: list[tuple[float, int]] = []
        # (wall_time, leaf_x, |vx|) over the recent window — feeds infer_vmax.
        self.speed_track: list[tuple[float, int, float]] = []
        # Post-chop fire hold: the pre-click layout string + timestamps.
        # Fires resume when the layout has re-rolled AND MIN_INTERCHOP_S
        # has passed (or the COOLDOWN_AFTER_CLICK fallback expires).
        self.hold_layout: str | None = None
        self.last_fire_t = 0.0
        self.hold_rerolled = False  # layout re-roll (the in-game chop ack) seen?
        self.hold_pts_read = False  # PTS OCR done for the current hold?
        self.last_pts: int | None = None  # latest OCR'd on-screen PTS value
        self.chops_since_pts = 0  # fires since the last accepted PTS read
        # Gold chase (gold_wait.py): when the current chase (ride and/or
        # cross-pass wait) began, None = no chase active; gave_up = the
        # chase hit its deadline, stop deferring greens for this layout's
        # gold. Both reset after every click (a chop re-rolls the layout).
        self.gold_since: float | None = None
        self.gold_gave_up = False
        self.riding_gold = False  # print-once flag for the gold-upgrade hold
        self.waiting_gold = False  # print-once flag for the cross-pass wait
        self.gold_unviable_printed = False  # print-once for a red-flanked gold
        self.last_starve_print = 0.0  # drought heartbeat cadence
        # Continuous PTS step-function sampling (see PTS_POLL_EVERY_S).
        self.last_pts_sample_t = 0.0
        self.last_pts_sample_val: int | None = None  # last non-None sample (crop-edge detection)
        self.last_none_crop_t = 0.0  # throttle for unreadable-crop saves
        # Deferred frame save (--save-frames): (bar, leaf, tag) from the
        # PREVIOUS iteration, written at the top of the next one — after
        # the frame's fire decision is long done, so zero sample→click
        # latency. Refs only; holding them is free.
        self.frames_dir: Path | None = None
        self.pending_snap: tuple[np.ndarray, np.ndarray | None, str] | None = None
        self.last_snap_t = 0.0

    def play(self, save_frames: bool = False) -> None:
        print(f"Chopping bot starting — tracking window {WINDOW_TITLE!r}. Move mouse to a corner to abort.")
        if save_frames:
            self.frames_dir = (_HERE / "assets" / "captures"
                               / f"botrun_{datetime.now():%Y%m%d_%H%M%S}")
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving frames to {self.frames_dir} (--save-frames)")
        time.sleep(2)

        self.conn = open_db(CHOPPING_DB)
        self.session_started = datetime.now().isoformat(timespec="seconds")
        self.start_t = time.time()
        self.code_commit = current_code_commit(_HERE.parent.parent)
        print(f"Chopping DB: {CHOPPING_DB} (session={self.session_started})")
        try:
            while True:
                self._poll()
        except RoundOver:
            pass

    def _poll(self) -> None:
        check_failsafe()
        if self.pending_snap is not None:
            _write_snap(self.frames_dir, *self.pending_snap)
            self.pending_snap = None
        try:
            win = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(1)
            return
        regions = self._find_regions(win)
        if regions is None:
            return

        t = self._look(win, regions)
        # Heartbeat frame save (see SNAP_EVERY_S). A fire below re-tags
        # it chopNNN so fired frames are always kept.
        if self.frames_dir is not None and t.now - self.last_snap_t >= SNAP_EVERY_S:
            self._queue_snap(t, t.now, "")
        # Flush pending poll rows every couple of seconds. log_poll
        # doesn't commit per row and chop inserts are the only other
        # commit points — the first live gold-chase stall (2026-07-06)
        # lost its entire 20s diagnostic tail when the failsafe abort
        # rolled back everything since the last chop. This bounds any
        # abnormal-exit loss to ~2s of polls.
        if t.now - self.last_db_commit >= 2.0:
            self.conn.commit()
            self.last_db_commit = t.now

        self._credit_reroll(t)
        self._stop_if_bar_gone(t)
        self._stop_if_starved(t)
        self._read_pts_after_chop(t)
        t.pts = self._sample_pts(t)
        self._print_drought(t)
        self._track_leaf(t)
        self._release_hold(t)

        verdict = None
        if t.pointer_x is not None and self.hold_layout is None:
            if AIM_MODE == "plan":
                verdict = self._aim_plan(t)
            elif AIM_MODE == "gate":
                verdict = self._aim_gate(t)
        if verdict != FIRED and t.now - self.last_poll_log >= POLL_LOG_INTERVAL:
            self._log_poll(t, t.now, hold_reason=verdict)
        time.sleep(POLL_INTERVAL)

    # ---- finding the overlay --------------------------------------------

    def _find_regions(self, win) -> dict | None:
        """The overlay's window-relative regions, or None while there is no
        round to play."""
        left, top, win_w, win_h = win
        if not AUTO_REGIONS:
            regions = {name: get_region(_HERE, name, win_w, win_h)
                       for name in ("bar", "leaf", "button", "score")}
            if regions["bar"] is None or regions["button"] is None:
                print("Missing region(s) in regions.json. Run chopping-pick-bar-region and chopping-pick-button-region first.")
                time.sleep(2)
                return None
            return regions

        if self.regions is not None and self.located_win_size == (win_w, win_h):
            return self.regions
        # Locate the overlay visually (see AUTO_REGIONS). Retry ~1/s
        # until the bar shows up — the round may not be open yet.
        now = time.time()
        if now - self.last_locate_t < AUTO_LOCATE_EVERY_S:
            time.sleep(0.05)
            return None
        self.last_locate_t = now
        full = grab_region(*win)
        rect = find_bar_rect(full)
        if rect is None:
            self.regions = None
            if not self._press_play(full, left, top, now) and not self.locate_waiting_printed:
                self.locate_waiting_printed = True
                print("Waiting for the minigame bar to appear "
                      "(open the round in-game, or stand at the "
                      "tree and the bot clicks Play Game itself)...")
            return None
        self.regions = derive_overlay_regions(rect)
        self.located_win_size = (win_w, win_h)
        self.locate_waiting_printed = False
        print(f"Overlay located: bar at {rect} "
              f"(regions derived; regions.json not used)")
        return self.regions

    def _press_play(self, full, left: int, top: int, now: float) -> bool:
        """Auto-start: click the Play Game prompt if it's on screen (see
        AUTO_PLAY — capped, consumes a try)."""
        if (not AUTO_PLAY or self.play_clicks >= PLAY_MAX_CLICKS
                or now - self.last_play_click_t < PLAY_RETRY_S):
            return False
        btn = find_play_button(full)
        if btn is None:
            return False
        self.play_clicks += 1
        self.last_play_click_t = now
        print(f"Play Game prompt at {btn} — clicking to "
              f"start the round (click {self.play_clicks}/"
              f"{PLAY_MAX_CLICKS}; consumes a try)")
        click(left + btn[0], top + btn[1])
        return True

    # ---- reading the screen ---------------------------------------------

    def _look(self, win, regions: dict) -> Tick:
        left, top = win[:2]
        bar_r, leaf_r = regions["bar"], regions["leaf"]
        bar = grab_region(left + bar_r["left"], top + bar_r["top"],
                          bar_r["width"], bar_r["height"])
        leaf = None
        if leaf_r is not None:
            # Horizontal extent comes from the BAR region, not the
            # leaf's own: analyze_bar maps the leaf's column index
            # straight onto the bar's zone columns, so the two crops
            # MUST share left/width. The hand-picked leaf region sat
            # 2px left of the bar (regions.json fracs 0.078125 vs
            # 0.079167), biasing every zone lookup 2px right of truth
            # — rightward gold rides fired while the game still scored
            # green (21:17 run: 28 expected vs 21 actual PTS, the four
            # rightward "gold" chops account for 4 of the 7 missing).
            # Only top/height are the leaf region's own.
            leaf = grab_region(left + bar_r["left"], top + leaf_r["top"],
                               bar_r["width"], leaf_r["height"])
        pointer_x, zone = analyze_bar(bar, leaf_frame=leaf)
        bar_px = bar_pixel_count(bar)
        layout = zone_layout(bar)  # reused by logs + the fire hold
        return Tick(now=time.time(), win=win, regions=regions, bar=bar, leaf=leaf,
                    pointer_x=pointer_x, zone=zone, bar_px=bar_px, layout=layout)

    def _track_leaf(self, t: Tick) -> None:
        if t.pointer_x is None:
            self.leaf_track.clear()
        else:
            t.red_dist = nearest_red_distance(t.bar, t.pointer_x)
            self.leaf_track.append((t.now, t.pointer_x))
            while self.leaf_track and t.now - self.leaf_track[0][0] > 0.3:
                self.leaf_track.pop(0)
        t.leaf_vx = leaf_vx_px_s(self.leaf_track)
        if t.leaf_vx is not None and t.pointer_x is not None:
            self.speed_track.append((t.now, t.pointer_x, abs(t.leaf_vx)))
        while self.speed_track and t.now - self.speed_track[0][0] > SPEED_WINDOW_S:
            self.speed_track.pop(0)

    def _v_max(self, t: Tick) -> float | None:
        return infer_vmax([(x, v) for _, x, v in self.speed_track], t.bar.shape[1])

    def _read_pts_after_chop(self, t: Tick) -> None:
        """PTS ground truth: one read per fire hold, PTS_READ_AFTER_S
        post-click — late enough for the counter's increment to
        settle, and always still inside the hold (which lasts at
        least MIN_INTERCHOP_S > PTS_READ_AFTER_S), so it can never
        add fire latency. Runs whatever zone the leaf is over: it used to
        sit inside the leaf-over-green/gold branch, which only read when the
        leaf HAPPENED to be over a zone at the right moment — 8 reads
        out of 20 chops in the 21:30 run."""
        if (not self.chops or self.hold_pts_read
                or t.now - self.last_fire_t < PTS_READ_AFTER_S):
            return
        self.hold_pts_read = True
        pts, crop = _read_pts(t.win[0], t.win[1], t.regions["score"])
        self._save_score_crop("score", t, pts, crop)
        # Plausibility gate: within a round the counter never
        # decreases and rises at most +2 per chop. Rejects the
        # glyph-merge failure ('20 PTS' with 0+P merged reads as
        # a bare 2 — observed 21:30 run) that survives the
        # suffix-count rule; the crop file keeps the evidence.
        plausible = pts is not None and (
            self.last_pts is None
            or (pts >= self.last_pts
                and pts - self.last_pts <= 2 * self.chops_since_pts + 2)
        )
        if plausible:
            self.last_pts = pts
            self.chops_since_pts = 0
            if self.pending is not None:
                set_pts(self.conn, self.pending[0], pts)
        elif pts is not None:
            print(f"  [pts] implausible read {pts} "
                  f"(last {self.last_pts}, {self.chops_since_pts} chops since) — ignored")

    def _sample_pts(self, t: Tick) -> int | None:
        """Continuous PTS step function (see PTS_POLL_EVERY_S): sample
        the counter on polls that cannot fire this iteration and log
        the raw value with this poll's row. Crops are saved on value
        changes (the step edges — prime digit-bootstrap material) and
        for unreadable stretches at most every 3s."""
        cannot_fire = (self.hold_layout is not None or t.pointer_x is None
                       or t.zone not in ("green", "gold"))
        if (not self.chops or not cannot_fire
                or t.now - self.last_pts_sample_t < PTS_POLL_EVERY_S):
            return None
        self.last_pts_sample_t = t.now
        pts, crop = _read_pts(t.win[0], t.win[1], t.regions["score"])
        if pts is not None:
            if pts != self.last_pts_sample_val:
                self._save_score_crop("pollscore", t, pts, crop)
            self.last_pts_sample_val = pts
        elif (self.frames_dir is not None and crop is not None
                and t.now - self.last_none_crop_t >= 3.0):
            self.last_none_crop_t = t.now
            self._save_score_crop("pollscore", t, pts, crop)
        return pts

    # ---- round state ----------------------------------------------------

    def _credit_reroll(self, t: Tick) -> None:
        """In-game chop ack: the layout re-rolling shortly after a click
        means the game accepted it as a chop. Checked every poll, any leaf
        zone, so the ack is caught the poll it happens. Late changes aren't
        credited — the round-end dissolve also changes the layout."""
        if self.hold_layout is None or self.hold_rerolled or t.layout == self.hold_layout:
            return
        self.hold_rerolled = True
        if (
            self.pending is not None
            and t.now - self.last_fire_t <= REROLL_ACK_MAX_S
            and t.bar_px >= BAR_DEAD_PIXEL_THRESHOLD
        ):
            set_registered(self.conn, self.pending[0], 1)
            self.registered_chops += 1
            self.estimated_points += 2 if self.pending[2] == "gold" else 1

    def _release_hold(self, t: Tick) -> None:
        """Post-chop re-arm (both aim modes): layout
        re-rolled (chop registered) AND the game's own
        chop-registration interval has passed — clicks earlier than
        that are silently ignored in-game (and an ignored click is
        pure downside: no point, still evaluated against red).
        Fallback deadline covers a 0px re-roll."""
        if self.hold_layout is None:
            return
        since_fire = t.now - self.last_fire_t
        fallback = since_fire >= COOLDOWN_AFTER_CLICK
        if fallback or (self.hold_rerolled and since_fire >= MIN_INTERCHOP_S):
            if not self.hold_rerolled and self.pending is not None:
                # No ack ever arrived — the game ignored the click.
                set_registered(self.conn, self.pending[0], 0)
            self.hold_layout = None

    def _stop_if_bar_gone(self, t: Tick) -> None:
        """Round-end check via bar disappearance — replaces game_over template."""
        if t.bar_px >= BAR_DEAD_PIXEL_THRESHOLD:
            self.bar_dead_since = None
        elif self.bar_dead_since is None:
            self.bar_dead_since = t.now
        elif t.now - self.bar_dead_since >= BAR_DEAD_GRACE_S:
            self._settle_pending("round_ended", t.now)
            print(f"Bar gone for {t.now - self.bar_dead_since:.1f}s (bar_px={t.bar_px}) — round ended, stopping.")
            pts = self.last_pts
            self._finish(f", last in-game PTS read: {pts if pts is not None else 'unread'}.")

    def _stop_if_starved(self, t: Tick) -> None:
        """Exit-on-starve: see STARVE_EXIT_S. The last chop's outcome is
        'survived' — nothing died; the round just priced the bot out."""
        if not self.chops or t.now - self.last_fire_t <= STARVE_EXIT_S:
            return
        self._settle_pending("survived", t.now)
        print(f"No safe fire window for {STARVE_EXIT_S:.0f}s — round has hit "
              f"its ceiling, stopping to bank the tokens.")
        pts = _read_pts(t.win[0], t.win[1], t.regions["score"])[0] or self.last_pts
        self._finish(f", in-game PTS: {pts if pts is not None else 'unread'}. "
                     f"EXIT the minigame in-game to bank them (each game starts fresh).")

    def _print_drought(self, t: Tick) -> None:
        """Drought heartbeat: a starving round is silent for up to 60s
        before the exit banks — which reads as a hang (the 21:01 run
        was failsafed 6s before its starve exit would have banked).
        Say what's happening while it happens."""
        drought_s = t.now - self.last_fire_t
        if not self.chops or drought_s < 15.0 or t.now - self.last_starve_print < 15.0:
            return
        v_max = self._v_max(t)
        v_desc = f"{v_max:.0f}" if v_max is not None else "?"
        print(f"  [starve] {drought_s:.0f}s without a safe "
              f"window (V_max ~{v_desc} px/s) — will bank at "
              f"{STARVE_EXIT_S:.0f}s")
        self.last_starve_print = t.now

    def _since_fire(self, now: float) -> float:
        """Seconds since the last chop, or since the start before the first."""
        return now - (self.last_fire_t if self.chops else self.start_t)

    def _settle_pending(self, outcome: str, at: float) -> None:
        if self.pending is not None:
            row_id, click_time, _ = self.pending
            set_outcome(self.conn, row_id, outcome, int((at - click_time) * 1000))
            self.pending = None

    def tally(self) -> str:
        return (f"{self.chops} clicks, {self.registered_chops} registered "
                f"by the game, ~{self.estimated_points} points expected")

    def _finish(self, tail: str) -> None:
        self.summary_printed = True
        print(f"Session result: {self.tally()}{tail}")
        self.conn.commit()
        self.conn.close()
        raise RoundOver

    # ---- aiming ---------------------------------------------------------
    # Each returns FIRED, the reason a possible fire was held, or None.

    def _aim_plan(self, t: Tick) -> str | None:
        """Planned-shot aiming: re-plan every poll from the freshest sample;
        commit (spin-wait to the scheduled instant, then fire) only when the
        click is within PLAN_COMMIT_S. Absolute-time scheduling makes the
        click immune to loop jitter — the spin-wait absorbs it."""
        if t.leaf_vx is None or abs(t.leaf_vx) < MIN_VX_FOR_FIRE:
            return None
        v_max = self._v_max(t)
        if v_max is None:
            return None
        drought_s = self._since_fire(t.now)
        plan = plan_shot(
            parse_layout(t.layout), float(t.pointer_x),
            1.0 if t.leaf_vx > 0 else -1.0,
            max(v_max, abs(t.leaf_vx)), t.bar.shape[1],
            earliest_impact_s=CLICK_LATENCY_S,
            sigma_ms=PLAN_SIGMA_MS,
            red_sigmas=(PLAN_RED_SIGMAS_FRESH if drought_s < 15.0
                        else PLAN_RED_SIGMAS_DROUGHT if drought_s < 30.0
                        else PLAN_RED_SIGMAS_STARVING),
            death_cost_pts=max(
                DEATH_COST_MIN,
                DEATH_COST_BASE
                - DEATH_COST_PER_AGE_S * (t.now - self.start_t)
                - DEATH_COST_PER_DROUGHT_S * drought_s,
            ),
        )
        if plan is None:
            return None
        self.saw_sweep1 = self.saw_sweep1 or plan.sweep == 1
        # Cross-pass gold chase: a green plan while viable gold
        # sits elsewhere on the bar defers exactly as in gate mode
        # (the planner already prefers gold when it's feasible
        # THIS sweep, so reaching here with a green plan means
        # gold is behind/red-flanked/absent).
        if plan.zone_kind == "g" and self._wait_for_gold(
                t, "gold on the bar but not plannable this "
                   "sweep — holding green fires for a gold pass"):
            return "gold_wait"
        self.waiting_gold = False

        fire_at = t.now + plan.impact_in_s - CLICK_LATENCY_S
        if fire_at - time.time() > PLAN_COMMIT_S:
            # Not yet in the commit window: keep polling — the
            # plan refreshes from a fresher sample next iteration.
            return None
        # Commit: hybrid sleep/spin to the scheduled instant
        # (Windows time.sleep granularity is ~15ms — the
        # final few ms busy-wait for sub-ms release).
        while (rem := fire_at - time.time()) > 0:
            if rem > 0.004:
                time.sleep(0.002)
        click_time = self._click_button(t)
        zone = "gold" if plan.zone_kind == "o" else "green"
        self._book_fire(
            t, click_time, zone,
            f"Planned {zone} impact at x={plan.target_x:.0f}"
            f"{' through the bounce' if plan.sweep else ''} "
            f"(from x={t.pointer_x}, vx={t.leaf_vx:+.0f} px/s, "
            f"margin {plan.margin_ms:.0f}ms, "
            f"horizon {plan.impact_in_s * 1000:.0f}ms)",
            aim_mode="plan",
            target_x=int(plan.target_x),
            plan_margin_ms=int(min(plan.margin_ms, 10**6)),
            plan_impact_in_ms=int(plan.impact_in_s * 1000),
            plan_sweep=plan.sweep,
            plan_saw_sweep1=int(self.saw_sweep1),
        )
        self.saw_sweep1 = False
        return FIRED

    def _aim_gate(self, t: Tick) -> str | None:
        """Reactive aiming: fire when the leaf is in a zone with enough
        runway before red."""
        if t.zone not in ("green", "gold"):
            return None
        # Time-to-red gate (directional, the load-bearing one) plus
        # the legacy pixel-margin floor. Direction must be KNOWN
        # (see MIN_VX_FOR_FIRE); the time estimate is the
        # position-aware eased model (see MIN_TIME_TO_RED_MS).
        if t.leaf_vx is None or abs(t.leaf_vx) < MIN_VX_FOR_FIRE:
            return None
        if t.red_dist is not None and t.red_dist < RED_SAFETY_MARGIN_PX:
            return None
        time_to_red_ms = None
        red_ahead = red_distance_ahead(t.bar, t.pointer_x, t.leaf_vx)
        if red_ahead is not None:
            v_max = self._v_max(t)
            if v_max is not None:
                time_to_red_ms = eased_time_to_red_ms(
                    t.pointer_x, t.leaf_vx, red_ahead,
                    max(v_max, abs(t.leaf_vx)), t.bar.shape[1],
                )
            # Red ahead but V_max not yet estimable (first ~150ms of
            # a round): wait for the estimate rather than fire blind.
            if time_to_red_ms is None or time_to_red_ms < MIN_TIME_TO_RED_MS:
                return None

        green = t.zone == "green"  # a leaf over gold always fires
        self.riding_gold = green and not self.gold_gave_up and self._ride_to_gold(t, red_ahead)
        if self.riding_gold:
            return "gold_ride"
        # The ride above declined — no gold reachable THIS sweep —
        # but gold elsewhere on the bar is worth a later pass.
        if green and self._wait_for_gold(
                t, "gold on the bar but not this sweep "
                   "— holding green fires for a gold pass"):
            return "gold_wait"
        self.waiting_gold = False

        if self.last_click == (t.pointer_x, t.zone):
            self.stagnation_count += 1
            if self.stagnation_count >= STAGNATION_LIMIT:
                print(f"Pointer stuck at x={t.pointer_x} in {t.zone} for {self.stagnation_count} clicks — minigame likely over, stopping.")
                self._finish(".")
        else:
            self.stagnation_count = 0

        click_time = self._click_button(t)
        runway = (f"red ahead {red_ahead}px ~{time_to_red_ms}ms"
                  if time_to_red_ms is not None else "no red ahead")
        self._book_fire(
            t, click_time, t.zone,
            f"Pointer at x={t.pointer_x} in {t.zone} "
            f"(red_d={t.red_dist}, vx={t.leaf_vx:+.0f} px/s, {runway})",
            aim_mode="gate",
            red_ahead_px=red_ahead,
            time_to_red_ms=time_to_red_ms,
        )
        return FIRED

    def _ride_to_gold(self, t: Tick, red_ahead: int | None) -> bool:
        """Same-sweep gold upgrade: when gold lies ahead of the leaf
        BEFORE any red, ride to it instead of taking the green —
        +2 beats +1, gold also slows the leaf, and the same sweep
        reaches it with no extra bounce (docs/chopping_notes.md).
        Subject to the shared chase deadline (gold_gave_up)."""
        gold_ahead = gold_distance_ahead(t.bar, t.pointer_x, t.leaf_vx)
        if gold_ahead is None or (red_ahead is not None and gold_ahead >= red_ahead):
            return False
        ride_ms = int(gold_ahead / abs(t.leaf_vx) * 1000)
        if ride_ms > GOLD_RIDE_MAX_MS or not self._chase_gold(t, same_sweep=True):
            return False
        if not self.riding_gold:
            print(f"  [aim] gold {gold_ahead}px ahead (~{ride_ms}ms) "
                  f"— riding past green")
        return True

    def _wait_for_gold(self, t: Tick, why: str) -> bool:
        """Cross-pass gold wait (see GOLD_WAIT_ENABLED / gold_wait.py): hold
        this green fire for gold elsewhere on the bar?"""
        if not GOLD_WAIT_ENABLED or self.gold_gave_up or "o" not in t.layout:
            return False
        if not self._chase_gold(t, same_sweep=False):
            return False
        if not self.waiting_gold:
            self.waiting_gold = True
            print(f"  [aim] {why}")
        return True

    def _chase_gold(self, t: Tick, same_sweep: bool) -> bool:
        if t.gold_viable is None:
            t.gold_viable = _gold_chase_viable(t.bar, self._v_max(t), t.leaf_vx)
            if not t.gold_viable and not self.gold_unviable_printed:
                self.gold_unviable_printed = True
                print("  [aim] gold present but red-flanked — "
                      "best window can't clear the gate; not chasing")
        hold, self.gold_since, self.gold_gave_up = update_gold_chase(
            self.gold_since, t.now, t.gold_viable, self._since_fire(t.now),
            same_sweep=same_sweep)
        if self.gold_gave_up:
            print(f"  [aim] gold unfireable at this speed (chased "
                  f"{t.now - self.gold_since:.1f}s) — taking greens "
                  f"until the next re-roll")
        return hold

    # ---- firing and logging ---------------------------------------------

    def _click_button(self, t: Tick) -> float:
        """AGENTS.md fire-first rule: click immediately after deciding —
        no random_delay / disk writes between sample and click, or
        the leaf moves before we click."""
        x, y = _center(t.regions["button"])
        click(t.win[0] + x, t.win[1] + y)
        return time.time()

    def _book_fire(self, t: Tick, click_time: float, zone: str, headline: str,
                   **chop_fields) -> None:
        """Everything that follows a click: log it and arm the fire hold.
        No blind cooldown sleep, so the loop keeps sampling while the chop
        registers."""
        self.last_click = (t.pointer_x, zone)
        gold_wait_ms = None
        wait_tag = ""
        if self.gold_since is not None:
            gold_wait_ms = int((click_time - self.gold_since) * 1000)
            wait_tag = (f" after {gold_wait_ms}ms gold wait"
                        + (" (deadline — took green)" if zone == "green" else ""))
        self.gold_since = None
        self.gold_gave_up = False
        self.gold_unviable_printed = False
        print(f"{headline} — chop #{self.chops + 1}{wait_tag}")

        self._settle_pending("survived", click_time)
        self.chops += 1
        self.chops_since_pts += 1
        bar_r = t.regions["bar"]
        button_x, button_y = _center(t.regions["button"])
        row_id = log_chop(
            self.conn,
            session_started=self.session_started,
            chop_idx=self.chops,
            clicked_at=datetime.now().isoformat(timespec="milliseconds"),
            pointer_x=t.pointer_x,
            zone=zone,
            nearest_red_distance=t.red_dist,
            red_safety_margin=RED_SAFETY_MARGIN_PX,
            bar_left=bar_r["left"],
            bar_top=bar_r["top"],
            bar_width=bar_r["width"],
            bar_height=bar_r["height"],
            button_click_x=button_x,
            button_click_y=button_y,
            window_w=t.win[2],
            window_h=t.win[3],
            leaf_vx_px_s=t.leaf_vx,
            gold_wait_ms=gold_wait_ms,
            code_commit=self.code_commit,
            source="bot",
            **chop_fields,
        )
        self._log_poll(t, click_time, fired=1)
        self.pending = (row_id, click_time, zone)
        if self.frames_dir is not None:
            # Fired frames always persist (written next iteration).
            self._queue_snap(t, click_time, f"chop{self.chops:03d}_")
        self.hold_layout = t.layout
        self.last_fire_t = click_time
        self.hold_rerolled = False
        self.hold_pts_read = False
        random_delay(20, 60)

    def _log_poll(self, t: Tick, at: float, fired: int = 0,
                  hold_reason: str | None = None) -> None:
        log_poll(self.conn, self.session_started, self._ms(at),
                 t.pointer_x, t.zone, t.red_dist, t.bar_px, fired,
                 zone_layout=t.layout, leaf_vx_px_s=t.leaf_vx,
                 hold_reason=hold_reason, pts_read=t.pts)
        self.last_poll_log = at

    def _ms(self, at: float) -> int:
        return int((at - self.start_t) * 1000)

    def _queue_snap(self, t: Tick, at: float, prefix: str) -> None:
        self.pending_snap = (t.bar, t.leaf, f"{prefix}t{self._ms(at):07d}")
        self.last_snap_t = at

    def _save_score_crop(self, kind: str, t: Tick, pts: int | None, crop) -> None:
        if self.frames_dir is not None and crop is not None:
            save_frame(self.frames_dir / f"{kind}_t{self._ms(t.now):07d}_r{pts}.png", crop)


def _center(region: dict) -> tuple[int, int]:
    return (region["left"] + region["width"] // 2,
            region["top"] + region["height"] // 2)


if __name__ == "__main__":
    run()
