"""Fishing minigame bot — main loop and config.

The fishing minigame is a hold-to-charge distance game (see
docs/fishing_minigame.md): hold LMB to fill a charge bar, release to land the
lure on a fish (Green/Eel/Squid/Whale) while avoiding mines. The bot casts
CLOSED-LOOP — it polls the charge bar while holding and releases at a target
fill (common.input.charge_and_release) — so the charge LEVEL is the control
variable; its learned model is charge_level <-> cast distance (cast_model),
fitted at startup from logged casts and refined by exploration (darts pattern).

STATUS: auto-starts (clicks the PLAY GAME prompt, like catching/mining — the
cast bar is the 'minigame active' signal), plays the picked cast-bar region
with calibrated colour detection, and aims off the charge bar. The charge fill
is a clean, in-crop, reproducible distance signal (validated offline on the
run-7 frames: landed_x ~ 5.0*charge); the closed-loop release also detects the
rod-not-ready state (fill stays 0 = previous lure still reeling) and skips that
cast instead of burning it (#58). Until MIN_SAMPLES charged casts exist the bot
explores random target charge levels and logs (charge_level, landed_dist).

Catches are detected by the PTS score DELTA (read before vs after each cast —
the game's own count, authoritative for the catch + points), which overrides and
rescues the far-cast / eel catches the bobber-disappearance heuristic misses
(#58/#63). The delta is the TOTAL points: sliding fish converge and are caught
together, so it can be a SUM (+1 green / +2 eel / +3 squid as a lone fish; any
other positive delta is a 'multi' catch worth its delta — NOT a whale). The score read falls back to that heuristic whenever
a digit isn't captured yet / the crop is unreadable (read is None). Grow the
digit-template library with `fishing --save-frames` + `fishing-capture-digits`.

The targets SLIDE (~cast 5+), so for a single-fish model cast the bot samples the
fish's velocity over a few quick polls and LEADS the aim to its predicted landing
(cast_model.lead_fish_dist) — shipped as a parity A/B (aim_mode model_lead vs
model_nolead) to prove it before defaulting, since the catch radius is tight
(#58). Open: warm-fish HSV verification + grey-mine detection (#63).
"""
import argparse
import random
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.monitor import save_frame
from common.options import env_flag
from common.input import charge_and_release, click, random_delay, check_failsafe
from common.session_log import session_log
from common.window import get_bounds, WindowNotFoundError
from common.git_info import current_code_commit
from common.auto_commit import commit_file_if_changed
from minigames.fishing.detector import (
    find_fish, find_mines, find_lure, find_game_over, find_cast_bar,
    find_play_button, find_charge_fill, find_eel, BAR_CLIP_MARGIN,
)
from minigames.fishing.fish_log import (
    open_db, log_cast, set_outcome, log_run, fetch_cast_samples,
)
from minigames.fishing.cast_model import (
    CastModel, FISH_VALUE, MIN_SAMPLES, fit_cast_model, charge_for_distance,
    distance_for_charge, choose_target, lands_on_mine_only, nearest_fish_target,
    theil_sen_velocity, lead_fish_dist, LEAD_TIME_FALLBACK_S,
)
from minigames.fishing.cast_outcome import (
    _classify_catch, _resolve_catch, _streak_after, attribute_catch, vanished_fish,
)
from minigames.fishing.score import read_score, score_crop

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
FISH_DB_PATH = _HERE / "assets" / "fishing.db"
REPO_ROOT = _HERE.parent.parent

WINDOW_TITLE = "Legends Of Idleon"
POLL_INTERVAL = 0.05

# Exploration charge range (fill px): random target charge levels within this
# span sample the charge->distance curve until the cast model is fitted.
# The charge thermometer ramps 0->~56 over the up-sweep then turns DOWN (it's a
# release-timing oscillation, #58). Keep explore targets safely below the peak
# so they're always reached on the up-sweep — a target above the peak would
# never trigger the release and the cast would fall to the max-hold backstop.
# The MIN is low (5, not 10) so exploration samples SHORT casts and the model's
# reach floor drops toward fish that spawn close to the dock — otherwise they sit
# below reach (~69px at charge 11) and can't be targeted (#58). It doubles as the
# floor for the close-fish 'nearest' aim (charge_for_distance min_charge).
EXPLORE_CHARGE_MIN = 5
EXPLORE_CHARGE_MAX = 50
# Fire an exploration cast every Nth cast even after the model is fitted, so
# the charge->distance surface keeps getting sampled (darts EXPLORE_EVERY_N).
EXPLORE_EVERY_N = 10

# Closed-loop charge-and-release timing (common.input.charge_and_release):
# poll the charge bar this often while holding; give the rod this long to
# start charging before declaring it not-ready (previous lure still reeling);
# never hold longer than this (the bar saturates ~750ms, so this bounds a
# stuck hold and the wait on an over-cap target).
CHARGE_POLL_S = 0.012  # tight poll: the bar rises ~0.1px/ms, so release-overshoot ~ grab(~13ms)+poll
# With the thermometer read correctly (find_charge_fill), the fill rises from 0
# within ~2-3 polls of a real hold, so the not-ready grace can be short; a
# genuinely-reeling rod leaves it at 0 and aborts here. (The old 0.8s was a
# band-aid for the wrong reading — x<10 read 0 forever, runs 8-10, #58.)
CHARGE_READY_GRACE_S = 0.4
# Backstop for a target the up-sweep never reaches: release near the up-sweep
# PEAK (~780ms) rather than holding into the down-sweep, which would cast at an
# unpredictable (low) fill. So cap just past the peak.
CHARGE_MAX_HOLD_S = 0.95
# After a not-ready abort, wait this long before retrying (the rod recovers
# over ~a cast cycle; the aborts are cheap — they poll for ready without
# burning a cast, unlike the old fixed-cooldown open-loop hold).
NOT_READY_RETRY_S = 0.3

# Landing measurement: the lure REELS IN after landing (the bobber's x
# decreases poll-to-poll until it vanishes — confirmed in the --save-frames
# trajectories, e.g. 161->126->62->15->gone). So the landing is the FARTHEST x
# the bobber reaches (max x), NOT the last/settled read (that's the retraction
# endpoint — the bug behind the same hold "landing" at 256 and 27). Poll,
# track the max x, and early-exit once the bobber retracts past it
# (x < max - LANDING_RETRACT_PX) or vanishes after being seen — keeping the
# grab count (screen-capture lag) low. CAST_SETTLE_S caps the wait (the lure
# arcs high / off-crop before landing on long casts).
CAST_SETTLE_S = 1.6
LANDING_POLL_S = 0.1
LANDING_RETRACT_PX = 25   # x dropped this far below the max = reeling in (landed)
# A landing is trusted only if the lure SETTLED there: >= MIN_LANDING_DETECTIONS
# sightings within LANDING_STABLE_PX of the farthest x. A lone find_lure flicker
# (a mid-arc catch or a false match — e.g. run-13 cast 2's single x=93) was being
# logged as a landing and corrupting the fill->distance fit (#58).
LANDING_STABLE_PX = 10
MIN_LANDING_DETECTIONS = 2
# A catch is a fish that sat within this many px of the landing just before the
# lure arrived and is GONE after (the caught fish vanishes). Observed catch
# offsets: ~2-11px (run 14 casts 6/9), so 15 covers a hit while excluding a
# fish the lure clearly overshot (cast 3: fish 203, lure 226 = miss).
CATCH_RADIUS = 15
# Max px a fish can SLIDE between the pre-arrival frame and the landed frame, used
# by vanished_fish to PAIR a near-landing fish to a post sighting of the same kind
# (it moved, wasn't caught) vs counting it caught. Set to the documented MAX
# per-cast slide (~32px over the full ~1.3s decision->landing; pre->post is only
# the lure's visible flight, so this is a generous upper bound). The asymmetry
# justifies erring large: over-pairing only loses a multi-attribution to the SAFE
# fallback (the score-delta kind guess + a +1 streak stand), while UNDER-pairing
# counts a slid-away fish as caught — the kind-only bug this fixes (#66, review).
# Calibratable from --save-frames pre/post pairs.
SLIDE_BUDGET_PX = 32
# Moving-target lead: the targets SLIDE back and forth (~cast 5+, growing
# through a game; see docs). For a single-fish model cast the bot samples the
# fish over a few quick polls BEFORE firing to estimate its slide velocity
# (Theil-Sen), then leads the aim to the predicted landing — shipped as a parity
# A/B (aim_mode model_lead vs model_nolead, cast_model.lead_fish_dist). The
# samples come from frames grabbed before the cast decision, so the closed-loop
# cast isn't biased by the small added latency and no disk write goes between the
# decision and the hold. Both arms sample (matched latency); only the lead arm
# applies the lead.
LEAD_SAMPLES = 4            # fish sightings for the velocity fit (incl. the decision frame)
LEAD_SAMPLE_DT_S = 0.05     # spacing between velocity polls (span ~0.15s, above the noise floor)

# Wait between casts (the next charge can't start until the lure resets).
CAST_COOLDOWN_S = 0.6
# Auto-start (like catching/mining): click the PLAY GAME prompt to begin ONE
# minigame, play it, then STOP on game-over (no auto-replay). After a click,
# wait this long before re-clicking (the minigame is loading).
START_CLICK_COOLDOWN_S = 2.0
# Give up after this many PLAY GAME clicks that don't produce a cast bar.
MAX_START_ATTEMPTS = 3
# Once playing, the cast bar being gone this long means the attempt ended
# (rides out brief detection dropouts). The cast bar is the 'active' signal —
# it only exists during play, unlike a fish/colour count that the entry scene
# would false-trigger. Game-over template detection (game_over.png) is primary
# when that asset exists.
BAR_GONE_GAMEOVER_S = 3.0
# Bar present but NO FISH detected: a brief gap is normal (between spawns / a
# detection blink), but a SUSTAINED stretch means the detector can't see this
# area's fish — a NEW WORLD AREA shifts the scenery behind the overlay and can
# break the colour/shape gates. The bot would otherwise spin here SILENTLY
# forever. Warn once the stretch exceeds this, and with --save-frames dump the
# no-fish frame this often so the miss is diagnosable offline (#72). NOT an
# auto-recovery (casting blind into an unknown area would just farm mines) — it
# surfaces the problem; the fix is detector tuning on the captured frames.
NO_FISH_WARN_S = 4.0
NO_FISH_SAVE_EVERY_S = 2.0


def _landing_from_detections(dets, stable_px: int = LANDING_STABLE_PX,
                             min_dets: int = MIN_LANDING_DETECTIONS):
    """The landing from a list of (x, y, frame) lure sightings: the entry at the
    FARTHEST x, accepted only if at least `min_dets` sightings settled within
    `stable_px` of it. Returns that (x, y, frame), or None when the lure was seen
    too few times / only flickered (so the cast isn't logged with a bad landing,
    #58). Pure — the IO poll lives in _measure_landing."""
    if len(dets) < min_dets:
        return None
    farthest = max(dets, key=lambda d: d[0])
    near = [d for d in dets if d[0] >= farthest[0] - stable_px]
    if len(near) < min_dets:
        return None              # the max was a lone transient, not a settle
    return farthest


def _cast_origin(play_region: dict, bar: tuple[int, int, int, int] | None) -> tuple[int, int]:
    """Lure cast origin (play-region-relative) — distance is measured from
    here, so it anchors the cast model. The lure is cast RIGHTWARD along the
    cast bar, so the origin is the bar's LEFT edge at its mid-height (the track
    start near the player). Falls back to the play-region centre when the bar
    isn't detected."""
    if bar is not None:
        x, y, w, h = bar
        return (x, y + h // 2)
    return (play_region["width"] // 2, int(play_region["height"] * 0.66))


# Dynamic play-crop padding around the DETECTED cast bar (full-window coords).
# The play crop is anchored to the bar — NOT a fixed regions.json rectangle — so
# it follows the player-anchored minigame. A fixed crop barely contained the bar
# (2px of margin) and clipped its left edge off-screen when the player stood a
# little differently, so the charge bar / score / cast origin anchored to that
# edge all read garbage and the whole session failed (#58). Left pad clears the
# cast origin (the bar's left edge); the vertical pad covers the fish that sit
# above/below the bar (detector.BAR_VPAD).
PLAY_PAD_L = 55
PLAY_PAD_R = 30
PLAY_PAD_V = 30


def _play_crop_from_bar(bar_full, win_w, win_h,
                        pad_l=PLAY_PAD_L, pad_r=PLAY_PAD_R, pad_v=PLAY_PAD_V):
    """A dynamic play-crop rect (window-relative ``{left, top, width, height}``)
    around the cast bar detected on the FULL window, plus the bar's position
    WITHIN that crop. Anchoring the crop to the bar (clamped to the window) keeps
    detection player-position-independent. Pure."""
    bx, by, bw, bh = bar_full
    pl, pt = max(0, bx - pad_l), max(0, by - pad_v)
    pr, pb = min(win_w, bx + bw + pad_r), min(win_h, by + bh + pad_v)
    play = {"left": pl, "top": pt, "width": pr - pl, "height": pb - pt}
    bar = (bx - pl, by - pt, bw, bh)
    return play, bar


def _explore_charge(model, origin_x, mines, fish, tries=6):
    """A random exploration charge whose predicted landing avoids a mine-only
    spot (wiki: a mine with no fish fails; a fish even over a mine scores).
    Model casts target a fish and are already safe, so this only guards the
    explore/fallback casts that fire at no particular fish. With no model the
    landing can't be predicted (just return a random charge); falls back to the
    last draw if every try lands on a mine."""
    c = random.randint(EXPLORE_CHARGE_MIN, EXPLORE_CHARGE_MAX)
    if model is None or not mines:
        return c
    for _ in range(tries):
        landing_x = origin_x + distance_for_charge(model, c)
        if not lands_on_mine_only(landing_x, mines, fish):
            return c
        c = random.randint(EXPLORE_CHARGE_MIN, EXPLORE_CHARGE_MAX)
    return c


@dataclass
class Lead:
    """Moving-target lead telemetry, named as its casts columns (defaults = no lead)."""
    arm_fish_vx_px_s: float | None = None
    lead_time_s: float | None = None
    lead_px_intended: float | None = None
    lead_px_effective: float = 0.0
    lead_clamped: int = 0
    lead_clamp_reason: str | None = None
    lead_n_samples: int | None = None


@dataclass
class Cast:
    """One cast, filled in as it is aimed and released."""
    fish: list[dict]
    mines: list[dict]
    origin_x: int
    origin_y: int
    aim_mode: str = "explore"
    target: dict | None = None
    target_charge: int = 0
    lead: Lead = field(default_factory=Lead)
    fired_at: str = ""
    full_before: np.ndarray | None = None
    score_before: int | None = None
    charge: int = 0
    hold_ms: int = 0


@dataclass
class Outcome:
    """What a released cast did, named as its casts columns. None = not measured."""
    charge_level: int | None
    score_after: int | None
    landed_x: int | None = None
    landed_y: int | None = None
    landed_dist_px: int | None = None
    landed_kind: str | None = None
    points: int | None = None
    made: int | None = None
    catch_dx: int | None = None
    catch_dy: int | None = None
    detect_source: str | None = None


@dataclass
class FishingRun:
    """One run of the bot: the state its steps share, and the steps."""
    db: sqlite3.Connection
    session_started: str
    code_commit: str | None
    model: CastModel | None
    frames_dir: Path | None = None    # where --save-frames writes
    n_casts: int = 0
    n_not_ready: int = 0
    points_total: int = 0
    max_streak: int = 0
    end_reason: str = "process_exit"
    streak: int = 0
    charge_attempt: int = 0   # every charge_and_release call (ready or not) — frame tag
    game_running: bool = False        # confirmed active: the cast bar is present
    start_attempts: int = 0          # consecutive PLAY GAME clicks with no game started
    last_start_click: float = 0.0
    last_active_time: float = 0.0   # wall-clock the cast bar was last seen
    no_fish_since: float | None = None  # wall-clock the bar went fish-less (None = fish seen) (#72)
    nofish_warned: bool = False
    last_nofish_save: float = 0.0
    clipped_notified: bool = False  # warned once that the bar is cut off at the screen edge
    # This tick's window bounds, cast bar (full-window coords), play crop, and
    # the bar's position within that crop.
    win: tuple[int, int, int, int] = (0, 0, 0, 0)
    bar_full: tuple[int, int, int, int] = (0, 0, 0, 0)
    play: dict = field(default_factory=dict)
    bar: tuple[int, int, int, int] = (0, 0, 0, 0)

    def _grab_play(self) -> np.ndarray:
        return grab_region(self.win[0] + self.play["left"], self.win[1] + self.play["top"],
                           self.play["width"], self.play["height"])

    def handle_no_bar(self, full) -> bool:
        """No cast bar on screen: start the minigame, or wait. True when the run is over."""
        if not self.game_running:
            # --- Startup: click the PLAY GAME prompt (like catching/mining).
            # The prompt sits above the player; match it on the full window.
            btn = find_play_button(full)
            if btn is not None and time.time() - self.last_start_click >= START_CLICK_COOLDOWN_S:
                return self._click_start(btn)
            # No prompt and no bar yet — the minigame is loading; wait.
        # Was playing and the bar vanished -> the attempt ended. STOP (one
        # game per run, like catching — no auto-replay).
        elif time.time() - self.last_active_time > BAR_GONE_GAMEOVER_S:
            self.end_reason = "game_over"
            print(f"Cast bar gone {BAR_GONE_GAMEOVER_S:.0f}s — minigame over. "
                  f"Casts={self.n_casts} points={self.points_total}.")
            return True
        time.sleep(POLL_INTERVAL)
        return False

    def _click_start(self, btn) -> bool:
        """Click PLAY GAME; True (run over) once the attempts are used up."""
        if self.start_attempts >= MAX_START_ATTEMPTS:
            self.end_reason = "no_start"
            print(f"Clicked PLAY GAME {self.start_attempts}x with no minigame "
                  f"starting — giving up.")
            return True
        bx, by = btn
        self.start_attempts += 1
        self.last_start_click = time.time()
        print(f"PLAY GAME at ({bx},{by}) — starting minigame "
              f"(attempt {self.start_attempts}/{MAX_START_ATTEMPTS}).")
        click(self.win[0] + bx, self.win[1] + by)
        return False

    def anchor_play_crop(self, full, bar_full) -> np.ndarray:
        """Take this tick's play crop from the cast bar; returns the crop's pixels."""
        # --- Cast bar present: the minigame is active. Anchor a dynamic play
        # crop to the detected bar so everything downstream (fish, origin, score,
        # charge, landing) is player-position-independent. `frame` is a slice of
        # the full window; `bar` is the bar's position within it. ---
        win_w, win_h = self.win[2:]
        self.bar_full = bar_full
        self.play, self.bar = play, bar = _play_crop_from_bar(bar_full, win_w, win_h)
        frame = full[play["top"]:play["top"] + play["height"],
                     play["left"]:play["left"] + play["width"]].copy()
        if not self.game_running:
            self.game_running = True
            print(f"Minigame active (cast bar at {bar}) — casting.")
        self.last_active_time = time.time()
        # Corner cut-off (game bug): the board doesn't fully render in the right
        # corner, so the cast bar is clipped at the window's right edge. The bot
        # plays the visible (left) portion — origin/charge/score are intact — but
        # the far right is missing, so warn once (reposition for the full board).
        if not self.clipped_notified and bar_full[0] + bar_full[2] >= win_w - BAR_CLIP_MARGIN:
            self.clipped_notified = True
            print(f"NOTE: cast bar is cut off at the screen's right edge "
                  f"(width {bar_full[2]}px vs ~304 full) — the board is incomplete "
                  f"(corner cut-off bug). Playing the visible portion; move away "
                  f"from the corner for the full board.")
        return frame

    def game_over_shown(self, frame) -> bool:
        is_over, go_conf = find_game_over(frame)
        if is_over:
            self.end_reason = "game_over"
            print(f"Game over detected (conf={go_conf:.2f}). "
                  f"Casts={self.n_casts} points={self.points_total}.")
        return is_over

    def wait_for_fish(self, full) -> None:
        # Bar present but no fish this poll. A brief gap is normal (between
        # spawns / a detection blink), but a SUSTAINED stretch means the
        # detector can't see this area's fish (a new biome shifts the scenery
        # behind the overlay). Without this the bot spins here SILENTLY forever
        # and --save-frames captures nothing (frames only save post-cast), so
        # the miss is undiagnosable. Warn once it persists + dump the no-fish
        # frame periodically with --save-frames (#72).
        now = time.time()
        if self.no_fish_since is None:
            self.no_fish_since = now
        stuck_s = now - self.no_fish_since
        if stuck_s > NO_FISH_WARN_S and not self.nofish_warned:
            print(f"cast bar present but NO FISH detected for {stuck_s:.0f}s — "
                  f"the detector likely can't see this area's fish. Bot is "
                  f"waiting, not frozen. Re-run with --save-frames (or use "
                  f"fishing-observe) to capture the scene for detector tuning.")
            self.nofish_warned = True
        if self.frames_dir is not None and now - self.last_nofish_save > NO_FISH_SAVE_EVERY_S:
            save_frame(self.frames_dir / f"nofish_{datetime.now():%H%M%S}_{int(stuck_s)}s.png", full)
            self.last_nofish_save = now
        time.sleep(POLL_INTERVAL)

    def play_cast(self, fish, mines) -> None:
        """One cast, from picking the target to logging what it caught."""
        self.no_fish_since = None     # fish back -> re-arm the warning for a later stretch
        self.nofish_warned = False
        cast = Cast(fish, mines, *_cast_origin(self.play, self.bar))
        self._aim(cast)
        if not self._hold_and_release(cast):
            return
        self.n_casts += 1
        row_id = self._log_release(cast)

        # Locate the bobber landing (max-x poll) to classify the hit and supply
        # landed_dist (the charge->distance model's training target). The cast
        # power is `charge` from the release above — the robust, in-crop signal.
        lure, post, pre_frame = self._measure_landing()

        # PTS score AFTER the landing — read immediately to minimise the lag
        # between the catch (score ticks when the fish vanishes at landing) and
        # the read. score_after - score_before is the ground-truth catch below.
        full_after = grab_region(*self.win)
        out = Outcome(charge_level=cast.charge or None,
                      score_after=read_score(full_after, self.bar_full))
        vanished = self._judge_landing(cast, out, lure, post, pre_frame)
        self._credit_catch(out, cast.score_before, vanished)
        set_outcome(self.db, row_id, **vars(out))
        self._save_score_crop("before", cast.full_before, cast.score_before)
        self._save_score_crop("after", full_after, out.score_after)
        random_delay(int(CAST_COOLDOWN_S * 1000), int(CAST_COOLDOWN_S * 1000) + 200)

    def _aim(self, cast: Cast) -> None:
        """Choose what to cast at and the charge level to release at."""
        model = self.model
        if model is None or (self.n_casts + 1) % EXPLORE_EVERY_N == 0:
            cast.target_charge = _explore_charge(model, cast.origin_x, cast.mines, cast.fish)
            return
        cast.target = choose_target(cast.fish, model, cast.origin_x)
        if cast.target is not None:
            self._aim_at_target(cast)
            return
        # All detected fish are out of the model's reach — typically too
        # CLOSE to the dock (below the ~69px reach floor). Aim SHORT at the
        # nearest one, extrapolating the charge down to EXPLORE_CHARGE_MIN,
        # rather than a random far explore that flings the lure past them
        # into a mine (#58). The cast lands near the dock either way, so
        # it's safe even where the linear fit drifts at low charge; the
        # score delta records a catch if it lands. (Exploration's lowered
        # MIN extends the reach floor down so these become true model casts.)
        cast.aim_mode = "nearest"
        cast.target = nearest_fish_target(cast.fish, cast.origin_x)
        cast.target_charge = charge_for_distance(
            model, cast.target["target_dist"], min_charge=EXPLORE_CHARGE_MIN)

    def _aim_at_target(self, cast: Cast) -> None:
        """Model aim at cast.target, leading its slide on the lead arm."""
        # The targets slide, so the decision-time x is stale by landing.
        # For a SINGLE fish, sample its velocity over a few quick polls
        # and refresh the target x (both A/B arms — matched latency).
        lead_vx = None
        if len(cast.fish) == 1:
            samples, latest = self._sample_fish_velocity(cast.target["kind"], cast.target["x"])
            lead_vx = theil_sen_velocity(samples)
            cast.lead.lead_n_samples = len(samples)
            cast.lead.arm_fish_vx_px_s = lead_vx
            cast.target = {**cast.target, "x": latest,
                           "target_dist": abs(latest - cast.origin_x)}
        dist = cast.target["target_dist"]
        # Parity A/B: lead the slide on even casts (model_lead), hold the
        # un-led aim on odd (model_nolead), so the two accumulate under
        # matched conditions — promote off the A/B only on disjoint-CI
        # evidence (#48). Only the lead arm applies the velocity.
        lead_arm = self.n_casts % 2 == 0
        cast.aim_mode = "model_lead" if lead_arm else "model_nolead"
        if lead_arm and lead_vx is not None:
            led_dist, lead_px, reason = lead_fish_dist(
                dist, lead_vx, LEAD_TIME_FALLBACK_S, *self.model.reach_px())
            # Re-check mine-avoidance at the LED landing — leading moves it
            # off the fish's cell, so 'aimed at a fish = safe' no longer
            # holds; drop the lead (aim at the fish) on a mine-only spot.
            if lands_on_mine_only(cast.origin_x + led_dist, cast.mines, cast.fish):
                led_dist, lead_px = dist, 0.0
                reason = "mine"   # lead dropped: led onto a mine
            dist = led_dist
            cast.lead.lead_time_s = LEAD_TIME_FALLBACK_S
            cast.lead.lead_px_intended = lead_vx * LEAD_TIME_FALLBACK_S or None
            cast.lead.lead_px_effective = lead_px
            cast.lead.lead_clamped = 1 if reason else 0
            cast.lead.lead_clamp_reason = reason or None
        cast.target_charge = charge_for_distance(self.model, dist)

    def _sample_fish_velocity(self, kind, seed_x):
        """Track one fish over a few quick polls to estimate its slide velocity for
        the moving-target lead. Returns ``([(monotonic_t, x), ...], latest_x)``: the
        first sample is seeded from the caller's decision-frame detection, then
        LEAD_SAMPLES-1 more are taken LEAD_SAMPLE_DT_S apart. Stops early if the fish
        drops out — a gap would fake a large velocity, so the buffer is kept
        contiguous. IO only; the robust
        velocity fit is cast_model.theil_sen_velocity. Used for both A/B arms (matched
        latency); the samples are grabbed BEFORE the cast decision, so the closed-loop
        cast isn't biased and nothing is written between the decision and the hold."""
        samples = [(time.monotonic(), float(seed_x))]
        latest = seed_x
        for _ in range(LEAD_SAMPLES - 1):
            time.sleep(LEAD_SAMPLE_DT_S)
            same = [f for f in find_fish(self._grab_play(), bar=self.bar) if f["kind"] == kind]
            if not same:
                break              # dropped the fish -> keep the buffer contiguous
            latest = min(same, key=lambda f: abs(f["x"] - latest))["x"]
            samples.append((time.monotonic(), float(latest)))
        return samples, latest

    def _hold_and_release(self, cast: Cast) -> bool:
        """Fire the cast. False when the rod wasn't ready, so nothing was cast."""
        # Closed-loop cast: hold while polling the charge bar, release at
        # target_charge. The cast distance is set by the charge level we release
        # at (not where the click lands), so there's no sampled-then-stale
        # latency to fight as in the click-timing games — but no disk writes go
        # between the decision and the hold. The read_charge closure grabs the
        # play crop and reads the left-edge fill each poll.
        cast.fired_at = datetime.now().isoformat(timespec="milliseconds")
        cx = self.win[0] + self.play["left"] + self.play["width"] // 2
        cy = self.win[1] + self.play["top"] + self.play["height"] // 2

        # PTS score BEFORE the cast — the authoritative catch signal (the game's
        # own count). Full window, anchored to the cast bar. Closed-loop timing
        # isn't biased by a pre-hold read (the cast power is the release fill, not
        # a sampled instant), so this sits safely before the hold. None until the
        # digits are captured / on an unreadable frame -> the delta falls back to
        # the bobber-disappearance heuristic below (#58/#63). The crop is saved
        # AFTER the cast (deferred disk write — never between decision and hold).
        cast.full_before = grab_region(*self.win)
        cast.score_before = read_score(cast.full_before, self.bar_full)

        # The LIVE charge meter is a vertical red thermometer LEFT of the cast
        # bar (find_charge_fill), read from the FULL window anchored to the cast
        # bar in full-window coords (the play crop's x<10 misses it entirely —
        # the thermometer renders left of the crop, #58). The closure tracks the
        # PEAK fill (and dumps each poll's full frame with --save-frames).
        self.charge_attempt += 1
        fills: list[int] = []
        held: list[tuple[np.ndarray, int]] = []    # first + last (frame, fill)

        def _read_charge():
            # Fast poll: grab + read only. NO per-poll frame SAVE — writing a
            # full-window PNG each poll stalled the loop ~40ms and the fast-
            # rising bar overshot the target by 20+ (run 11). Under --save-frames
            # we only KEEP a reference to the first + last hold frame (no copy, no
            # disk in the loop) and write them AFTER release — diagnostic data for
            # the charge-reader redo (#83), which needs the rising/reeling states
            # the static captures miss.
            full = grab_region(*self.win)
            c = find_charge_fill(full, self.bar_full)
            fills.append(c)
            if self.frames_dir is not None:
                held[1:] = [(full, c)]
            return c

        hold_t0 = time.monotonic()
        cast.charge, ready = charge_and_release(
            cx, cy, cast.target_charge, _read_charge,
            poll_s=CHARGE_POLL_S, ready_grace_s=CHARGE_READY_GRACE_S,
            max_hold_s=CHARGE_MAX_HOLD_S)
        # Measured closed-loop hold (the data to fit the lead's decision->landing
        # time and replace LEAD_TIME_FALLBACK_S; hold_ms was logged None before).
        cast.hold_ms = round((time.monotonic() - hold_t0) * 1000)

        if held:
            self._save_hold_frames(held, cast.charge, ready)
        if not ready:
            # Rod not ready: the fill never crossed the floor within the grace
            # (previous lure still reeling, OR the bar didn't start charging in
            # time). Skip the cast — don't log/count it — and retry after a beat.
            # The peak/polls report makes the not-charging vs not-ready split
            # visible without needing the saved frames.
            self.n_not_ready += 1
            print(f"rod not ready: peak charge {max(fills)} over "
                  f"{len(fills)} polls / {CHARGE_READY_GRACE_S}s — waiting")
            time.sleep(NOT_READY_RETRY_S)
        return ready

    def _save_hold_frames(self, held, charge: int, ready: bool) -> None:
        # Diagnostic (--save-frames only): the hold's first + last full frame,
        # named with the charge each read and whether the rod was ready — to
        # debug find_charge_fill on the reeling/rising states static captures
        # miss (#83 redo). Written here, after release, so the poll loop never
        # stalls (the per-poll save caused the run-11 overshoot).
        (ff, fc), (lf, lc) = held[0], held[-1]
        rtag = "rdy" if ready else "notrdy"
        tag = f"charge{self.charge_attempt:03d}"
        save_frame(self.frames_dir / f"{tag}_first_c{fc}_{rtag}.png", ff)
        save_frame(self.frames_dir / f"{tag}_last_c{lc}_rel{charge}_{rtag}.png", lf)

    def _log_release(self, cast: Cast) -> int:
        """Print and log the cast just released; returns its DB row id."""
        target = cast.target
        tag = (f"{target['kind']}@{target['target_dist']}px" if target else "explore")
        print(f"cast #{self.n_casts} charge={cast.charge} (aim {cast.target_charge}) "
              f"[{cast.aim_mode}] -> {tag} "
              f"(fish={len(cast.fish)} mines={len(cast.mines)} streak={self.streak})")
        return log_cast(
            self.db,
            session_started=self.session_started,
            attempt_idx=1,
            cast_idx=self.n_casts,
            fired_at=cast.fired_at,
            hold_ms=cast.hold_ms,   # measured closed-loop hold (for the lead time fit)
            aim_mode=cast.aim_mode,
            cast_origin_x=cast.origin_x,
            cast_origin_y=cast.origin_y,
            target_kind=(target["kind"] if target else "explore"),
            target_x=(target["x"] if target else None),
            target_dist_px=(target["target_dist"] if target else None),
            target_charge_level=cast.target_charge,
            predicted_dist_px=(int(distance_for_charge(self.model, cast.target_charge))
                               if self.model else None),
            streak_before=self.streak,
            n_fish=len(cast.fish),
            n_mines=len(cast.mines),
            window_w=self.win[2],
            window_h=self.win[3],
            # The cast bar's FULL-WINDOW position (the player's area). Everything
            # anchors to it — the score crop, charge thermometer, cast origin — and
            # those non-fish readers read over the scenery BEHIND it, so a failure
            # is position-dependent (same biome, different area; #82/#83). cast_origin_x
            # is only crop-relative (~55), so this is the missing screen-position state.
            bar_screen_x=self.bar_full[0],
            bar_screen_y=self.bar_full[1],
            score_before=cast.score_before,
            **vars(cast.lead),
            code_commit=self.code_commit,
            source="bot",
        )

    def _measure_landing(self):
        """Poll find_lure after a cast and return (landed (x, y), frame): the
        bobber's FARTHEST x = the landing (it reels in after landing, so max-x is
        the landing, not the settled/retracted read). Exits early once the bobber
        retracts past the max or vanishes after being seen, keeping the grab count
        low. (None, None) if never seen (cast landed off the play region).

        The cast power is the charge bar (returned by charge_and_release at
        release), not measured here — this poll only locates the bobber to classify
        the hit and supply landed_dist as the model's training target.

        The landing is trusted only if the lure SETTLED (MIN_LANDING_DETECTIONS
        sightings near the farthest x); a single flicker returns (None, None, ...) so
        it isn't logged (#58).

        Returns (landing (x, y), landed_frame, pre_frame). `pre_frame` is the last
        frame BEFORE the lure first appears — the catch test compares the fish there
        (about to be caught) against the landed frame, since a caught fish DISAPPEARS
        (a fish present at the landing post-cast means it was NOT caught, #58).

        When frames_dir is set (--save-frames), every poll frame is saved with the
        find_lure x (or NA) in the name — for debugging which moment the landing
        read latches onto (#58)."""
        dets: list[tuple[int, int, "object"]] = []   # all (x, y, frame) sightings
        pre_frame = None             # most recent frame before the lure appears
        deadline = time.time() + CAST_SETTLE_S
        j = 0
        while time.time() < deadline:
            post = self._grab_play()
            lure = find_lure(post)
            if self.frames_dir is not None:
                lx = lure[0] if lure is not None else "NA"
                save_frame(self.frames_dir / f"cast{self.n_casts:02d}_p{j:02d}_x{lx}.png", post)
            j += 1
            if lure is not None:
                dets.append((lure[0], lure[1], post))
                if lure[0] < max(d[0] for d in dets) - LANDING_RETRACT_PX:
                    break              # reeling in past the landing -> done
            elif dets:
                break                  # bobber vanished after landing -> done
            else:
                pre_frame = post       # not seen yet -> keep as the pre-catch frame
            time.sleep(LANDING_POLL_S)
        landing = _landing_from_detections(dets)
        if landing is None:
            return None, None, pre_frame
        return (landing[0], landing[1]), landing[2], pre_frame

    def _judge_landing(self, cast: Cast, out: Outcome, lure, post, pre_frame):
        """Fill in where the cast landed and what the fish on the bar say it
        caught. Returns the fish that vanished there (None without a landing)."""
        if lure is not None:
            out.landed_x, out.landed_y = lure
            # Catch = a fish near the landing JUST BEFORE the lure arrives is gone
            # after it lands (a caught fish vanishes); a fish still there = miss.
            pre_fish = find_fish(pre_frame, bar=self.bar) if pre_frame is not None else []
            post_fish = find_fish(post, bar=self.bar)
            out.landed_kind, out.made = _classify_catch(
                pre_fish, post_fish, out.landed_x, CATCH_RADIUS)
            out.detect_source = "landing"
            out.landed_dist_px = abs(out.landed_x - cast.origin_x)
            # Catch-geometry telemetry: lure offset to the nearest pre-cast fish
            # (lure - fish). made doesn't track the x gap alone, so log dx AND dy.
            nearest = min(pre_fish, key=lambda f: abs(f["x"] - out.landed_x), default=None)
            if nearest is not None:
                out.catch_dx = out.landed_x - nearest["x"]
                out.catch_dy = out.landed_y - nearest["y"]
            return vanished_fish(pre_fish, post_fish, out.landed_x, CATCH_RADIUS, SLIDE_BUDGET_PX)
        if cast.target is not None and cast.target["kind"] == "eel":
            # Far eel casts often don't settle a measurable bobber, so the
            # landing-based test never runs and the catch goes unrecorded (run
            # 19 caught 2 eels logged as nothing). But an eel (<=1 on the bar,
            # and the cast aimed right at it) is caught if it's GONE from the bar
            # afterward — check that directly (#63).
            after = self._grab_play()
            if find_eel(after, bar=find_cast_bar(after)) is None:
                out.landed_kind, out.made, out.landed_x = "eel", 1, cast.target["x"]
                out.detect_source = "eel_absence"
        return None

    def _credit_catch(self, out: Outcome, score_before, vanished) -> None:
        """Settle the outcome against the PTS score; update the points and the streak."""
        # The score delta overrides the bobber/eel heuristic when it's readable
        # (see _resolve_catch) — the game's own count, authoritative.
        out.landed_kind, out.made, out.detect_source = _resolve_catch(
            (out.landed_kind, out.made, out.detect_source), score_before, out.score_after)
        if not out.made:
            if out.made == 0:
                self.streak = 0          # a measured miss breaks the streak
            # made is None (the cast wasn't measured) -> streak unchanged
            return
        # Points: the score DELTA is the game's own count, so it's the truth
        # even for a converged multi-catch (landed_kind 'multi'/'eel+squid' has
        # no single FISH_VALUE — its points are the delta). The heuristic paths
        # fall back to the kind's value.
        by_score = out.detect_source == "score"
        out.points = (out.score_after - score_before if by_score
                      else FISH_VALUE.get(out.landed_kind, 0))
        self.points_total += out.points

        # Attribute the catch's KIND(s) and per-fish COUNT from the fish that
        # vanished near the landing, cross-checked against the score delta — what
        # the delta alone can't tell (a +2 is a lone eel OR two greens; a +5
        # 'multi' is eel+squid). Refines only the cosmetic landed_kind label and
        # the per-fish streak count (#66/#70); points + made already come from the
        # authoritative delta. Only on a delta-confirmed catch with a MEASURED
        # landing (vanished set) — far-cast rescues keep the delta guess + a +1
        # streak (the cross-check can't run with no fish frames).
        n_caught = 1
        if by_score and vanished is not None:
            label, count = attribute_catch(vanished, out.points)
            if label is not None:
                out.landed_kind = label     # 'eel+squid' etc. (was the opaque 'multi')
                n_caught = count
        # Streak: advance by the NUMBER OF FISH caught (the game counts per
        # fish, so a converged multi-catch is +2/+3, not +1; n_caught from the
        # vanished-fish attribution, 1 when unmeasured, #70) — except a Whale
        # resets to 1 (wiki). _streak_after handles both, incl. a converged
        # label that contains a whale.
        self.streak = _streak_after(self.streak, out.landed_kind, n_caught)
        self.max_streak = max(self.max_streak, self.streak)

    def _save_score_crop(self, when: str, full, score) -> None:
        # Deferred debug saves of the before/after PTS crops (never between the
        # fire decision and the hold). --save-frames feeds fishing-capture-digits
        # to grow the digit-template library (the score climbs 0->9 across casts).
        crop = score_crop(full, self.bar_full) if self.frames_dir is not None else None
        if crop is not None:
            save_frame(self.frames_dir / f"score_c{self.n_casts:02d}_{when}_r{score}.png", crop)


def run():
    parser = argparse.ArgumentParser(description="Fishing minigame bot")
    parser.add_argument(
        "--save-frames", action="store_true",
        help="Save each cast's landing-poll frames to assets/captures/"
             "botrun_<stamp>/ (gitignored), named with the find_lure x — to "
             "debug landing detection (the launcher's toggle sets "
             "FISHING_SAVE_FRAMES).")
    args = parser.parse_args()
    save_frames = args.save_frames or env_flag("FISHING_SAVE_FRAMES")
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        session_started = datetime.now().isoformat(timespec="seconds")
        code_commit = current_code_commit(REPO_ROOT)
        if code_commit:
            print(f"Code commit: {code_commit}")
        db = open_db(FISH_DB_PATH)
        # Fit the hold<->distance cast model from past measured casts (darts
        # startup-fit pattern). None until MIN_SAMPLES landings exist, which
        # needs assets/lure.png for landing measurement — until then the bot
        # explores (random holds) and logs them.
        samples = fetch_cast_samples(db)
        model = fit_cast_model(samples)
        if model is None:
            print(f"cast model: not fitted ({len(samples)} charged casts "
                  f"< {MIN_SAMPLES}) — exploring charge levels "
                  f"[{EXPLORE_CHARGE_MIN},{EXPLORE_CHARGE_MAX}]")
        else:
            lo, hi = model.reach_px()
            print(f"cast model: fitted on {model.n} casts — "
                  f"charge {model.charge_min}-{model.charge_max} reaches "
                  f"{lo:.0f}-{hi:.0f} px")
        started_at = time.time()
        bot = FishingRun(db, session_started, code_commit, model)
        try:
            _run_inner(bot, save_frames)
        except KeyboardInterrupt:
            bot.end_reason = "keyboard_interrupt"
            raise
        except Exception as e:  # FailSafeException (corner-slam) and any crash
            bot.end_reason = type(e).__name__
            raise
        finally:
            log_run(
                db,
                session_started=session_started,
                attempt_idx=1,
                ended_at=datetime.now().isoformat(timespec="seconds"),
                n_casts=bot.n_casts,
                n_not_ready=bot.n_not_ready,
                points_total=bot.points_total or None,
                max_streak=bot.max_streak,
                duration_s=round(time.time() - started_at, 1),
                end_reason=bot.end_reason,
                code_commit=code_commit,
            )
            db.close()
            commit_file_if_changed(
                REPO_ROOT,
                "minigames/fishing/assets/fishing.db",
                "chore(fishing): refresh fishing.db (auto)",
            )


def _run_inner(bot: FishingRun, save_frames: bool) -> None:
    print(f"Fishing bot starting — tracking window {WINDOW_TITLE!r}. "
          f"Move mouse to a corner to abort.")
    time.sleep(2)

    if save_frames:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bot.frames_dir = _HERE / "assets" / "captures" / f"botrun_{stamp}"
        bot.frames_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving cast frames to {bot.frames_dir} (--save-frames)")

    while True:
        check_failsafe()
        try:
            bot.win = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(1)
            continue

        # Detect the cast bar on the FULL window (not a fixed regions.json crop,
        # which clipped the bar's left edge off-screen when the player stood a bit
        # differently — breaking the charge/score/origin anchored to it, #58). The
        # bar is the 'minigame active' signal: it only exists during play (a
        # colour count would false-trigger on the entry scene).
        full = grab_region(*bot.win)
        bar_full = find_cast_bar(full)
        if bar_full is None:
            if bot.handle_no_bar(full):
                return
            continue

        frame = bot.anchor_play_crop(full, bar_full)
        if bot.game_over_shown(frame):
            return

        # Confine detection to the cast bar — over the raw frame the world
        # scenery (tan dock, shore plants) floods the colour masks (#63).
        mines = find_mines(frame, bar=bot.bar)
        fish = find_fish(frame, bar=bot.bar, mines=mines)
        if fish:
            bot.play_cast(fish, mines)
        else:
            bot.wait_for_fish(full)


if __name__ == "__main__":
    run()
