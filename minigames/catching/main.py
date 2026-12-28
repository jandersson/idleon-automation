import argparse
import csv
import math
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.input import click, random_delay, check_failsafe
from common.monitor import save_frame
from common.options import env_flag
from common.regions import get_region
from common.score_diff import score_region
from common.session_log import session_log
from common.window import get_bounds, WindowNotFoundError
from common.git_info import current_code_commit
from common.auto_commit import commit_file_if_changed
from minigames.catching.detector import find_avatar, find_next_gap, find_play_button
from minigames.catching.catch_log import open_db, log_flap, log_run
from minigames.catching.score import make_pts_reader
from minigames.catching.controller import (
    load_dynamics, should_flap_now, hover_target_y, floor_rescue_due,
    coast_rescue_due, plan_flap, RingProjector,
    VY_BLACKOUT_S, ECHO_SUPPRESS_S,
)

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
CATCH_DB_PATH = _HERE / "assets" / "catching.db"
DIGIT_TEMPLATES_DIR = _HERE / "assets" / "digit_templates"
# Dense per-poll trajectory traces (--trace / CATCHING_TRACE). Gitignored —
# they're regenerable bulk like captures/. Each run writes one CSV; the fit in
# controller.py reads them to estimate the avatar's vertical dynamics (#60).
TRACES_DIR = _HERE / "assets" / "traces"
# Fitted vertical dynamics for the predictive flap timer (controller.py, #60).
# Committed (it's the model, not regenerable bulk); written by fitting a
# --trace CSV. When present and --model/CATCHING_USE_MODEL is set, the timed
# flap is decided by the model instead of the hand-tuned constants below.
DYNAMICS_PATH = _HERE / "assets" / "dynamics.json"
TRACE_COLUMNS = [
    "t", "fly_x", "fly_y", "fly_vy",
    "gap_top", "gap_bottom", "gap_left_x", "gap_right_x", "gap_center",
    "target_y", "fired", "where",
]
REPO_ROOT = _HERE.parent.parent

WINDOW_TITLE = "Legends Of Idleon"
POLL_INTERVAL = 0.02

# Read the "N PTS" score this often (seconds) — NOT every poll. OCR (a small
# grab + template match) is cheap but the flap loop must stay fast, and the
# score only ticks on a hoop pass-through, so ~2 Hz captures every change.
# Sampled AFTER the flap block so it never sits between a flap decision and
# the click (the AGENTS.md click-timing rule).
SCORE_SAMPLE_INTERVAL = 0.5

# --save-frames debug capture cadence (seconds). Throttled and placed after
# the flap so it never delays a click. Writes full-window + play-region
# snapshots to a gitignored dir for offline detector diagnosis.
FRAME_SAVE_INTERVAL = 0.3
# Built once: a read_pts(score_crop) -> int | None bound to the digit
# template library. Returns None for uncaptured digits, so max-tracking
# never records a false-high (grow the library with catching-capture-digits).
_read_pts = make_pts_reader(DIGIT_TEMPLATES_DIR)

# Flap policy. Aim the fly at the next hoop's CENTRE when one is visible,
# else hover at this fraction of the play-region height so it never
# free-falls between hoops (the old policy only flapped near a detected
# hoop's bottom and did nothing without one — the fly sank and died).
# From the observe frames the fly/hoop sit around mid-height.
DEFAULT_HOVER_FRAC = 0.5
# Flap once the fly has fallen this many px BELOW the target (screen y grows
# downward). A small deadband so it oscillates around the target.
FLAP_MARGIN = 6
# Trigger the flap this many px BELOW the hoop centre. The avatar's bob is a
# fixed ~47px (the game's flap impulse) and the ring opening is ~53px, so the
# bob CAN fit inside — but it was riding ~7px high and clipping the TOP edge
# (measured bob 50-97 vs opening 54-107). Triggering below centre shifts the
# whole bob DOWN so it centres on the opening; the avatar then stays inside
# the ring through the pass and threads at ANY arrival phase, which is what
# makes threading reliable without true arrival-timing. ~half the bob minus
# the rate-limit sag. Visual-tune: clips top -> raise; clips bottom -> lower.
FLAP_CENTER_DROP_PX = 12

# Phase-timing (#60). The avatar's bob is ~55px peak-to-peak (measured from
# the saved frames) — bigger than the ring's passable hole — so it can't hover
# THROUGH a ring; it has to COAST through, timed so its slow descent lines up
# with the crossing. When a hoop's leading edge gets within LEAD_DIST_PX of the
# avatar AND the avatar is low in its bob (so a flap lifts it), fire ONE timed
# flap; then suppress hover flaps for COAST_S while it descends through the
# hole, flapping only to stay off the bottom ring edge. Provisional — these
# set the bob phase vs the crossing, so they're the knobs to visual-tune.
LEAD_DIST_PX = 45
COAST_S = 0.5
COAST_RESCUE_PX = 6
# Only fire the timed flap when the avatar is at least this far BELOW the hoop
# centre (low in its bob). Firing at the centre over-lifts the avatar above
# the hole (run 12 crashed firing at fly_y == centre); the timed flaps that
# threaded fired from ~+6..+17 below centre. So the lift launches a consistent
# slow descent through the hole.
TIMED_LOW_OFFSET_PX = 6

# Min seconds between flaps — caps the flap rate, which sets the avatar's max
# reachable height (it flaps to rise, gravity pulls between flaps). History:
# 0.12 left it stuck low; 0.08 lifted it but the first ring-threading run
# (#60) showed it PEAKING at y~92 while ring centres sit at y~80 — i.e. at
# 0.08 it can't climb high enough and clips the ring's lower edge. Lowered to
# 0.05 so it can reach the ring centres. Still PROVISIONAL — visual-tune
# (threads vs slams the top); a per-shot fly_y/ring-centre fit needs the
# score-on-banner read (#60) for an objective signal.
MIN_CLICK_INTERVAL = 0.05

# Auto-start (#47): the bot clicks "PLAY GAME" to start ONE game, plays it,
# then STOPS when the fly dies — it does NOT auto-replay the next daily play
# (auto-replay-all is a possible future opt-in). After a click, poll for the
# fly for up to this long WITHOUT re-clicking or re-matching the button — the
# fly needs flapping the instant it appears, so we must NOT sleep the load.
START_CLICK_COOLDOWN_S = 2.0
# Give up starting after this many PLAY-GAME clicks that don't produce a fly
# (the click missed, or no plays left). Only governs the initial start.
MAX_START_ATTEMPTS = 3

# Game over: once a game has started, the fly being gone this long means the
# attempt ended (it died / the prompt is back), so exit cleanly. Long enough
# to ride out brief mid-play fly-detection dropouts, short enough to stop
# promptly without re-clicking PLAY GAME.
FLY_GONE_GAMEOVER_S = 2.0

# Game over (motionless sprite): a live avatar bobs/free-falls continuously,
# so if the tracked sprite holds |vy| below this for STATIC_GAMEOVER_S it's a
# static blob left after the attempt ended (the minigame closed and find_fly
# latched onto scenery) — end the run instead of flapping a phantom. Observed
# desert failure: 94 flaps frozen at fly_y=104 vy=0, no game-over, run only
# stopped by the corner-slam.
FREEZE_VY_THRESHOLD = 8     # px/s; the blob sits at exactly 0, a live avatar well above
STATIC_GAMEOVER_S = 2.0

# Start confirmation: catching is entered from busy world maps whose dark
# enemy/scenery sprites land in the sky-band play crop and false-trigger
# find_fly as a STATIC blob at a fixed y (observed in a desert region:
# 42 flaps all at fly_y=104, vy=0, PLAY GAME never clicked). A real fly
# bobs/free-falls, so only treat a game as started once the detected fly's y
# has spanned at least this many px over the last few detections — a static
# false-positive never does. Until then the PLAY GAME button, not the fly,
# drives the loop.
START_MOTION_RANGE_PX = 10
START_MOTION_FRAMES = 8

# Startup free-fall arrest (run 15, 2026-06-17): the avatar spawns and
# free-falls ~50px before fly_started_moving confirms the game (it needs
# motion = the avatar falling), landing ~5px from the floor — a coin-flip
# whether the first in-game flap catches it (run 14 recovered from y=140; run
# 15 hit ~145 and died). Once PLAY GAME has been clicked, flap a detected fly
# that's fallen below this fraction of the play height to keep it up DURING
# confirmation. The flaps also add the y-motion the confirmation needs, so the
# game confirms sooner. Gated on start_attempts>0 so a world-map scenery blob
# (no prompt ever clicked) can't trigger phantom flapping.
STARTUP_FLAP_FRAC = 0.5

# --- Region anchoring to the PLAY GAME prompt (issue #60) -----------------
# The catching minigame is a player-anchored overlay BAND (banner + avatar +
# hoops) drawn over the local biome, not a fixed-position screen. The band
# sits at a fixed offset from the PLAY GAME prompt (both are drawn above the
# player), so deriving the play crop from the detected prompt centre tracks
# the band across world regions — a fixed top-of-window rectangle misses it
# when the player stands lower. Offsets measured from the desert run (prompt
# at (670,226), avatar at (666,170)). The avatar is at the prompt's x, so
# it's searched in a NARROW central strip: a wide dark-blob search latches
# onto desert scenery instead of the (differently-coloured) avatar.
ANCHOR_PLAY_HALF_W = 260       # play crop half-width about the prompt x
ANCHOR_PLAY_TOP_DY = -135      # play crop top, relative to the prompt y
ANCHOR_PLAY_HEIGHT = 185
ANCHOR_AVATAR_DX = -4          # avatar x offset from the prompt x
ANCHOR_AVATAR_HALF_W = 35      # avatar search half-width
ANCHOR_AVATAR_BAND_H = 150     # avatar search height from the play-crop top
                               # (tall enough that a falling avatar isn't lost
                               # before the bot flaps it; excludes the banner)
# Score readout ("N PTS") position relative to the prompt — the banner is
# player-anchored too, so the score crop follows it across regions. Offset
# measured from the desert run (prompt (670,226), "1" digit at ~(610,268)).
ANCHOR_SCORE_DX = -62          # score crop left, relative to the prompt x
ANCHOR_SCORE_DY = 40           # score crop top, relative to the prompt y
ANCHOR_SCORE_W = 50            # wide enough for ~3 digits before "PTS"
ANCHOR_SCORE_H = 16


def _anchored_play_region(bx, by, win_w, win_h):
    """Play crop derived from the PLAY GAME prompt centre (bx, by), clamped to
    the window. The minigame band is player-anchored at a fixed offset from
    the prompt, so this follows the band across world regions (issue #60)."""
    left = max(0, bx - ANCHOR_PLAY_HALF_W)
    top = max(0, by + ANCHOR_PLAY_TOP_DY)
    right = min(win_w, bx + ANCHOR_PLAY_HALF_W)
    bottom = min(win_h, top + ANCHOR_PLAY_HEIGHT)
    return {"left": left, "top": top, "width": right - left, "height": bottom - top}


def _find_avatar(frame, play_region, anchor):
    """Locate the avatar (fly / horseshoe / whatever the biome uses) in the
    play frame. With a prompt anchor, search only a NARROW central x-strip at
    the player's fixed x (= prompt x) — a whole-frame densest-dark-blob search
    latches onto desert scenery, not the avatar (#60). Returns frame-relative
    (x, y) or None. Without an anchor, falls back to the whole-frame find."""
    if anchor is None:
        return find_avatar(frame)
    cx = anchor[0] + ANCHOR_AVATAR_DX - play_region["left"]  # avatar x in the frame
    x0 = max(0, cx - ANCHOR_AVATAR_HALF_W)
    x1 = min(frame.shape[1], cx + ANCHOR_AVATAR_HALF_W)
    y1 = min(frame.shape[0], ANCHOR_AVATAR_BAND_H)
    if x1 <= x0 or y1 <= 0:
        return find_avatar(frame)
    found = find_avatar(frame[0:y1, x0:x1])
    if found is None:
        return None
    return (found[0] + x0, found[1])


def timed_flap_due(fly_x, fly_y, gap_left_x, gap_center_y,
                   lead_dist_px=LEAD_DIST_PX, low_offset_px=TIMED_LOW_OFFSET_PX) -> bool:
    """Fire the phase-timed flap: the hoop's leading edge is within
    lead_dist_px of the avatar AND the avatar is well below the hoop centre
    (low_offset_px down, i.e. low in its bob), so the flap launches a
    consistent slow descent through the hole as the hoop crosses. False with no
    hoop, or while the avatar is high (a flap there over-lifts past the ring)."""
    if gap_left_x is None or gap_center_y is None:
        return False
    dist = gap_left_x - fly_x
    return 0 < dist <= lead_dist_px and fly_y >= gap_center_y + low_offset_px


def startup_flap_due(fly_y, play_height, play_started,
                     frac=STARTUP_FLAP_FRAC) -> bool:
    """During the startup window (after PLAY GAME is clicked, before the game
    is confirmed), flap a detected fly that has fallen below `frac` of the play
    height — arresting the spawn free-fall before it reaches the floor.
    `play_started` is True once PLAY GAME has been clicked, so a world-map
    scenery blob (no prompt) never triggers it."""
    return bool(play_started) and fly_y > play_height * frac


def fly_started_moving(recent_ys, min_range=START_MOTION_RANGE_PX) -> bool:
    """True once the detected fly's y has spanned at least `min_range` px over
    the buffered detections — i.e. a real bobbing/free-falling fly, not a
    static scenery blob mistaken for the fly at the entry prompt. The gate
    that stops a false fly from being read as a started game (see the desert-
    region failure in START_MOTION_RANGE_PX's note)."""
    return len(recent_ys) >= 2 and max(recent_ys) - min(recent_ys) >= min_range


def _read_score(anchor, win_left, win_top, win_w, win_h):
    """Grab the "N PTS" readout (anchored to the prompt, like the play crop)
    and OCR it, or None. Separate small grab so it doesn't disturb the flap
    loop's frame. Returns None with no anchor, nothing readable, or a digit
    not in the template library yet."""
    if anchor is None:
        return None
    bx, by = anchor
    left = max(0, bx + ANCHOR_SCORE_DX)
    top = max(0, by + ANCHOR_SCORE_DY)
    w = min(win_w - left, ANCHOR_SCORE_W)
    h = min(win_h - top, ANCHOR_SCORE_H)
    if w <= 0 or h <= 0:
        return None
    frame = grab_region(win_left + left, win_top + top, w, h)
    crop = score_region(frame, 0, 0, w, h)
    return _read_pts(crop)


class FlapPolicy:
    """Decides, poll by poll, whether to flap and why (#60, #61).

    The bob is bigger than the hole, so coast THROUGH a ring rather than
    hover: when a hoop's leading edge nears and the avatar is low in its bob,
    fire ONE timed launch flap, then suppress hover flaps for COAST_S so the
    slow descent carries it through the hole (flapping only to stay off the
    bottom edge). Between rings, hover the centred bob.

    sim.py drives this same class, so what the simulator scores is what plays.
    """

    def __init__(self, dyn=None, planner: bool = False) -> None:
        self.dyn = dyn          # fitted Dynamics, or None for hand-tuned timing
        self.planner = planner  # needs dyn
        self.last_click = -math.inf
        self.coast_until = 0.0  # suppress hover flaps until here (timed coast through a hole)
        self.proj: RingProjector | None = None  # created at the first ring detection

    def decide(self, now, fly_x, fly_y, fly_vy, gap, target_y,
               play_height) -> tuple[bool, str, bool]:
        """(flap, where, is_launch). `gap` is (top, bottom, left_x, right_x) or
        None; `where` names the branch that decided."""
        if self.planner:
            return self._decide_planned(now, fly_x, fly_y, fly_vy, gap, target_y, play_height)
        gap_top, gap_bottom, gap_left_x, gap_right_x = gap or (None,) * 4
        # The launch-flap decision: the fitted model when active, else the
        # hand-tuned phase-timing heuristic. Both gate on the coast window so a
        # launch isn't re-fired mid-coast.
        if self.dyn is not None:
            launch = should_flap_now(fly_x, fly_y, gap_left_x, gap_right_x,
                                     gap_top, gap_bottom, self.dyn)
        else:
            center = (gap_top + gap_bottom) // 2 if gap is not None else None
            launch = timed_flap_due(fly_x, fly_y, gap_left_x, center)
        # The phase-timed LAUNCH wins first — it fires in the same low-in-the-
        # bob zone as the floor rescue, and if floor preempts it (run 16: floor
        # 22 vs model 2) the launch is starved and never sets the coast, so the
        # avatar over-lifts into the next crossing and clips the top. The launch
        # also flaps UP, so it's a floor-safe choice; floor backstops the polls
        # where no launch is due (still beats coast, so a held coast / detection
        # gap can't sink the avatar — the 2026-06-17 sink death).
        if launch and now >= self.coast_until:
            return True, "model" if self.dyn is not None else "timed", True
        if floor_rescue_due(fly_y, fly_vy, play_height):
            return True, "floor", False
        if now < self.coast_until:
            return self._coast_rescue(fly_y, fly_vy, gap_bottom, play_height), "coast", False
        # Model path flaps AT the bob bottom (no margin) so the apex centres
        # on the hole; the +FLAP_MARGIN delayed the flap ~6px, letting the
        # floor rescue preempt the hover on HIGHER green rings and anchor the
        # apex low (run 17 clipped a green ring's bottom, apex 88 vs centre
        # 73). The hand-tuned path keeps its margin.
        hover_margin = 0 if self.dyn is not None else FLAP_MARGIN
        where = f"gap=[{gap_top}..{gap_bottom}]" if gap is not None else "hover"
        return fly_y > target_y + hover_margin, where, False

    def _decide_planned(self, now, fly_x, fly_y, fly_vy, gap, target_y,
                        play_height) -> tuple[bool, str, bool]:
        """The #61 phase-locked path."""
        if gap is not None:
            gap_top, gap_bottom, gap_left_x, gap_right_x = gap
            if self.proj is None:
                self.proj = RingProjector(fly_x, self.dyn.approach_speed)
            self.proj.update(now, gap_left_x, gap_right_x, gap_top, gap_bottom)
        ring = self.proj.get(now) if self.proj is not None else None
        left_x, right_x, top, bottom = ring or (None,) * 4
        # vy across the click stall reads near-zero garbage — the
        # planner must not trust it (VY_BLACKOUT_S).
        since_click = now - self.last_click
        vy = None if since_click < VY_BLACKOUT_S else fly_vy
        flap, mode, floor_frac = plan_flap(
            fly_y, vy, left_x, right_x, top, bottom, fly_x, play_height, self.dyn,
            speed=self.proj.speed() if self.proj is not None else None)
        # Echo suppression: right after the stall the trigger conditions
        # re-read true while the fresh bob is still near its flap point —
        # don't re-flap it.
        echo_clear = since_click >= ECHO_SUPPRESS_S
        # Floor gets the echo treatment too: right after a deep (setup)
        # flap the position still reads below the bound and the
        # stall-spanning vy is garbage — an ungated check re-flaps the
        # fresh bob. A genuinely continued sink re-arms via fresh
        # positive vy. During an under-dodge the floor runs
        # POSITIONAL-ONLY (its lookahead fires ~15px above the bound —
        # exactly the dodge bob's band clearance).
        floor_ok = echo_clear or (vy is not None and vy > 50)
        floor_vy = None if mode == "dodge_under" else vy
        if flap and mode == "launch" and now >= self.coast_until:
            return True, "launch", True
        if floor_ok and floor_rescue_due(fly_y, floor_vy, play_height,
                                         frac=floor_frac or 0.70):
            return True, "floor", False
        if now < self.coast_until:
            return self._coast_rescue(fly_y, fly_vy, bottom, play_height), "coast", False
        if flap:
            return echo_clear, mode, False
        if ring is None:
            # nothing to plan against (pre-first-ring / stale ring):
            # natural cycle on the held/default target
            return fly_y > target_y and echo_clear, "hover", False
        return False, "wait", False

    def _coast_rescue(self, fly_y, fly_vy, gap_bottom, play_height) -> bool:
        # Descending-only rescue — see coast_rescue_due for why the
        # descent gate matters (ascent-blind rescue over-lifts the fresh
        # launch into the top rim; run 16's death signature).
        floor = (gap_bottom - COAST_RESCUE_PX) if gap_bottom is not None \
            else (play_height - 25)
        return coast_rescue_due(fly_y, fly_vy, floor)

    def can_click(self, now) -> bool:
        return now - self.last_click >= MIN_CLICK_INTERVAL

    def clicked(self, at, is_launch: bool = False) -> None:
        """Call only when a click went out: a coast started on a rate-limited
        (blocked) launch has no lift, and the avatar sinks below the hole."""
        self.last_click = at
        if is_launch:
            self.coast_until = at + COAST_S


def run():
    parser = argparse.ArgumentParser(description="Catching (Flappy) minigame bot")
    parser.add_argument(
        "--save-frames", action="store_true",
        help="Save full-window + play-region snapshots to assets/captures/"
             "botrun_<stamp>/ (gitignored) for offline detector diagnosis — "
             "what the fly/ring detectors actually saw. Throttled and placed "
             "after the flap, so it never delays a click. The launcher's "
             "'Save frames' toggle sets CATCHING_SAVE_FRAMES instead.",
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="Write a dense per-poll trajectory CSV to assets/traces/ "
             "(gitignored) — every poll's (t, fly_y, fly_vy, gap, fired, "
             "where) for offline fitting of the avatar's vertical dynamics "
             "(controller.py, #60). Cheap (no image encode); pairs well with "
             "--save-frames. The launcher's toggle sets CATCHING_TRACE.",
    )
    parser.add_argument(
        "--model", action="store_true",
        help="Use the fitted predictive flap timer (controller.py, #60) for "
             "the phase-timed launch instead of the hand-tuned constants — "
             "needs assets/dynamics.json (fit a --trace run first). Falls back "
             "to the hand-tuned timing if the file is missing. The launcher's "
             "toggle sets CATCHING_USE_MODEL.",
    )
    parser.add_argument(
        "--planner", action="store_true",
        help="Use the #61 phase-locked flap planner (controller.plan_flap: "
             "setup->launch alignment, side-dodges, live speed tracking) "
             "instead of the --model launch+hover path. Implies --model's "
             "dynamics requirement; falls back like --model when "
             "assets/dynamics.json is missing. Opt-in until live-validated "
             "(sim: 3.7x the baseline's thread mean, 45%% full-stream "
             "survival vs 0). Env: CATCHING_PLANNER.",
    )
    args = parser.parse_args()
    # The GUI can't pass --save-frames (it launches with no CLI args), so also
    # honour the CATCHING_SAVE_FRAMES env var its 'Save frames' toggle sets.
    save_frames = args.save_frames or env_flag("CATCHING_SAVE_FRAMES")
    trace = args.trace or env_flag("CATCHING_TRACE")
    use_planner = args.planner or env_flag("CATCHING_PLANNER")
    use_model = args.model or env_flag("CATCHING_USE_MODEL") or use_planner
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        session_started = datetime.now().isoformat(timespec="seconds")
        code_commit = current_code_commit(REPO_ROOT)
        if code_commit:
            print(f"Code commit: {code_commit}")
        if not (_HERE / "assets" / "fly.png").exists():
            print("WARNING: assets/fly.png not found — the fly detector can't "
                  "match, so zero flaps will be logged. Capture + extract the "
                  "template first (catching-capture during a game, then "
                  "catching-extract-fly).")
        db = open_db(CATCH_DB_PATH)
        started_at = time.time()
        bot = CatchingBot(db, session_started, code_commit)
        try:
            bot.play(save_frames=save_frames, trace=trace,
                     use_model=use_model, use_planner=use_planner)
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
                n_flaps=bot.n_flaps,
                duration_s=round(time.time() - started_at, 1),
                end_reason=bot.end_reason,
                final_score=bot.final_score,
                min_click_interval=MIN_CLICK_INTERVAL,
                flap_margin=FLAP_MARGIN,
                hover_frac=DEFAULT_HOVER_FRAC,
                code_commit=code_commit,
            )
            if bot.trace_file is not None:
                bot.trace_file.close()  # flushes the buffered trace
            db.close()
            # Tracked DB — other machines get the data via `git pull`.
            commit_file_if_changed(
                REPO_ROOT,
                "minigames/catching/assets/catching.db",
                "chore(catching): refresh catching.db (auto)",
            )


class GameOver(Exception):
    """The attempt ended and said why; leaves the poll loop."""


class CatchingBot:
    """One attempt: start the game, flap through it, log it."""

    def __init__(self, db, session_started: str, code_commit: str | None) -> None:
        self.db = db
        self.session_started = session_started
        self.code_commit = code_commit
        self.policy = FlapPolicy()
        # Read by run() when the attempt ends, however it ends.
        self.n_flaps = 0
        self.end_reason = "process_exit"
        self.final_score: int | None = None  # max PTS read during the run
        self.trace_file = None

        self.game_running = False      # confirmed a REAL game (prompt gone + fly moving)
        self.anchor: tuple[int, int] | None = None  # PLAY GAME prompt centre; anchors the play crop (#60)
        self.start_attempts = 0        # consecutive PLAY-GAME clicks with no game starting
        self.last_start_click = 0.0    # wall-clock of the last PLAY GAME click
        self.recent_fly_y: deque[int] = deque(maxlen=START_MOTION_FRAMES)  # for the start-motion gate
        self.prev_fly: tuple[int, float] | None = None  # (fly_y, wall_clock) of last detected frame, for velocity
        self.last_fly_time = 0.0       # wall-clock of the last fly detection (game-over bail)
        self.last_motion_time = 0.0    # wall-clock the sprite last moved (motionless game-over)
        self.last_gap_center: int | None = None  # last detected hoop centre; held over detection gaps
        self.last_score_sample = 0.0   # wall-clock of the last throttled score read
        self.last_score: int | None = None  # most recent PTS read, logged per flap
        self.trace_writer = None
        self.trace_t0 = 0.0
        self.frames_dir: Path | None = None
        self.last_frame_save = 0.0
        self.frame_idx = 0

    def play(self, save_frames=False, trace=False, use_model=False,
             use_planner=False) -> None:
        print(f"Catching bot starting — tracking window {WINDOW_TITLE!r}. Move mouse to a corner to abort.")
        time.sleep(2)
        self.policy = self._load_policy(use_model, use_planner)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if save_frames:
            self.frames_dir = _HERE / "assets" / "captures" / f"botrun_{stamp}"
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving frames to {self.frames_dir} (--save-frames)")
        self.trace_t0 = time.time()
        if trace:
            self._open_trace(TRACES_DIR / f"trace_{stamp}.csv")
        try:
            while True:
                self._poll()
        except GameOver:
            pass

    def _load_policy(self, use_model: bool, use_planner: bool) -> FlapPolicy:
        """Predictive flap timer (#60): only active when --model is set AND a fitted
        dynamics file exists, else the hand-tuned timed_flap_due drives the launch
        (so a missing/half-baked model can't regress the working ~2-hoop play)."""
        dyn = load_dynamics(DYNAMICS_PATH) if use_model else None
        if use_model and dyn is None:
            print(f"--model set but no fitted dynamics at {DYNAMICS_PATH.name} — "
                  "using the hand-tuned phase timing. Fit a --trace run first.")
        elif dyn is not None:
            print(f"Predictive flap timer ON: g={dyn.gravity:.0f} "
                  f"flap_vy={dyn.flap_vy:.0f} approach={dyn.approach_speed:.0f}")
        planner = use_planner and dyn is not None
        if planner:
            print("Phase-locked planner ON (#61): setup->launch alignment, "
                  "side-dodges, live speed tracking.")
        return FlapPolicy(dyn, planner)

    def _open_trace(self, path: Path) -> None:
        """Dense trajectory trace (--trace): one CSV row per in-game poll.
        run()'s finally closes the file on EVERY exit path (return / Ctrl-C /
        failsafe), flushing the buffer — so no per-poll flush is needed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_file = open(path, "w", newline="")
        self.trace_writer = csv.writer(self.trace_file)
        self.trace_writer.writerow(TRACE_COLUMNS)
        print(f"Tracing trajectory to {path} (--trace)")

    def _poll(self) -> None:
        check_failsafe()
        try:
            win = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError as e:
            print(e)
            time.sleep(1)
            return
        left, top, win_w, win_h = win

        # Once a game has been started, anchor the play crop to the PLAY GAME
        # prompt position (the band moves with the player across regions, #60).
        # Before the first click, fall back to the picked/static play region.
        if self.anchor is not None:
            play = _anchored_play_region(*self.anchor, win_w, win_h)
        else:
            play = get_region(_HERE, "play", win_w, win_h)
            if play is None:
                print("No 'play' region in regions.json. Run catching-pick-play-region first.")
                time.sleep(2)
                return

        frame = grab_region(left + play["left"], top + play["top"],
                            play["width"], play["height"])
        fly = _find_avatar(frame, play, self.anchor)
        if not self.game_running and not self._start_game(win, play, fly):
            return
        if fly is None:
            # The fly is gone -> the attempt is over (it died / the prompt is
            # back). STOP — do NOT re-click PLAY GAME. The grace rides out
            # brief mid-play detection dropouts.
            if time.time() - self.last_fly_time > FLY_GONE_GAMEOVER_S:
                self._end("game_over", f"Fly gone {FLY_GONE_GAMEOVER_S:.0f}s — attempt over.")
        else:
            self._play_frame(win, play, frame, fly)
        time.sleep(POLL_INTERVAL)

    def _end(self, reason: str, message: str) -> None:
        self.end_reason = reason
        print(f"{message} Flaps: {self.n_flaps}.")
        raise GameOver

    def _start_game(self, win, play, fly) -> bool:
        """One poll before the game is confirmed. True once it has started.

        The PLAY GAME prompt is authoritative. Don't trust find_fly here: on
        busy world maps a dark enemy / scenery sprite in the sky-band crop
        false-triggers it as a static blob, which used to make the bot "play" a
        phantom and never click PLAY GAME. Drive off the button instead, and
        only hand control to the fly once it's confirmed to be MOVING."""
        btn = find_play_button(grab_region(*win))
        if btn is not None:
            # At the entry prompt. If we just clicked, wait it out rather
            # than spamming plays; else click PLAY GAME (attempt-capped so
            # we give up if no game ever starts). Prompt is player-
            # anchored, so the match searched the FULL window.
            if time.time() - self.last_start_click < START_CLICK_COOLDOWN_S:
                time.sleep(POLL_INTERVAL)
                return False
            if self.start_attempts >= MAX_START_ATTEMPTS:
                self._end("no_start", f"Clicked PLAY GAME {self.start_attempts}x with no game "
                                      f"starting — giving up.")
            self.anchor = btn   # band is at a fixed offset from here (#60)
            self.start_attempts += 1
            self.last_start_click = time.time()
            self.recent_fly_y.clear()
            print(f"PLAY GAME at ({btn[0]},{btn[1]}) — starting game "
                  f"(attempt {self.start_attempts}/{MAX_START_ATTEMPTS})")
            click(win[0] + btn[0], win[1] + btn[1])
            return False
        # No prompt on screen: the minigame is loading or has started.
        # Confirm only once a fly is present AND its y has moved enough —
        # a real fly bobs/free-falls; a leftover static blob (or a one-
        # frame button-match dropout at the prompt) does not.
        if fly is not None:
            self.recent_fly_y.append(fly[1])
            # Arrest the spawn free-fall while confirmation accrues, so the
            # avatar doesn't sink to the floor before control is handed off.
            if (startup_flap_due(fly[1], play["height"], self.start_attempts > 0)
                    and self.policy.can_click(time.time())):
                _click_play_area(win, play)
                self.policy.clicked(time.time())
        if fly is None or not fly_started_moving(self.recent_fly_y):
            time.sleep(POLL_INTERVAL)
            return False
        self.game_running = True
        self.last_fly_time = time.time()
        self.last_motion_time = time.time()
        print(f"Game started — fly moving at {fly}. Playing.")
        return True

    def _play_frame(self, win, play, frame, fly) -> None:
        """One poll of a confirmed game with the fly in sight."""
        fly_x, fly_y = fly
        now = self.last_fly_time = time.time()
        fly_vy = self._track_motion(fly_y, now)

        # The hoop is only detected on ~60% of frames, so on the gaps HOLD the
        # last known hoop centre rather than snapping to a fixed mid-height
        # (which sits below the hoop band and pulls the avatar off it).
        gap = find_next_gap(frame, fly)
        gap_center = None
        if gap is not None:
            gap_center = self.last_gap_center = (gap[0] + gap[1]) // 2
        target_y = self._target_y(play["height"])

        flap, where, is_launch = self.policy.decide(
            now, fly_x, fly_y, fly_vy, gap, target_y, play["height"])
        fired = flap and self.policy.can_click(now)
        if fired:
            # Fire immediately on the decision (the fly is still falling) —
            # the hoops/darts click-timing rule; bookkeeping runs after.
            clicked_at = datetime.now().isoformat(timespec="milliseconds")
            _click_play_area(win, play)
            self.policy.clicked(time.time(), is_launch)
            self.n_flaps += 1
            print(f"fly y={fly_y} vy={fly_vy} target={target_y} {where} — flap #{self.n_flaps}")
            self._log_flap(win, clicked_at, fly, fly_vy, gap, gap_center, where)
            random_delay(5, 20)

        # Everything below is bookkeeping: it runs AFTER any flap, so it never
        # sits between a flap decision and its click.
        if self.trace_writer is not None:
            # `where` is the branch that WOULD fire; `fired` flags
            # whether a click actually went out (vs rate-limited).
            self.trace_writer.writerow([
                round(now - self.trace_t0, 4), fly_x, fly_y, fly_vy,
                *(gap or (None,) * 4), gap_center,
                target_y, int(fired), where,
            ])
        if now - self.last_score_sample >= SCORE_SAMPLE_INTERVAL:
            self.last_score_sample = now
            self._sample_score(win)
        if self.frames_dir is not None and now - self.last_frame_save >= FRAME_SAVE_INTERVAL:
            # play_ is the exact detector input (find_fly / find_next_gap);
            # full_ is the whole window for scene context (where the real
            # rings are, the HUD).
            self.last_frame_save = now
            save_frame(self.frames_dir / f"play_{self.frame_idx:04d}.png", frame)
            save_frame(self.frames_dir / f"full_{self.frame_idx:04d}.png", grab_region(*win))
            self.frame_idx += 1

    def _track_motion(self, fly_y: int, now: float) -> int | None:
        """Fly vertical velocity at this frame, px/SECOND (+ = descending).
        Ends the attempt when the sprite has stopped moving."""
        # Wall-clock dt keeps it cadence-invariant (the darts vy lesson); a
        # stale prior frame from a detection dropout yields None rather than
        # a bogus slow reading. Updated every detected frame for continuity.
        fly_vy = None
        if self.prev_fly is not None:
            dt = now - self.prev_fly[1]
            if 0 < dt <= 0.2:
                fly_vy = int(round((fly_y - self.prev_fly[0]) / dt))
        self.prev_fly = (fly_y, now)

        # Motionless-sprite game over: a live avatar never holds still, so a
        # sustained ~0 velocity means the attempt ended and find_fly is stuck
        # on a static blob. (fly_vy None = a detection-gap frame; don't let it
        # count as either motion or stillness.)
        if fly_vy is not None and abs(fly_vy) > FREEZE_VY_THRESHOLD:
            self.last_motion_time = now
        elif fly_vy is not None and now - self.last_motion_time > STATIC_GAMEOVER_S:
            self._end("game_over", f"Sprite motionless {STATIC_GAMEOVER_S:.0f}s — attempt over.")
        return fly_vy

    def _target_y(self, play_height: int) -> int:
        if self.last_gap_center is None:
            return int(play_height * DEFAULT_HOVER_FRAC)
        # Model path hovers the bob's APEX on the hole centre (so the
        # avatar is phase-ready for apex-threading and never sinks); the
        # hand-tuned path triggers FLAP_CENTER_DROP_PX below the centre so
        # the bob centres on the opening.
        if self.policy.dyn is not None:
            return hover_target_y(self.last_gap_center, self.policy.dyn)
        return self.last_gap_center + FLAP_CENTER_DROP_PX

    def _sample_score(self, win) -> None:
        """Tracks the running max as the run's final_score (the score only
        climbs, so max == score at death; max guards against a misread-low on
        the final frame)."""
        pts = _read_score(self.anchor, *win)
        if pts is not None:
            self.last_score = pts
            if self.final_score is None or pts > self.final_score:
                self.final_score = pts

    def _log_flap(self, win, clicked_at, fly, fly_vy, gap, gap_center, where) -> None:
        gap_top, gap_bottom, gap_left_x, gap_right_x = gap or (None,) * 4
        log_flap(
            self.db,
            session_started=self.session_started,
            attempt_idx=1,
            flap_idx=self.n_flaps,
            clicked_at=clicked_at,
            fly_x=fly[0],
            fly_y=fly[1],
            fly_vy=fly_vy,
            gap_top=gap_top,
            gap_bottom=gap_bottom,
            gap_left_x=gap_left_x,
            gap_right_x=gap_right_x,
            gap_center=gap_center,
            gap_height=(gap_bottom - gap_top) if gap is not None else None,
            fly_offset_below_gap=(fly[1] - gap_bottom) if gap is not None else None,
            gap_lower_margin=FLAP_MARGIN,
            window_w=win[2],
            window_h=win[3],
            score=self.last_score,
            where=where,
            code_commit=self.code_commit,
            source="bot",
        )


def _click_play_area(win, play) -> None:
    """The game takes a click anywhere in the play area as a flap."""
    click(win[0] + play["left"] + play["width"] // 2,
          win[1] + play["top"] + play["height"] // 2)


if __name__ == "__main__":
    run()
