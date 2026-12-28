"""Mining minigame bot.

Loop: detect cart + next obstacle, then per frame either JUMP (grounded
click — clear an approaching pit, or get airborne ahead of an ore) or SLAM
(airborne click — drop onto ore to score; the rebound is a free jump that
chains into the next slam). Trigger windows are distances tuned at a
reference scroll speed and scaled live by a ScrollVelocity estimate, since
the track accelerates within a run (see policy.py).

Every click is logged to assets/mining.db with the detector state at
fire time. After OUTCOME_DELAY_S the outcome (survived/died/unknown) is
back-filled. Query the DB to find the distance windows that actually
work: see jump_log.survival_rate_by_distance.

`mining --watch` runs an observe-only mode (no Play-Game click, no
auto-jump) that logs human clicks + captures PTS digit crops — the
data-collection vehicle for tuning the policy and bootstrapping the OCR.
See docs/mining_plan.md for the full plan (mechanic, phases, #5/#6).

Run flow:
    1. User opens the mining minigame so the "Play Game" prompt is visible
    2. uv run mining
    3. Bot clicks Play Game (requires start_button region — pick via
       mining-pick-start-button beforehand)
    4. Bot enters the detection loop. When find_next_terrain reports a pit
       with distance in [JUMP_TRIGGER_MIN, JUMP_TRIGGER_MAX], it clicks
       once at the cart's position to jump.
    5. Loop continues until the minigame ends (plank goes off-screen) or
       the user slam-corners the mouse.
"""
import argparse
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pynput

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from common.capture import grab_region
from common.input import check_failsafe, click as bot_click
from common.options import env_flag
from common.regions import get_region
from common.session_log import session_log
from common.git_info import current_code_commit
from common.auto_commit import commit_file_if_changed
from common.window import get_bounds, WindowNotFoundError
from minigames.mining.detector import (
    find_cart_detailed, find_terrain_ahead, find_play_button,
    read_score_from_crop, score_crop, plank_dark_fraction,
    _find_plank_top_y, _find_plank_x_range,
    PLANK_X0_FRAC, PLANK_X1_FRAC, PLANK_Y_FRAC_MIN, PLANK_Y_FRAC_MAX,
)
from minigames.mining.jump_log import open_db, log_jump, log_run, set_outcome
from minigames.mining.digit_capture import DigitCapturer
from minigames.mining.policy import (
    GroundedBaseline, PlankLock, ScrollVelocity, should_jump, should_slam,
    should_steer_slam, is_cart_airborne, scale_window, scale_slam_dist,
    pit_fire_ceiling, ore_fire_pick,
    SCROLL_V_REF_PIT, SCROLL_V_REF_ORE, STEER_SLAM_MIN, STEER_SLAM_MAX,
)

_HERE = Path(__file__).parent
LOGS_DIR = _HERE / "assets" / "logs"
MINING_DB = _HERE / "assets" / "mining.db"

WINDOW_TITLE = "Legends Of Idleon"
# Detection (~35-40ms/frame after the loop-speed fix) now paces the loop,
# so keep the explicit sleep small — a big sleep would throw away the FPS
# the tracking optimization bought. A tiny yield keeps CPU sane and lets
# the human-click listener thread run.
POLL_INTERVAL = 0.005

# Click policy. Trigger when a pit's leading edge is within this distance
# (px) of the cart. The bot fires on the first frame the pit enters the
# window, i.e. at ~JUMP_TRIGGER_MAX.
#
# ALL trigger constants below are distances AT THEIR REFERENCE SPEED
# (policy.SCROLL_V_REF_PIT / _ORE) and are scaled by the live
# ScrollVelocity estimate each frame — the track accelerates within a run,
# so a fixed px window drifts off the time bounds it encodes (#53).
#
# Retuned 2026-06-16 (#5) from the first-pit death trace
# (session_20260616_131320), worked through in ABSOLUTE time. Once the cart
# launches its airborne window is fixed: launch ~delta=0.23s after the
# click, airborne A~0.88s. The gap reaches the cart at a fixed world-time no
# matter when we jump; firing only shifts the window. To land on solid
# ground the window [launch, land] must CONTAIN the gap passage [near, far].
# With scroll v~79 px/s that pins two bounds on the fire distance D:
#   (1) airborne before the gap arrives:  D >= delta*v       ~= 18
#   (2) gap clears before landing:        D + W <= v*(delta+A) ~= 88   (W = gap width)
# The old [30,50] fired at ~49: D+W = 49+52 = 101 > 88, so the cart landed
# ~13px into the far edge and died (confirmed in the trace). The fix is to
# fire LATER (smaller D) — NOT earlier as an earlier note speculated; firing
# earlier worsens bound (2). [20,30] fires at ~30, inside the point-model
# feasible band [18, 88-W].
#
# The collision-model question above is SETTLED (2026-07-06, #105
# analysis): pit collision is CENTER-based. Run 22's jump #1 landed with
# its rear 12px over the jumped pit (center 6px clear of the far edge) and
# survived; every captured death has the center inside a pit (by 1px on
# run 22's jump #4, 5px on run 19, 16px on the 14:40 death, fully inside
# on run 21). The full-footprint branch is falsified.
#
# MIN lowered 18 -> 5 accordingly: bound (1) is really "airborne before
# the pit reaches the CENTER", d >= delta*v - half_cart(18) ~= 3-6px at
# live speeds — the old edge-based floor declared landed-short gauntlet
# states (pit at ~10px after an arc, runs 20/22) unactionable when an
# immediate jump escapes them. The detector floors dist at
# SCAN_BUFFER_PX(10) anyway, so 5 effectively means "any visible pit
# below the top fires". The normal approach still fires at the window
# TOP; the bottom only gates rescues. Caveat: frozen death screens hold a
# static dist~10 pit reading, so a post-death click may fire and log a
# garbage-context row (like rows 56-57) — identifiable as the last
# click(s) before a run end.
JUMP_TRIGGER_MIN = 5
JUMP_TRIGGER_MAX = 30

# The rescue floor above is pit-specific: ORE kills by SIDE CONTACT with
# the cart's front (the 15:00 run-18 death — ore mashed into the grounded
# cart's bumper), so an ore jump still needs the cart airborne before the
# ore reaches its front edge: the old delta*v floor. The ore pit-window
# fallback (rebound-shadowed ore, run 18) is clamped to this.
ORE_FALLBACK_MIN = 18

# After a jump click, ignore further triggers for this long so we don't
# spam clicks while the same pit is still in the trigger window.
JUMP_COOLDOWN_S = 0.6

# Ore jump-slam (#5 / Phase D) — see policy.should_jump/should_slam and the
# detector ORE_* block. Tuned from the scoring run botrun_20260616_135951:
# the human jumped at ore_dist~69 and slammed ~0.75s later at ore_dist~10.
# Jump for ore in a FARTHER window than pits (so the cart is airborne by the
# time the ore scrolls under it), then SLAM when the ore reaches the cart's
# leading edge. EXPERIMENTAL — detection validated offline on that run; the
# slam timing is a first cut (n=2) the next run's kind='ore'/action='slam'
# rows will refine.
ORE_JUMP_TRIGGER_MIN = 40
ORE_JUMP_TRIGGER_MAX = 70
# Slam when the airborne cart is nearly OVER the ore. The first auto run
# (botrun_20260616_152324) slammed at ore_dist=17 and died — the cart came
# down in front of the ore and the ore hit its side. The scoring run's
# SUCCESSFUL human slams were at ore_dist <=10 (the crash was at 13), so the
# slam must fire later, when the ore is at the cart's leading edge. find_next_
# terrain reports ore no nearer than SCAN_BUFFER_PX(=10), so 11 fires it in
# the ~10-11 success zone. (If it now misses the slam — never fires, runs in
# grounded — the window is too tight and SCAN_BUFFER must drop so the ore is
# seen closer.)
ORE_SLAM_MAX_DIST = 11     # airborne + nearest ore within this px => slam now
SLAM_COOLDOWN_S = 0.5      # one slam per airborne arc

# How long after a jump click before we measure the outcome.
OUTCOME_DELAY_S = 1.8

# At settle time, a currently-undetected cart only counts as dead once it
# has been unseen this long. Transient mid-arc detection gaps of one to a
# few frames (0.04-0.4s at the low-FPS stretches) are routine — row 59
# (2026-07-06 15:07) settled 'died' on such a gap while the cart was alive
# mid-rebound and the very next action's outcome measured 'survived'. An
# ambiguous settle stays pending and re-checks next frame, so it resolves
# within ~this much extra latency either way.
CART_GONE_CONFIRM_S = 0.6

# How long the bot keeps running after losing sight of the plank before
# giving up — covers brief transitions in/out of the minigame UI.
PLANK_LOST_TIMEOUT_S = 8.0

# Consecutive cart-miss frames before the column-search prior is dropped to
# allow a fresh full-frame re-acquisition. Below this, a transient miss keeps
# the prior anchored at the cart's fixed x (so a momentary undetected pose
# can't trigger a full search that adopts an off-plank false match). ~20
# frames is ~0.8s at the live FPS — by then the cart is genuinely gone (run
# ending) or a bad initial lock should self-heal.
CART_REACQUIRE_MISSES = 20

# Print a one-line telemetry every TELEMETRY_INTERVAL_S so we can see
# what the detector is reporting even when no jump fires.
TELEMETRY_INTERVAL_S = 0.5

# Where to dump the last-seen frame + a debug overlay if the bot exits
# without ever finding the plank — helps diagnose detection failures
# in new environments.
DIAG_DIR = _HERE / "assets" / "diagnostics"


@dataclass
class Scene:
    """What one frame showed."""
    frame: np.ndarray
    win: tuple[int, int, int, int]
    now: float
    plank_y: int | None
    plank_range: tuple[int, int] | None
    cart: tuple[int, int] | None
    cart_pose: str | None
    terrain_ahead: list[dict]    # nearest obstacle first
    grounded_y: int | None
    landing_solid: bool | None
    scroll_v: float | None
    score: int | None            # last PTS read before this frame

    @property
    def terrain(self) -> dict | None:
        return self.terrain_ahead[0] if self.terrain_ahead else None

    @property
    def next2(self) -> dict | None:
        return self.terrain_ahead[1] if len(self.terrain_ahead) > 1 else None


def _jump_windows(terrain_ahead: list[dict], scroll_v: float | None) -> dict[str, int]:
    """This frame's jump windows at the live scroll speed, as should_jump arguments."""
    trig_min, trig_max = scale_window(
        JUMP_TRIGGER_MIN, JUMP_TRIGGER_MAX, scroll_v, SCROLL_V_REF_PIT)
    ore_trig_min, ore_trig_max = scale_window(
        ORE_JUMP_TRIGGER_MIN, ORE_JUMP_TRIGGER_MAX, scroll_v, SCROLL_V_REF_ORE)
    ore_fb_min, _ = scale_window(
        ORE_FALLBACK_MIN, ORE_FALLBACK_MIN, scroll_v, SCROLL_V_REF_PIT)
    kind = terrain_ahead[0]["kind"] if terrain_ahead else None
    # Landing-targeted ceiling for pits (#105): with live v and the
    # pit's measured width, aim the landing center ~CLEAR_TARGET past
    # the far edge instead of firing at the proportional window edge.
    # With a second obstacle in view (lookahead), the clear target
    # shrinks so tight gaps are entered at their near edge, keeping
    # the next obstacle out of the forced-rescue zone. Falls back to
    # the scaled top while the estimator warms up.
    if kind == "pit":
        pit, *beyond = terrain_ahead
        gap_to_next = beyond[0]["x"] - (pit["x"] + pit["width"]) if beyond else None
        ceiling = pit_fire_ceiling(scroll_v, pit["width"], gap_to_next=gap_to_next)
        if ceiling is not None:
            trig_max = ceiling
    # Ore-jump fire placement (#107): choose WHERE in the ore window to
    # fire so the slam-rebound's predicted touchdown clears the
    # downstream obstacles (runs 27/28 died on rebound landings pinned
    # onto sub-floor obstacles). Coarse (T_REB +-0.2s) — a repellent
    # from predicted dead zones, replacing the arbitrary window-entry
    # fire. No downstream / unwarmed v keeps the default.
    elif kind == "ore":
        pick = ore_fire_pick(scroll_v, terrain_ahead[1:4],
                             ore_trig_min, ore_trig_max, ore_fb_min)
        if pick is not None:
            ore_trig_max = pick
    return dict(trig_min=trig_min, trig_max=trig_max, ore_trig_min=ore_trig_min,
                ore_trig_max=ore_trig_max, ore_fallback_min=ore_fb_min)


@dataclass
class MiningRun:
    """One run of the bot: the state its steps share, and the steps."""
    conn: sqlite3.Connection
    watch: bool
    session_started: str
    code_commit: str | None
    capturer: DigitCapturer
    attempt_idx: int = 1
    jump_idx: int = 0
    pending: list[dict] = field(default_factory=list)   # logged jumps awaiting an outcome
    pending_lock: threading.Lock = field(default_factory=threading.Lock)  # the listener thread uses pending and conn too
    listener: pynput.mouse.Listener | None = None
    # Latest detector state, read by the human-click listener thread when a
    # click happens.
    seen: Scene | None = None
    start_time: float = field(default_factory=time.time)
    frame_i: int = 0
    last_click_time: float = 0.0
    last_slam_time: float = 0.0
    last_cart_seen_at: float | None = None  # wall-clock of the last frame with a cart fix
    last_plank_seen: float = field(default_factory=time.time)
    last_telemetry_at: float = 0.0
    last_loop_at: float = 0.0  # for live FPS in telemetry
    plank_ever_seen: bool = False
    last_score: int | None = None  # most recent in-play PTS read (#6)
    # Last cart detection, fed back as `prior` so find_cart_detailed tracks
    # the cart in a narrow column instead of full-frame searching (issue #1:
    # cart x is fixed). None when the cart is lost → next detection is a
    # clean full search.
    cart_track: dict | None = None
    cart_misses: int = 0  # consecutive frames with no cart detection (re-acquire gate)
    # Rolling estimate of the cart's grounded (resting) y, so the fire
    # predicate can suppress a click while the cart is airborne — an airborne
    # click is a SLAM, which drives the cart down into an approaching pit
    # (the spaced-obstacle death). See minigames/mining/policy.py.
    grounded: GroundedBaseline = field(default_factory=GroundedBaseline)
    # Per-run plank-row lock (#103): the plank's y is fixed per run, but two
    # rival tan rows flap the per-frame argmax and fragment the pit scan at
    # the false row. Locks after 8 stable baseline-anchored frames; the
    # locked row constrains _find_plank_top_y to +-PLANK_LOCK_DY.
    plank_lock: PlankLock = field(default_factory=PlankLock)
    # Live scroll-speed estimate (px/s). The trigger constants above are
    # distances tuned at a reference speed, but the track ACCELERATES within
    # a run (~82 -> ~117 px/s over the scoring run) — the windows are scaled
    # by v/v_ref each frame so their time behaviour holds through the ramp.
    scroll: ScrollVelocity = field(default_factory=ScrollVelocity)

    def look(self, win) -> Scene:
        """Grab the window and detect everything the rest of the tick uses."""
        frame = cv2.cvtColor(grab_region(*win), cv2.COLOR_BGRA2BGR)
        self.frame_i += 1

        # --- Detection: ONE plank/cart/terrain pass per frame, reused
        # everywhere below. find_cart_detailed tracks the cart in a narrow
        # column via the prior, and passing plank_y + cart_right into
        # find_next_terrain skips the redundant full cart search it used to
        # do. This took the loop from ~2 FPS to ~25-30 FPS (validated on
        # trace_20260515) — the resolution #5's click policy needs.
        # Anchor the plank search to the cart's grounded y (from prior frames'
        # baseline) so a competing tan band — e.g. an overworld floor when the
        # minigame is opened in a different world room — can't outscore the
        # real plank in the global window (it picked y=297 over the true 190
        # on botrun_20260615_031952, breaking terrain + score). None until the
        # baseline warms up, falling back to the global brightest-band scan.
        plank_y = _find_plank_top_y(frame, near_y=self.grounded.baseline(),
                                    lock_y=self.plank_lock.locked_y)
        cart_det = self._find_cart(frame, plank_y)
        cart = cart_det["center"] if cart_det else None
        now = time.time()
        if cart is not None:
            self.last_cart_seen_at = now
        plank_range = _find_plank_x_range(frame, plank_y) if plank_y else None
        terrain_ahead = (find_terrain_ahead(frame, cart, plank_y=plank_y,
                                            cart_right=cart[0] + cart_det["half_width"],
                                            plank_range=plank_range)
                         if cart is not None else [])
        # Track the cart's resting y for the airborne guard (updated before
        # the fire decision so it reflects this frame).
        self.grounded.update(cart[1] if cart is not None else None)
        grounded_y = self.grounded.baseline()
        self.plank_lock.update(plank_y, grounded_y is not None)
        landing_solid = self._landing_solid(frame, plank_y, cart_det)
        # Live scroll speed -> scale the trigger windows for this frame.
        # Pure arithmetic (no IO), so it doesn't violate fire-first; it has
        # to precede the decision because the decision consumes the windows.
        self.scroll.update(terrain_ahead[0] if terrain_ahead else None, plank_y, now)
        return Scene(frame, win, now, plank_y, plank_range, cart,
                     cart_det["template"] if cart_det else None, terrain_ahead,
                     grounded_y, landing_solid, self.scroll.velocity(), self.last_score)

    def _find_cart(self, frame, plank_y) -> dict | None:
        cart_det = find_cart_detailed(frame, plank_y=plank_y, prior=self.cart_track)
        # Anchor the column-search prior at the cart's fixed x: keep the last
        # good detection as the prior on a transient miss instead of resetting
        # to None (which would full-frame search and risk adopting an
        # off-plank false match — the x=631 cave/chain lock seen
        # 2026-06-15). Re-acquire from scratch only after a long miss run
        # (cart genuinely gone / a bad initial lock self-heals).
        if cart_det is not None:
            self.cart_track = cart_det
            self.cart_misses = 0
        else:
            self.cart_misses += 1
            if self.cart_misses >= CART_REACQUIRE_MISSES:
                self.cart_track = None
        return cart_det

    def _landing_solid(self, frame, plank_y, cart_det) -> bool | None:
        # Landing-solidity check for the steering slam: is the plank
        # directly under the cart's footprint wood, not pit? Only
        # trustworthy under a plank lock — the flap row fragments pits and
        # reads them mostly solid (#103) — so it stays None (=> no steer)
        # until the lock is held. Tiny numpy op on a ~6x40 crop; pre-click
        # per the fire-first rule since the decision consumes it.
        if self.plank_lock.locked_y is None or plank_y is None or cart_det is None:
            return None
        x, hw = cart_det["center"][0], cart_det["half_width"]
        frac = plank_dark_fraction(frame, plank_y, x - hw, x + hw)
        return None if frac is None else frac < 0.3

    def fire(self, s: Scene) -> str | None:
        """Click if this frame calls for it. Returns 'jump', 'slam' or None."""
        if self.watch or s.cart is None:
            return None
        action = self._decide(s)
        if action is None:
            return None
        bot_click(s.win[0] + s.cart[0], s.win[1] + s.cart[1])
        if action == "jump":
            self.last_click_time = s.now
        else:
            self.last_slam_time = s.now
        return action

    def _decide(self, s: Scene) -> str | None:
        if should_jump(
                cart=s.cart, plank_y=s.plank_y, terrain=s.terrain, now=s.now,
                last_click_time=self.last_click_time,
                grounded_baseline_y=s.grounded_y,
                cooldown_s=JUMP_COOLDOWN_S,
                **_jump_windows(s.terrain_ahead, s.scroll_v)):
            return "jump"
        # Second click mid-arc = slam down onto the ore (score). Fired
        # immediately like the jump; the airborne guard in should_jump
        # ensures this branch only runs while airborne.
        if should_slam(
                cart=s.cart, terrain=s.terrain, now=s.now,
                last_slam_time=self.last_slam_time,
                grounded_baseline_y=s.grounded_y,
                slam_cooldown_s=SLAM_COOLDOWN_S,
                slam_max_dist=scale_slam_dist(
                    ORE_SLAM_MAX_DIST, s.scroll_v, SCROLL_V_REF_ORE)):
            return "slam"
        # Steering slam (#104): a pit is incoming while airborne and
        # the natural landing would meet it — slam onto bare plank
        # (safe, user-verified) to land short and re-arm the grounded
        # jump. Logged as action='slam' with next_kind='pit', which
        # distinguishes it from scoring slams (next_kind='ore').
        steer_min, steer_max = scale_window(
            STEER_SLAM_MIN, STEER_SLAM_MAX, s.scroll_v, SCROLL_V_REF_PIT)
        if should_steer_slam(
                cart=s.cart, terrain=s.terrain, now=s.now,
                last_slam_time=self.last_slam_time,
                grounded_baseline_y=s.grounded_y,
                slam_cooldown_s=SLAM_COOLDOWN_S,
                steer_min=steer_min, steer_max=steer_max,
                landing_solid=s.landing_solid,
                rebound_arc=self.last_slam_time > self.last_click_time):
            return "slam"
        return None

    def settle(self, s: Scene) -> None:
        # Settle any pending-outcome jumps whose measurement window expired.
        with self.pending_lock:
            self.pending = _settle_outcomes(self.conn, self.pending, s.now,
                                            s.cart, self.last_cart_seen_at)

    def _log_click(self, s: Scene, source: str, action: str) -> int:
        """Log one click with the detector state behind it; returns its row id."""
        self.jump_idx += 1
        terrain, next2 = s.terrain or {}, s.next2 or {}
        cart_x, cart_y = s.cart or (None, None)
        plank_x_left, plank_x_right = s.plank_range or (None, None)
        return log_jump(
            self.conn,
            session_started=self.session_started,
            attempt_idx=self.attempt_idx,
            jump_idx=self.jump_idx,
            clicked_at=datetime.now().isoformat(timespec="milliseconds"),
            cart_x=cart_x,
            cart_y=cart_y,
            next_kind=terrain.get("kind"),
            next_x=terrain.get("x"),
            next_distance_px=terrain.get("distance_px"),
            next_width_px=terrain.get("width"),
            next2_kind=next2.get("kind"),
            next2_x=next2.get("x"),
            next2_width_px=next2.get("width"),
            scroll_v_px_s=s.scroll_v,
            plank_y=s.plank_y,
            plank_x_left=plank_x_left,
            plank_x_right=plank_x_right,
            window_w=s.win[2],
            window_h=s.win[3],
            code_commit=self.code_commit,
            source=source,
            action=action,
            cart_height_above_plank=(None if s.plank_y is None or s.cart is None
                                     else s.plank_y - s.cart[1]),
            cart_pose=s.cart_pose,
            score_at_click=s.score,
        )

    def log_fired(self, s: Scene, action: str) -> None:
        row_id = self._log_click(s, "bot", action)
        print(f"{action.upper()} #{self.jump_idx} "
              f"kind={s.terrain['kind']} "
              f"dist={s.terrain['distance_px']} "
              f"cart=({s.cart[0]},{s.cart[1]}) row={row_id}")
        with self.pending_lock:
            self.pending.append({"row_id": row_id, "click_time": s.now})

    def start_click_listener(self) -> None:
        """Start a pynput listener that logs every left-click inside the game
        window to mining.db with source='human'. _end_run stops it.

        Each human click reads the most recent detector state (captured in
        the main loop) so we get cart position + nearest terrain + plank
        context at click time. Outcome is back-filled the same way bot
        clicks are."""

        def on_click(screen_x: int, screen_y: int, button, pressed: bool) -> None:
            if not pressed or button != pynput.mouse.Button.left:
                return
            s = self.seen
            if s is None:
                return
            wl, wt, ww, wh = s.win
            if not (wl <= screen_x <= wl + ww and wt <= screen_y <= wt + wh):
                return
            # The insert is under the lock too: settle() writes to the same
            # connection, and overlapping writes from two threads raise.
            with self.pending_lock:
                row_id = self._log_click(s, "human", "jump")
                # No cart in view: a Play Game press or a click after the
                # death, not a jump, so its outcome stays NULL.
                if s.cart is not None:
                    self.pending.append({"row_id": row_id, "click_time": time.time()})
            print(f"  HUMAN click logged: row={row_id} "
                  f"at ({screen_x - wl},{screen_y - wt}) "
                  f"next={s.terrain}")

        self.listener = pynput.mouse.Listener(on_click=on_click)
        self.listener.start()

    def read_score(self, s: Scene) -> None:
        # Read the live PTS score while the plank is up (the readout sits
        # just below it), and feed the same crop to the digit-template
        # capturer (#6). Tracked so the final value can be logged at
        # run-end — the readout vanishes once the Play Game prompt returns.
        crop = score_crop(s.frame, s.plank_y, s.plank_range)
        if crop is None:
            return
        if self.capturer.maybe_save(crop, frame_idx=self.frame_i,
                                    t_rel=s.now - self.start_time):
            print(f"  [digit-capture] new PTS crop #{self.capturer.count} saved")
        score = read_score_from_crop(crop)
        if score is not None:
            self.last_score = score

    def print_telemetry(self, s: Scene) -> None:
        # Periodic telemetry — see what the detector reports (incl. live FPS,
        # so the loop-speed fix is verifiable at the game).
        if s.now - self.last_telemetry_at >= TELEMETRY_INTERVAL_S:
            self.last_telemetry_at = s.now
            fps = (1.0 / (s.now - self.last_loop_at)) if self.last_loop_at else 0.0
            v_str = f"{s.scroll_v:.0f}" if s.scroll_v is not None else "warmup"
            print(f"  [t+{s.now - self.last_plank_seen:5.2f}] "
                  f"plank_y={s.plank_y} cart={s.cart} pts={self.last_score} "
                  f"next={s.terrain} v={v_str} (~{fps:.0f}fps)")
        self.last_loop_at = s.now

        # While a fired jump's outcome is pending, log the cart's arc every
        # frame (height above the plank + pit distance) so the jump-arc and
        # clearance timing can be measured at the LIVE resolution — that's
        # what pins down JUMP_TRIGGER_MIN/MAX (#5). Only active in auto mode
        # in the ~1.8s after a bot jump.
        if not self.watch and self.pending:
            h = (s.plank_y - s.cart[1]) if (s.plank_y is not None and s.cart is not None) else None
            pd = s.terrain["distance_px"] if (s.terrain and s.terrain["kind"] == "pit") else None
            air = is_cart_airborne(s.cart[1] if s.cart else None, s.grounded_y)
            print(f"  [traj] dt=+{s.now - self.last_click_time:4.2f} height={h} "
                  f"pit_dist={pd} airborne={air} base={s.grounded_y}")

    def run_over(self, s: Scene) -> bool:
        """No cart this frame: end the run if the prompt is back or the plank stays lost."""
        # Run-end detection (#6): once the cart is gone, the run is
        # ending. The positive signal is the "Play Game" prompt
        # returning — faster and cleaner than waiting out the
        # plank-lost timeout. (Validated against trace_20260515: the
        # button reappears ~frame 56, vs an 8s timeout.)
        if self.plank_ever_seen and find_play_button(s.frame) is not None:
            print(f"Run ended — Play Game prompt returned "
                  f"(final PTS={self.last_score}). Exiting.")
            self._end_run("play_button")
            return True
        if self.watch and not self.plank_ever_seen:
            # Watch mode hasn't started yet — keep waiting for the user
            # to open and start the minigame; don't time out before play
            # begins (they need time to navigate + click Play themselves).
            self.last_plank_seen = time.time()
        elif time.time() - self.last_plank_seen > PLANK_LOST_TIMEOUT_S:
            print(f"Plank lost for >{PLANK_LOST_TIMEOUT_S}s — exiting.")
            if not self.plank_ever_seen:
                _dump_diagnostics(s.frame)
            self._end_run("plank_lost")
            return True
        return False

    def _end_run(self, end_reason: str) -> None:
        """Shared run-end teardown: settle pending jump outcomes, write the
        per-attempt runs row (skipped when play never started), print the
        session summary, flush the digit-capture manifest, and stop the
        watch-mode click listener."""
        with self.pending_lock:
            _settle_pending_on_death(self.conn, self.pending, time.time())
        if self.plank_ever_seen:
            log_run(self.conn, session_started=self.session_started,
                    attempt_idx=self.attempt_idx,
                    ended_at=datetime.now().isoformat(timespec="seconds"),
                    final_score=self.last_score, end_reason=end_reason,
                    code_commit=self.code_commit)
        _print_summary(self.conn, self.session_started, self.attempt_idx)
        _finalize_capture(self.capturer)
        if self.listener is not None:
            self.listener.stop()


def run():
    parser = argparse.ArgumentParser(description="Mining minigame bot")
    parser.add_argument(
        "--watch", action="store_true",
        help="Observation mode: the bot does NOT click Play Game or "
             "auto-jump. It runs the detector, logs every human click with "
             "the detector state at fire time, and captures PTS digit crops. "
             "Use for data collection so the untuned bot doesn't burn a "
             "scarce daily attempt.",
    )
    parser.add_argument(
        "--save-frames", action="store_true",
        help="Also write every frame to assets/captures/botrun_<stamp>/ "
             "(gitignored) for offline analysis — extracting a jump-pose "
             "cart template, render_overlay QA, diagnosing what killed a "
             "run. Adds a little disk I/O; placed after the click so it "
             "doesn't delay the fire. The launcher's 'Save frames' toggle "
             "sets MINING_SAVE_FRAMES instead.",
    )
    args = parser.parse_args()
    # The GUI launches with no CLI args, so also honour the env var its
    # 'Save frames' toggle sets (same pattern as catching/fishing).
    save_frames = args.save_frames or env_flag("MINING_SAVE_FRAMES")
    with session_log(LOGS_DIR) as log_path:
        print(f"Session log: {log_path}")
        # Own the DB connection here so it's closed in a finally even if
        # _run_inner raises (failsafe abort, detector error) — the handle is
        # released and writes flushed before the auto-commit touches the file.
        conn = open_db(MINING_DB)
        try:
            _run_inner(conn, watch=args.watch, save_frames=save_frames)
        finally:
            conn.close()
            # The DB is tracked so other machines get session data via
            # `git pull`. Rollback-journal mode keeps the on-disk file
            # consistent between transactions, so this is safe even on abort.
            commit_file_if_changed(
                _HERE.parent.parent,
                "minigames/mining/assets/mining.db",
                "chore(mining): refresh mining.db (auto)",
            )


def _run_inner(conn, watch: bool = False, save_frames: bool = False):
    mode = "WATCH (observe-only)" if watch else "AUTO (jump policy)"
    print(f"Mining bot starting — {mode} — tracking window {WINDOW_TITLE!r}.")
    print("Move mouse to any screen corner to abort.")
    time.sleep(2)

    try:
        win = get_bounds(WINDOW_TITLE)
    except WindowNotFoundError as e:
        print(e)
        return

    session_started = datetime.now().isoformat(timespec="seconds")
    code_commit = current_code_commit(_HERE.parent.parent)
    print(f"Mining DB: {MINING_DB} (session={session_started})")

    # Per-run digit-template capture (#6): save each distinct PTS crop so
    # digits 1-9 can be bootstrapped offline. See docs/mining_plan.md.
    capture_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    capturer = DigitCapturer(_HERE / "assets" / "digit_capture" / capture_stamp)

    # Optional full-frame capture (--save-frames) for offline analysis:
    # jump-pose template extraction, render_overlay QA, death diagnosis.
    frames_dir = None
    if save_frames:
        frames_dir = _HERE / "assets" / "captures" / f"botrun_{capture_stamp}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving frames to {frames_dir} (--save-frames)")

    if watch:
        print("Watch mode: the bot will NOT click Play Game or auto-jump. "
              "Open the minigame and play yourself — every click is logged "
              "with the detector state at fire time, and PTS digit crops are "
              "captured for the OCR bootstrap.")
    # Click Play Game button to start the attempt.
    elif not _click_start_button(win):
        return

    bot = MiningRun(conn, watch, session_started, code_commit, capturer)
    # The human-click listener only runs in watch mode. In auto mode the
    # bot's own pyautogui clicks trip the listener too, double-logging each
    # bot jump as a phantom source='human' row (seen in the 2026-06-15 run).
    # Auto runs log their jumps directly; human interventions aren't a case
    # we need there.
    if watch:
        bot.start_click_listener()

    while True:
        check_failsafe()
        try:
            win = get_bounds(WINDOW_TITLE)
        except WindowNotFoundError:
            time.sleep(0.5)
            continue
        s = bot.look(win)

        # --- FIRE FIRST: decide + click immediately after detection, before
        # any bookkeeping (state publish, settle, score read, digit capture,
        # telemetry). The sampled world state ages ~94 px/s, so a DB insert
        # or disk write between sample and click biases the jump late —
        # issue #5 / AGENTS.md "Click timing". Click position is decorative:
        # Idleon reads a click as a button press, not a pointer (AGENTS.md
        # "Idleon clicks are buttons"), so the cart coords are just a sane
        # in-play-area default. Bookkeeping for the fired jump happens below.
        action = bot.fire(s)

        # Save the raw frame (post-click so it never delays the fire) when
        # --save-frames is on. Named frame_NNNN.png so render_overlay can
        # consume the dir like a trace.
        if frames_dir is not None:
            cv2.imwrite(str(frames_dir / f"frame_{bot.frame_i:04d}.png"), s.frame)
        # Publish detector state for the human-click listener thread to
        # consume on its next click event.
        bot.seen = s
        bot.settle(s)
        # Log the fired bot jump now (after the click — bookkeeping never
        # delays the fire). plank_range was computed pre-click from the same
        # in-memory frame, so it's identical to a post-click recompute.
        if action is not None:
            bot.log_fired(s, action)
        bot.read_score(s)
        bot.print_telemetry(s)

        if s.cart is not None:
            bot.last_plank_seen = time.time()
            bot.plank_ever_seen = True
        elif bot.run_over(s):
            return
        time.sleep(POLL_INTERVAL)


def _settle_outcomes(conn, pending, now, cart, last_cart_seen_at=None,
                     gone_confirm_s=CART_GONE_CONFIRM_S):
    """Walk the pending-outcome list; for any past OUTCOME_DELAY_S since
    its click, write its outcome and drop it from the list. Return the
    new pending list.

    Outcome is just "is the cart still there a beat later?": detected →
    survived (it cleared the obstacle), gone-for-a-while → died (it fell
    in). A cart that is merely undetected THIS frame is ambiguous —
    transient mid-arc detection gaps are routine (row 59 settled 'died' on
    one while alive mid-rebound) — so an absent cart keeps the entry
    pending until the absence outlasts gone_confirm_s (measured from
    last_cart_seen_at). Once the cart is truly lost the attempt is over —
    it doesn't reappear mid-run. The old plank_y branch produced "unknown"
    because a death often leaves the plank briefly visible (seen
    2026-06-15: the fatal jump logged 'unknown'), which is useless for
    survival_rate_by_distance."""
    still_pending = []
    for p in pending:
        elapsed = now - p["click_time"]
        if elapsed < OUTCOME_DELAY_S:
            still_pending.append(p)
            continue
        if cart is not None:
            outcome = "survived"
        elif (last_cart_seen_at is None or
              now - last_cart_seen_at >= gone_confirm_s):
            outcome = "died"
        else:
            still_pending.append(p)  # ambiguous gap — re-check next frame
            continue
        set_outcome(conn, p["row_id"], outcome, int(elapsed * 1000))
        print(f"  OUTCOME row={p['row_id']}: {outcome} ({int(elapsed*1000)}ms)")
    return still_pending


def _settle_pending_on_death(conn, pending, now) -> None:
    """Force-settle every still-pending jump when the run ends. The most
    recent jump (last appended) is the fatal one; any earlier still-pending
    jumps survived — the cart was alive to make the later jump. Blanket-'died'
    would attribute one death to every distance bin those earlier jumps fired
    at, systematically depressing the survival rate of good trigger distances
    once a multi-jump policy overlaps several jumps in the settle window. With
    today's single-jump rhythm `pending` is usually one entry, so this reduces
    to 'died' — but it's correct ahead of the multi-jump policy."""
    for i, p in enumerate(pending):
        outcome = "died" if i == len(pending) - 1 else "survived"
        set_outcome(conn, p["row_id"], outcome, int((now - p["click_time"]) * 1000))


def _finalize_capture(capturer) -> None:
    """Write the digit-capture manifest and report where the crops landed.
    Crops are written to disk as they're seen (in maybe_save), so even a
    failsafe abort keeps them — this just records the manifest + summary."""
    path = capturer.flush()
    if path is not None:
        print(f"Digit capture: {capturer.count} distinct PTS crops -> "
              f"{path.parent} (label + bootstrap digits 1-9 offline; "
              f"see docs/mining_plan.md)")
    else:
        print("Digit capture: no readable PTS crops this run.")


def _print_summary(conn, session_started, attempt_idx):
    cur = conn.execute(
        '''
        SELECT outcome, COUNT(*) FROM jumps
        WHERE session_started = ? AND attempt_idx = ?
        GROUP BY outcome
        ''',
        (session_started, attempt_idx),
    )
    rows = cur.fetchall()
    if rows:
        summary = ", ".join(f"{o or 'pending'}={n}" for o, n in rows)
        print(f"Session summary (attempt {attempt_idx}): {summary}")


def _dump_diagnostics(frame) -> None:
    """When the bot exits without ever seeing the plank, dump the last
    frame + an annotated diagnostic image showing where the detector
    looked. Lets the user pull the saved PNG offline and see why
    detection failed."""
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = DIAG_DIR / f"no_plank_{stamp}_raw.png"
    annot_path = DIAG_DIR / f"no_plank_{stamp}_annotated.png"
    cv2.imwrite(str(raw_path), frame)
    annot = frame.copy()
    win_h, win_w = frame.shape[:2]
    y0 = int(PLANK_Y_FRAC_MIN * win_h)
    y1 = int(PLANK_Y_FRAC_MAX * win_h)
    x0 = int(PLANK_X0_FRAC * win_w)
    x1 = int(PLANK_X1_FRAC * win_w)
    cv2.rectangle(annot, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.putText(annot, f"plank search region ({win_w}x{win_h})",
                (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1)
    cv2.imwrite(str(annot_path), annot)
    print(f"Diagnostic: {raw_path.name} + {annot_path.name} "
          f"(check minigames/mining/assets/diagnostics/)")


def locate_start_button(win) -> tuple[int, int, dict | None] | None:
    """Find the Play Game button. Preferred path: template-match it
    visually so the bot survives window/environment changes. Fallback:
    a saved regions.json rectangle for legacy setups. Returns its
    window-relative centre and the rectangle used (None on a template
    match), or None when neither path finds it."""
    frame = cv2.cvtColor(grab_region(*win), cv2.COLOR_BGRA2BGR)
    rel = find_play_button(frame)
    if rel is not None:
        return rel[0], rel[1], None
    rect = get_region(_HERE, "start_button", win[2], win[3])
    if rect is None:
        return None
    return rect["left"] + rect["width"] // 2, rect["top"] + rect["height"] // 2, rect


def _click_start_button(win) -> bool:
    """Click the Play Game button; False when it can't be found."""
    found = locate_start_button(win)
    if found is None:
        print("Play Game not template-matched and no 'start_button' region "
              "saved. Either bring the prompt on-screen, or run "
              "mining-pick-start-button to save a fallback region.")
        return False
    x, y, rect = found
    cx, cy = win[0] + x, win[1] + y
    if rect is None:
        print(f"Play Game (template-matched): window-rel ({x},{y}) "
              f"-> screen ({cx},{cy})")
    else:
        print(f"Play Game (region fallback): rect ({rect['left']},"
              f"{rect['top']}) {rect['width']}x{rect['height']} "
              f"-> screen ({cx},{cy})")
    bot_click(cx, cy, jitter=0)
    time.sleep(0.5)
    return True


if __name__ == "__main__":
    run()
