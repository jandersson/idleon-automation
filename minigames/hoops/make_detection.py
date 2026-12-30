"""Did the shot score? Make/miss verdicts for the hoops bot.

A miss costs a life, so the hearts settle it. Before the first make there are
none: then it is the score OCR cross-checked against the ball's flight, plus
the two signals that prove a shot logged as a miss actually went in (hoop
respawn, next pre-read).
"""
from common.score_diff import score_changed
from minigames.hoops.shot_log import CLEAN_MAKE_TOLERANCE, MAX_BACK_DRIFT_PX


# Bumped from 60 → 80 (2026-05-09) after a confirmed bank-shot make at
# hoop=(674,447) was rejected with ball_x_at_rim = 750 (76 px past
# hoop_x). Swishes land ~30–40 px from hoop_x, so 60 was tuned for the
# swish case; bank shots routinely come down 60–80 px off-center but
# still drop through. 80 matches CLEAN_MAKE_TOLERANCE in
# the hoops shot log — the in-bot check and the post-hoc clean-make
# classifier now use the same threshold. Closes #9.
TRAJECTORY_MAKE_TOLERANCE = 80  # px


def _believe_score(stats: dict, reading: int | None, most: int) -> bool:
    """Whether a score reading can be right: no higher than `most`, or in line
    with the reading before it, which was too high as well.

    The running score only goes up, and the physics aim takes the hoop's speed
    from it. One star beside the digits made 52 read as 527 (2026-12-30), and
    no shot could be planned for the rest of that game.
    """
    if reading is None:
        return False
    held, stats["high_read"] = stats.get("high_read"), reading if reading > most else None
    return reading <= most or (held is not None and held <= reading <= held + 2)


def _reanchor_session_score(
    stats: dict, prompt_visible_before: bool, score_before_int: int | None,
) -> int:
    """Correct stats["session_score"] from what was seen before the shot, and
    return it: the anchor this shot's increment is measured from."""
    if prompt_visible_before:
        # The "Make a shot to start" prompt is up — the game hasn't
        # started, so the score is definitionally 0 and any pre-shot OCR
        # read is noise. Trusting it poisons the anchor for the whole
        # game: observed 2026-06-09 20:13, a pre-read of 7 on a fresh
        # game made the real post-shot score of 1 look like increment
        # -6 on every later shot, so no make could ever be detected.
        stats["session_score"] = 0
    elif _believe_score(
        stats, score_before_int, stats.get("session_score", 0) + max(2, stats.get("unread_points", 0)),
    ) and score_before_int >= stats.get("session_score", 0):
        # Re-anchor session_score from this shot's pre-OCR if it's higher
        # than what we knew. Catches off-bot scoring (user manually clicks
        # the game between shots, mid-session) so we don't credit the bot
        # for the user's points on the next shot.
        stats["session_score"] = score_before_int
        stats["unread_points"] = 0
    return stats.get("session_score", 0)


def _log_shot_result(
    stats: dict,
    before,
    after,
    score_before_int: int | None = None,
    score_after_int: int | None = None,
    ball_x_at_rim: int | None = None,
    hoop_x: int | None = None,
    prompt_disappeared: bool = False,
    prompt_visible_before: bool = False,
    oval_active: bool = False,
    life_lost: bool | None = None,
) -> tuple[bool | None, float | None, int | None]:
    """Print the score diff line and update stats. Returns
    (changed, diff, computed_increment) or (None, None, None) if either
    score snapshot was missing. The attempt is counted in both cases.

    Make detection now anchors on the running session score (in `stats`,
    keys "session_score") rather than requiring a per-shot OCR'd `sb`.
    Pre-shot OCR fails surprisingly often (animation residuals); but
    post-shot OCR + the previous shot's confirmed `sa` is enough to
    derive the increment.

    Rules:
      - If `life_lost` is known, it decides: every miss costs a life. The
        score below then only keeps the running total in step.
      - If `score_after_int` is None: count as miss (we can't confirm).
      - If `score_after_int <= session_score`: miss (no progress).
      - If `score_after_int - session_score` is 1 or 2 AND trajectory
        plausible: MAKE (+1 or +2). Update session_score.
      - If increment is >2 (e.g. OCR misread "8" as "17"): reject as
        misread — almost certainly a tesseract error, since you can't
        score >2 in a single shot. One more is allowed after a make whose
        points were never read (stats["unread_points"]).
    """
    # Counted before the return below: the next shot's index, and with it the
    # back-rim A/B arm, is derived from this total.
    stats["attempts"] += 1
    if before is None or after is None:
        return None, None, None
    _, diff = score_changed(before, after)
    session_score = _reanchor_session_score(stats, prompt_visible_before, score_before_int)
    inferred_increment: int | None = None
    if score_after_int is not None:
        inferred_increment = score_after_int - session_score

    # A make credited from the hoop's respawn counted 1 point but may have
    # been worth 2, so one more point can show up in this shot's reading.
    max_inc = 2 + stats.get("unread_points", 0)
    plausible_inc = inferred_increment is not None and 1 <= inferred_increment <= max_inc
    trajectory_plausible = (
        ball_x_at_rim is None
        or hoop_x is None
        or abs(ball_x_at_rim - hoop_x) <= TRAJECTORY_MAKE_TOLERANCE
    )
    # Strict per-shot make credit (this is what the predictor sees).
    # `prompt_disappeared` is the strongest signal — the in-game "Make a
    # shot to start" prompt only clears on a real make, so it overrides
    # the trajectory check on the first shot of a fresh game. Useful when
    # bank shots come down further off-center than TRAJECTORY_MAKE_TOLERANCE
    # allows, or when ball_x_at_rim measured the upward crossing
    # (overshoot pattern from issue #17 prereqs).
    #
    # `oval_active` also overrides the trajectory check (#59): in the
    # 20-make oval phase the platform launches the ball from a shifted x,
    # so ball_x_at_rim is legitimately far from hoop_x even on makes — the
    # fixed-x trajectory check then vetoes real makes (session 03:01:28:
    # shots 19/20 scored 20->21->22 but were logged as misses). The score
    # OCR is reliable there, so a clean +1/+2 increment IS the make signal.
    changed = plausible_inc and (trajectory_plausible or prompt_disappeared or oval_active)
    if life_lost is not None:
        changed = not life_lost

    # Advance the anchor when sa is higher, even past what this shot can have
    # scored once a second reading backs it (_believe_score): OCR may have
    # dropped out for some shots in between.
    believed = _believe_score(stats, score_after_int, session_score + max_inc)
    if believed and score_after_int > session_score and not life_lost:
        stats["session_score"] = score_after_int
        stats["unread_points"] = 0
    elif life_lost is False:
        # A make whose score wasn't read: 1 point, maybe 2.
        stats["session_score"] += 1
        stats["unread_points"] = stats.get("unread_points", 0) + 1

    if changed:
        stats["makes"] += 1
        if not plausible_inc:
            label = "MAKE [no life lost]"
        elif oval_active and not trajectory_plausible:
            label = f"MAKE (+{inferred_increment}) [oval — score increment accepted]"
        elif prompt_disappeared and not trajectory_plausible:
            label = f"MAKE (+{inferred_increment}) [prompt cleared — bank shot accepted]"
        else:
            label = f"MAKE (+{inferred_increment})"
    elif life_lost:
        label = "miss [life lost]"
    elif plausible_inc and not trajectory_plausible:
        label = "miss [OCR said make but ball overshot]"
    elif inferred_increment is not None and inferred_increment > 2:
        label = f"miss [OCR jump +{inferred_increment} — multiple makes lost to OCR drop]"
    else:
        label = "miss"
    sa_str = f", sa={score_after_int}" if score_after_int is not None else ", sa=?"
    print(f"  [score] {label} (diff={diff:.1f}{sa_str}, score={stats['session_score']}) | confident makes {stats['makes']}/{stats['attempts']}")
    return changed, diff, inferred_increment


def _classify_clean_make(
    made: bool | None,
    landing: int | None,
    peak_x: int | None,
    hoop_x: int,
) -> tuple[int | None, str | None]:
    """Classify a shot's clean_make value for predictor training.

    A make is "clean" only if the trajectory says the ball flew to the
    hoop on aim: landing close to hoop_x, and no large backward drift
    (peak_x far past landing_x = pole/backboard ricochet). A make that
    fails these still counts for score — it just doesn't teach the
    predictor, because the platform_y that produced it steered the ball
    somewhere else and luck brought it in.

    Prompt-confirmed makes get no exemption (changed 2026-06-09, #37).
    The prompt clearing is ground truth that the shot SCORED, but says
    nothing about whether the aim was right: a first-shot pole-tip
    ricochet (peak_x 252px past landing, session 20:13 shot 1) would
    have trained the predictor that the pole-hit zone is a make target.
    Bank shots with modest drift pass the filters on their own merits.

    No landing data → trust the make (nothing to judge against).
    Returns (clean_value, reject_reason); reason is non-None only when
    a make was rejected.
    """
    if made is None:
        return None, None
    if not made:
        return 0, None
    if landing is None:
        return 1, None
    if abs(landing - hoop_x) > CLEAN_MAKE_TOLERANCE:
        return 0, (
            f"ball_landing_x={landing} vs hoop_x={hoop_x} "
            f"(Δ={abs(landing - hoop_x)}px > {CLEAN_MAKE_TOLERANCE}px) — likely rattle-in"
        )
    if peak_x is not None and (peak_x - landing) > MAX_BACK_DRIFT_PX:
        return 0, (
            f"ball_peak_x={peak_x} vs ball_landing_x={landing} "
            f"(drift={peak_x - landing}px > {MAX_BACK_DRIFT_PX}px) — backboard/rim bounce"
        )
    return 1, None


# The hoop only respawns (teleports to a new position) on a make. When the
# newly detected hoop is far from the one the last shot was fired at, but
# that shot was logged a miss, the log is wrong — OCR dropped out (observed
# twice in three sessions, 2026-06-09: a real make logged as miss because
# score_after OCR returned None). The respawn is near-ground-truth; the
# guards below keep the two known false-positive sources out:
RESPAWN_MIN_MOVE_PX = 30   # score>=10 hoop drift is gradual; a respawn
                           # teleports. Detector jitter is ±2px.
RESPAWN_MIN_CONF = 0.9     # don't trust a marginal rim match (extreme low
                           # spawns near the EXIT button match ~0.7) to
                           # rewrite history.
RESPAWN_MAX_SCORE = 10     # at 10+ the hoop slides sideways between shots, so
                           # only a jump in height counts there.
RESPAWN_MIN_Y_MOVE_PX = 6  # the height stays put until score 30
RESPAWN_Y_MAX_SCORE = 30


def _respawn_implies_make(
    prev_key: tuple[int, int] | None,
    new_key: tuple[int, int],
    last_made,
    session_score: int,
    new_conf: float,
) -> bool:
    """True when a newly detected hoop position proves the previous shot
    (logged as miss / unknown) actually made. See guard rationale above."""
    if prev_key is None or last_made:
        return False
    if session_score >= RESPAWN_Y_MAX_SCORE:
        return False
    if new_conf < RESPAWN_MIN_CONF:
        return False
    dx = abs(new_key[0] - prev_key[0])
    dy = abs(new_key[1] - prev_key[1])
    if session_score >= RESPAWN_MAX_SCORE:
        return dy > RESPAWN_MIN_Y_MOVE_PX
    return max(dx, dy) > RESPAWN_MIN_MOVE_PX


def _score_implies_prev_make(
    prev_made,
    prompt_visible: bool,
    score_before_int: int | None,
    anchor: int,
) -> bool:
    """True when this shot's pre-read proves the PREVIOUS shot made: the
    anchor advanced by a single make's worth (+1 or +2) with no other
    explanation. The respawn signal can't cover score>=10 (the hoop
    drifts every detection, so respawn is indistinguishable from drift)
    — observed 2026-06-10 12:36 shot 12: score went 10->11, OCR dropped
    post-shot, row logged miss. Prompt-up pre-reads are noise and never
    count.
    """
    if prev_made or prompt_visible or score_before_int is None:
        return False
    return 1 <= score_before_int - anchor <= 2
