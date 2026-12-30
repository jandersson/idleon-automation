"""Tests for hoops _compute_offset (uses a Predictor from common.predictor),
the miss-driven perturbation sweep, and the make-detection helper."""
import numpy as np

from common.predictor import KnnPredictor
from minigames.hoops.aim import (
    _compute_offset, COLD_START_OFFSET, _perturbation_for, PERTURBATION_SEQUENCE,
)
from minigames.hoops.make_detection import _log_shot_result


def test_cold_start_returns_constant_offset():
    assert _compute_offset(300, 700, None) == COLD_START_OFFSET
    assert _compute_offset(450, 700, None) == COLD_START_OFFSET


def test_predictor_drives_offset():
    # Past makes all at platform_y = hoop_y + 20. With k=1, the nearest
    # neighbour wins outright and we get offset=20 exactly.
    points = [
        (400.0, 700.0, 420.0),
        (410.0, 700.0, 430.0),
        (390.0, 700.0, 410.0),
        (400.0, 710.0, 420.0),
    ]
    predictor = KnnPredictor(points, k=1)
    assert _compute_offset(400, 700, predictor) == 20


def test_predictor_uses_hoop_x():
    # Two clusters: low hoop_x → small offset, high hoop_x → bigger offset.
    points = [
        (400.0, 600.0, 400.0),  # offset 0
        (400.0, 800.0, 440.0),  # offset 40
    ]
    predictor = KnnPredictor(points, k=1)  # k=1 — pure nearest
    assert _compute_offset(400, 600, predictor) == 0
    assert _compute_offset(400, 800, predictor) == 40
    # Equidistant query: returns the average (both weight 1.0/dist=1.0/100).
    # at (400, 700): nearest with k=1 is one of the two (tie-broken by sort).
    # With k=2 (override), result is the average → predicted py ~420 → offset 20.
    predictor_k2 = KnnPredictor(points, k=2)
    assert _compute_offset(400, 700, predictor_k2) == 20


def test_perturbation_zero_on_first_attempt():
    assert _perturbation_for(0) == 0


def test_perturbation_sweeps_outward():
    # First miss tries one offset, second tries the opposite, then larger.
    seq = [_perturbation_for(i) for i in range(len(PERTURBATION_SEQUENCE))]
    assert seq == PERTURBATION_SEQUENCE
    # Magnitudes are non-decreasing.
    mags = [abs(p) for p in seq]
    assert all(a <= b for a, b in zip(mags, mags[1:]))


def test_perturbation_cycles_past_end_of_sequence():
    # Past the end of the sweep: cycle through it again, don't pin at the
    # last value (pinning produced 25 identical shots at one hoop —
    # session 2026-06-09 20:43).
    n = len(PERTURBATION_SEQUENCE)
    for i in range(n):
        assert _perturbation_for(n + i) == PERTURBATION_SEQUENCE[i]


def test_perturbation_first_shot_returns_zero_regardless_of_sigma():
    # miss_count=0 means it's the predictor's first shot at this hoop —
    # never perturb, regardless of how uncertain the predictor is.
    for sigma in (None, 0.0, 15.0, 35.0, 100.0):
        assert _perturbation_for(0, sigma) == 0


def test_perturbation_low_sigma_matches_unscaled_sequence():
    # σ below the first bucket means scale=1.0 → identical to no-σ path.
    for i in range(len(PERTURBATION_SEQUENCE)):
        assert _perturbation_for(i, sigma=None) == _perturbation_for(i, sigma=5.0)


def test_perturbation_high_sigma_scales_magnitudes_up():
    # σ in the 20-40 bucket → scale 2.0; σ >=40 → scale 3.0. Higher σ
    # means larger initial steps so the bot walks to the make zone
    # faster when the predictor isn't confident.
    assert _perturbation_for(1, sigma=25.0) == -16  # -8 * 2
    assert _perturbation_for(1, sigma=50.0) == -24  # -8 * 3
    assert _perturbation_for(2, sigma=50.0) == 24   # +8 * 3
    assert _perturbation_for(3, sigma=50.0) == -32  # -16 * 3 = -48, capped


def test_perturbation_capped_at_max():
    from minigames.hoops.aim import PERTURBATION_MAX
    for i in range(len(PERTURBATION_SEQUENCE) + 5):
        for sigma in (None, 15.0, 25.0, 50.0):
            assert abs(_perturbation_for(i, sigma)) <= PERTURBATION_MAX


def test_sweep_advances_on_way_off_miss():
    from minigames.hoops.aim import _sweep_should_advance
    assert _sweep_should_advance(500, 700)   # 200px short
    assert _sweep_should_advance(900, 700)   # 200px long


def test_sweep_holds_on_short_or_center_in_band_miss():
    # Asymmetric hold band (#97): a miss that arrived SHORT of the hoop (or
    # only just past center) was front-rim luck — re-fire the same target.
    # Only the SHORT side keeps the generous IN_BAND_RESIDUAL_PX tolerance.
    from minigames.hoops.aim import (
        _sweep_should_advance, IN_BAND_RESIDUAL_PX, BACK_RIM_LO_PX,
    )
    assert not _sweep_should_advance(700, 700)                        # dead center
    assert not _sweep_should_advance(700 - IN_BAND_RESIDUAL_PX, 700)  # 60px short, in-band
    assert not _sweep_should_advance(700 + BACK_RIM_LO_PX, 700)       # +15, notch onset, hold
    assert _sweep_should_advance(700 - IN_BAND_RESIDUAL_PX - 1, 700)  # 61px short → advance


def test_sweep_advances_on_back_rim_overshoot():
    # The back-rim fix (#97): a miss arriving PAST the hoop by more than the
    # notch onset clanked the back rim and bounced out — stepping the sweep
    # away beats re-firing the same back-rim-prone launch. The +60 case used
    # to HOLD under the old symmetric |resid|<=60 gate; now it advances.
    from minigames.hoops.aim import _sweep_should_advance, BACK_RIM_LO_PX
    assert _sweep_should_advance(700 + BACK_RIM_LO_PX + 1, 700)  # +16 past center
    assert _sweep_should_advance(700 + 30, 700)                 # mid back-rim zone
    assert _sweep_should_advance(700 + 60, 700)                 # old hold zone, now advances


def test_is_back_rim_bounceout_direction_safe():
    # Only a backward bounce that peaked PAST center within the notch counts
    # (#97) — the direction-safe trigger for the recovery shorter-nudge.
    from minigames.hoops.aim import (
        _is_back_rim_bounceout, BACK_RIM_LO_PX, BACK_RIM_HI_PX,
    )
    from minigames.hoops.shot_log import MAX_BACK_DRIFT_PX
    hoop = 700
    # backward bounce, peaked past center inside the notch → back-rim clank
    assert _is_back_rim_bounceout(hoop + 50, hoop - 200, hoop)
    assert _is_back_rim_bounceout(hoop + BACK_RIM_LO_PX, hoop - 100, hoop)  # LO edge
    assert _is_back_rim_bounceout(hoop + BACK_RIM_HI_PX, hoop - 100, hoop)  # HI edge
    # peaked SHORT of center (front rim) — needs MORE reach, must NOT nudge shorter
    assert not _is_back_rim_bounceout(hoop - 10, hoop - 200, hoop)
    # far-bank: peaked past HI, productive backboard bank — leave alone
    assert not _is_back_rim_bounceout(hoop + BACK_RIM_HI_PX + 1, hoop - 100, hoop)
    # no backward bounce (peak ≈ landing) — clean rim-drop, not a clank
    assert not _is_back_rim_bounceout(hoop + 50, hoop + 50 - MAX_BACK_DRIFT_PX, hoop)
    # None inputs are safe
    assert not _is_back_rim_bounceout(None, hoop, hoop)
    assert not _is_back_rim_bounceout(hoop + 50, None, hoop)
    assert not _is_back_rim_bounceout(hoop + 50, hoop - 200, None)


def test_apply_back_rim_nudge_one_sided_and_bounded():
    # The recovery override is one-sided (only the 'nudge' arm) and bounded
    # within the existing perturbation cap (#97).
    from minigames.hoops.aim import (
        _apply_back_rim_nudge, BACK_RIM_NUDGE_PX, PERTURBATION_MAX,
    )
    assert _apply_back_rim_nudge(0, "nudge") == BACK_RIM_NUDGE_PX
    assert _apply_back_rim_nudge(32, "nudge") == BACK_RIM_NUDGE_PX   # overrides sweep value
    assert _apply_back_rim_nudge(-32, "nudge") == BACK_RIM_NUDGE_PX
    assert _apply_back_rim_nudge(8, "control") == 8                  # control untouched
    assert _apply_back_rim_nudge(8, None) == 8                       # un-armed untouched
    assert abs(BACK_RIM_NUDGE_PX) <= PERTURBATION_MAX


def test_sweep_advances_without_trajectory_data():
    # No measurement → can't distinguish mislaunch from near-miss; advance
    # rather than risk a stuck loop on an unmeasured target.
    from minigames.hoops.aim import _sweep_should_advance
    assert _sweep_should_advance(None, 700)
    assert _sweep_should_advance(650, None)


def test_perturbation_sign_preserved_across_scales():
    # Scaling magnitudes must not flip the alternating ± pattern that
    # walks the sweep outward in both directions.
    for sigma in (None, 5.0, 15.0, 30.0, 100.0):
        signs = [
            (1 if _perturbation_for(i, sigma) > 0 else (-1 if _perturbation_for(i, sigma) < 0 else 0))
            for i in range(1, 9)
        ]
        # Same sign pattern as the unscaled sequence (skipping the leading 0).
        base_signs = [(1 if p > 0 else -1) for p in PERTURBATION_SEQUENCE[1:9]]
        assert signs == base_signs


def _fake_score_crop(value: int) -> np.ndarray:
    """Tiny arbitrary grayscale crop. score_changed needs std >= 5 in
    EITHER pre or post; we make it noisy enough to pass that check.
    The actual content doesn't matter — _log_shot_result's decision
    comes from score_after_int / score_before_int, not the crop diff."""
    rng = np.random.RandomState(value).randint(0, 256, (10, 20), dtype=np.uint8)
    return rng


def test_log_shot_reanchors_session_score_from_pre_ocr():
    """If the user manually scored mid-session, the bot's session_score
    is stale. The next shot's pre-OCR captures the new real score; we
    re-anchor on that so the bot doesn't credit itself for the
    user's points."""
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    pre = _fake_score_crop(1)
    post = _fake_score_crop(2)
    # User scored 1 manually before this shot. Pre OCR sees 1.
    # This shot also misses (sa stays 1). Without re-anchoring, the
    # bot would compute increment = 1 - 0 = 1 → false MAKE credit.
    # With the fix, session_score advances to 1 first → increment = 0.
    made, _, inc = _log_shot_result(
        stats, pre, post,
        score_before_int=1, score_after_int=1,
        ball_x_at_rim=None, hoop_x=None,
    )
    assert made is False
    assert inc == 0
    assert stats["session_score"] == 1  # anchor advanced to match reality
    assert stats["makes"] == 0


def test_log_shot_normal_make_after_reanchor():
    """Normal make math still works after the anchor catches up."""
    stats = {"makes": 0, "attempts": 0, "session_score": 1}
    pre = _fake_score_crop(1)
    post = _fake_score_crop(2)
    made, _, inc = _log_shot_result(
        stats, pre, post,
        score_before_int=1, score_after_int=2,
        ball_x_at_rim=None, hoop_x=None,
    )
    assert made is True
    assert inc == 1
    assert stats["session_score"] == 2
    assert stats["makes"] == 1


def test_log_shot_rejects_make_when_ball_overshoots_trajectory_check():
    """OCR says score went up by 1 but the ball flew well past the hoop.
    Without prompt confirmation, the trajectory check rejects it as a
    likely OCR misread / rattle-in / bad detection."""
    from minigames.hoops.make_detection import TRAJECTORY_MAKE_TOLERANCE
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    pre = _fake_score_crop(0)
    post = _fake_score_crop(1)
    made, _, _ = _log_shot_result(
        stats, pre, post,
        score_before_int=0, score_after_int=1,
        ball_x_at_rim=700 + TRAJECTORY_MAKE_TOLERANCE + 10, hoop_x=700,
    )
    assert made is False
    assert stats["makes"] == 0


def test_log_shot_prompt_disappeared_overrides_trajectory_rejection():
    """If the in-game 'Make a shot to start' prompt cleared after a shot,
    that's binary truth — count it as a make even if the ball landed too
    far from the hoop for the trajectory check to like it (e.g. bank
    shots that drop through 70-80 px off-center)."""
    from minigames.hoops.make_detection import TRAJECTORY_MAKE_TOLERANCE
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    pre = _fake_score_crop(0)
    post = _fake_score_crop(1)
    made, _, _ = _log_shot_result(
        stats, pre, post,
        score_before_int=None, score_after_int=1,
        ball_x_at_rim=700 + TRAJECTORY_MAKE_TOLERANCE + 10, hoop_x=700,
        prompt_disappeared=True,
    )
    assert made is True
    assert stats["makes"] == 1
    assert stats["session_score"] == 1


def test_estimate_bob_period_returns_none_for_short_buffer():
    from minigames.hoops.motion import _estimate_bob_period_ms
    assert _estimate_bob_period_ms([(0.0, 136, 400)]) is None


def test_estimate_bob_period_recovers_known_period_from_synthetic_sine():
    """Build a 200ms-period sinusoid sampled at 10ms intervals; the
    detector should return ~200ms ± a small margin."""
    import math
    from minigames.hoops.motion import _estimate_bob_period_ms
    samples = []
    for i in range(60):
        t = i * 0.010
        py = int(400 + 80 * math.sin(2 * math.pi * t / 0.200))
        samples.append((t, 136, py))
    period_ms = _estimate_bob_period_ms(samples)
    assert period_ms is not None
    assert 180 <= period_ms <= 220, f"got {period_ms}"


def test_estimate_bob_period_returns_none_for_flat_signal():
    """A platform stuck at one y (e.g. clamped at the bob extreme) has
    no peaks and no period."""
    from minigames.hoops.motion import _estimate_bob_period_ms
    samples = [(i * 0.01, 136, 510) for i in range(60)]
    assert _estimate_bob_period_ms(samples) is None


def test_estimate_bob_period_filters_jitter_below_prominence():
    """A signal with only ±2px jitter (no real bob) must not produce a
    spurious period — min_prominence_px=8 default cuts those."""
    import random
    from minigames.hoops.motion import _estimate_bob_period_ms
    rng = random.Random(0)
    samples = [(i * 0.01, 136, 400 + rng.randint(-2, 2)) for i in range(60)]
    assert _estimate_bob_period_ms(samples) is None


def test_log_shot_prompt_alone_does_not_create_make_without_score_increment():
    """The prompt-disappearance signal is only used to override the
    trajectory check. If OCR shows no score change at all, we still
    classify as miss — prompt detection is template-matched and can
    flicker; the score-increment requirement keeps a single false
    negative on the prompt match from inventing a make."""
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    pre = _fake_score_crop(0)
    post = _fake_score_crop(0)
    made, _, _ = _log_shot_result(
        stats, pre, post,
        score_before_int=0, score_after_int=0,
        ball_x_at_rim=700, hoop_x=700,
        prompt_disappeared=True,
    )
    assert made is False
    assert stats["makes"] == 0


def test_platform_velocity_recovers_constant_slope():
    """Platform descending at 50 px/s, sampled every 20ms — the
    least-squares slope must recover the velocity closely."""
    from minigames.hoops.motion import _platform_velocity
    samples = [(i * 0.02, 136, int(round(400 + 50 * i * 0.02))) for i in range(20)]
    vy = _platform_velocity(samples)
    assert vy is not None
    assert abs(vy - 50.0) < 3.0


def test_platform_velocity_sign_convention():
    """Platform moving up (py decreasing) must give negative vy."""
    from minigames.hoops.motion import _platform_velocity
    samples = [(i * 0.02, 136, 400 - i) for i in range(15)]  # -50 px/s
    vy = _platform_velocity(samples)
    assert vy is not None and vy < 0


def test_platform_velocity_uses_only_recent_window():
    """Old samples outside the window must not contaminate the slope:
    platform fell for a while, then held still — vy at the end is ~0."""
    from minigames.hoops.motion import _platform_velocity
    falling = [(i * 0.02, 136, 400 + i * 2) for i in range(50)]   # 0..0.98s
    still = [(1.0 + i * 0.02, 136, 498) for i in range(20)]       # 1.0..1.38s
    vy = _platform_velocity(falling + still, window_s=0.3)
    assert vy is not None
    assert abs(vy) < 2.0


def test_platform_velocity_works_at_real_loop_cadence():
    """The main loop samples every ~200-1000ms (observed 2026-06-09), not
    every 20ms. A handful of sparse samples must still produce a slope —
    this is the regression test for the all-NULL platform_vy session."""
    from minigames.hoops.motion import _platform_velocity
    # 50 px/s descent sampled every 400ms — 4 samples in the 1.5s window.
    samples = [(i * 0.4, 136, int(round(400 + 50 * i * 0.4))) for i in range(4)]
    vy = _platform_velocity(samples)
    assert vy is not None
    assert abs(vy - 50.0) < 3.0
    # Even two samples qualify when they span enough time.
    two = [(0.0, 136, 400), (0.5, 136, 425)]
    vy2 = _platform_velocity(two)
    assert vy2 is not None
    assert abs(vy2 - 50.0) < 3.0


def test_platform_velocity_too_few_samples_returns_none():
    from minigames.hoops.motion import _platform_velocity
    assert _platform_velocity([]) is None
    assert _platform_velocity([(0.0, 136, 400)]) is None
    # Two samples 20ms apart: span below min_span_s — jitter-dominated.
    assert _platform_velocity([(0.0, 136, 400), (0.02, 136, 401)]) is None


def test_platform_velocity_tolerates_detector_jitter():
    """±2px jitter on a 50 px/s ramp shouldn't swing the estimate far."""
    import random
    from minigames.hoops.motion import _platform_velocity
    rng = random.Random(0)
    samples = [
        (i * 0.02, 136, int(round(400 + 50 * i * 0.02)) + rng.randint(-2, 2))
        for i in range(16)
    ]
    vy = _platform_velocity(samples)
    assert vy is not None
    assert abs(vy - 50.0) < 15.0


def test_log_shot_prompt_visible_ignores_poisoned_pre_read():
    """Regression for session 2026-06-09 20:13: on a fresh game (start
    prompt up, true score 0) the pre-shot OCR misread 7, the anchor
    re-anchored to 7, and every later real score of 1 looked like
    increment -6 — no make could be detected all game. When the prompt
    is visible the score is definitionally 0: the anchor must reset and
    the pre-read must be ignored."""
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    # Shot 1: fresh game, poisoned pre-read, post OCR dropped out.
    made, _, _ = _log_shot_result(
        stats, _fake_score_crop(0), _fake_score_crop(1),
        score_before_int=7, score_after_int=None,
        prompt_visible_before=True,
    )
    assert made is None or made is False
    assert stats["session_score"] == 0  # anchor not poisoned
    # Shot 2: real score is now 1 — must register as a make.
    made, _, inc = _log_shot_result(
        stats, _fake_score_crop(1), _fake_score_crop(2),
        score_before_int=1, score_after_int=2,
        ball_x_at_rim=700, hoop_x=700,
    )
    assert made is True


def test_log_shot_re_anchor_still_works_without_prompt():
    """Mid-game (no prompt) the upward re-anchor from pre-OCR must keep
    working — it covers the user scoring manually between bot shots."""
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    made, _, _ = _log_shot_result(
        stats, _fake_score_crop(3), _fake_score_crop(3),
        score_before_int=3, score_after_int=3,
        prompt_visible_before=False,
    )
    assert stats["session_score"] == 3
    assert made is False


def test_clean_make_rejects_prompt_confirmed_pole_ricochet():
    """Regression for session 2026-06-09 20:13 shot 1: a first-shot
    pole-tip bounce-in (peak_x 252px past landing) is a real MAKE but
    must not become predictor training data — the old prompt-confirmed
    exemption set clean_make=1 unconditionally."""
    from minigames.hoops.make_detection import _classify_clean_make
    clean, reason = _classify_clean_make(True, landing=635, peak_x=887, hoop_x=715)
    assert clean == 0
    assert "drift" in reason


def test_clean_make_accepts_swish():
    from minigames.hoops.make_detection import _classify_clean_make
    clean, reason = _classify_clean_make(True, landing=720, peak_x=730, hoop_x=715)
    assert clean == 1
    assert reason is None


def test_clean_make_accepts_bank_shot_with_modest_drift():
    """Bank shots land off-center but within tolerance, with drift under
    the back-drift limit — they pass on their own merits, no prompt
    exemption needed."""
    from minigames.hoops.make_detection import _classify_clean_make
    from minigames.hoops.shot_log import MAX_BACK_DRIFT_PX
    clean, reason = _classify_clean_make(
        True, landing=650, peak_x=650 + MAX_BACK_DRIFT_PX, hoop_x=715,
    )
    assert clean == 1


def test_clean_make_rejects_far_landing():
    from minigames.hoops.make_detection import _classify_clean_make
    clean, reason = _classify_clean_make(True, landing=900, peak_x=None, hoop_x=715)
    assert clean == 0
    assert "rattle-in" in reason


def test_clean_make_trusts_make_without_trajectory():
    from minigames.hoops.make_detection import _classify_clean_make
    assert _classify_clean_make(True, landing=None, peak_x=None, hoop_x=715) == (1, None)


def test_clean_make_miss_and_unknown():
    from minigames.hoops.make_detection import _classify_clean_make
    assert _classify_clean_make(False, landing=720, peak_x=720, hoop_x=715) == (0, None)
    assert _classify_clean_make(None, landing=720, peak_x=720, hoop_x=715) == (None, None)


def test_respawn_implies_make_on_big_jump():
    from minigames.hoops.make_detection import _respawn_implies_make
    # Miss logged, hoop teleported 100px, mid-game, confident detection.
    assert _respawn_implies_make((700, 450), (600, 380), False, 3, 0.99)
    # made=None (no score snapshots) is also correctable.
    assert _respawn_implies_make((700, 450), (600, 380), None, 3, 0.99)


def test_respawn_signal_guards():
    from minigames.hoops.make_detection import (
        _respawn_implies_make, RESPAWN_MIN_MOVE_PX, RESPAWN_MAX_SCORE,
    )
    prev, far = (700, 450), (600, 380)
    # No previous hoop (fresh game / after a confirmed make).
    assert not _respawn_implies_make(None, far, False, 3, 0.99)
    # Last shot already confirmed made — nothing to correct.
    assert not _respawn_implies_make(prev, far, True, 3, 0.99)
    # Small movement: detector jitter or score>=10 drift, not a respawn.
    near = (700 + RESPAWN_MIN_MOVE_PX, 450)
    assert not _respawn_implies_make(prev, near, False, 3, 0.99)
    # Score >= 10: the hoop slides sideways, so only a change in height counts.
    assert not _respawn_implies_make(prev, (600, 450), False, RESPAWN_MAX_SCORE, 0.99)
    # Marginal rim match (extreme low spawn) must not rewrite history.
    assert not _respawn_implies_make(prev, far, False, 3, 0.7)


def test_retarget_pulls_target_off_bob_extreme():
    """Regression for session 2026-06-09 20:37: target_y=509 equaled the
    exact bob bottom (range 289..509) on the session's first hoop, the
    platform never crossed it with dir=up, and the bot hovered >60s
    without firing."""
    from minigames.hoops.aim import _retarget_within_bob, PERTURBATION_BOB_MARGIN
    ys = [289, 350, 400, 450, 509]
    assert _retarget_within_bob(509, ys) == 509 - PERTURBATION_BOB_MARGIN
    assert _retarget_within_bob(290, ys) == 289 + PERTURBATION_BOB_MARGIN


def test_retarget_leaves_mid_range_target_alone():
    from minigames.hoops.aim import _retarget_within_bob
    assert _retarget_within_bob(400, [289, 350, 400, 450, 509]) == 400


def test_retarget_leaves_out_of_range_target_to_clamp_path():
    # Beyond the bob range the existing clamp logic fires (direction
    # bypass) — retarget must not interfere.
    from minigames.hoops.aim import _retarget_within_bob
    ys = [289, 400, 509]
    assert _retarget_within_bob(600, ys) == 600
    assert _retarget_within_bob(200, ys) == 200


def test_retarget_degenerate_range():
    # Range narrower than 2x margin: nothing sensible to do, leave it.
    from minigames.hoops.aim import _retarget_within_bob
    assert _retarget_within_bob(401, [400, 402, 404]) == 401


def test_arrival_x_uses_peak_on_backward_bounce():
    """Regression for session 2026-06-09 20:59 hoop (579,350): on-target
    clanks (peak_x within 26px of the hoop) bounced backward and the
    rim-height measurement read them as 100-325px short, driving the
    sweep away from correct aim."""
    from minigames.hoops.aim import _shot_arrival_x
    # Shot 8's numbers: rim-height read 372 (post-bounce), peak 572,
    # landing 230 — ball reached the hoop and deflected back.
    assert _shot_arrival_x(372, 572, 230) == 572


def test_arrival_x_keeps_rim_height_for_clean_flight():
    from minigames.hoops.aim import _shot_arrival_x
    # Unobstructed overshoot: peak == landing, no backward drift.
    assert _shot_arrival_x(772, 772, 772) == 772
    # Modest drift below the threshold: rim-height stays authoritative.
    assert _shot_arrival_x(700, 730, 700) == 700


def test_arrival_x_missing_data_falls_back():
    from minigames.hoops.aim import _shot_arrival_x
    assert _shot_arrival_x(650, None, 300) == 650
    assert _shot_arrival_x(650, 900, None) == 650
    assert _shot_arrival_x(None, None, None) is None


def test_sweep_step_caps_consecutive_holds():
    """Regression for session 2026-06-09 21:23: at a clank-prone hoop the
    bounce-aware arrival reads in-band on every shot, so the hold rule
    re-fired the same target through a 54-shot loop. After
    MAX_CONSECUTIVE_HOLDS in-band misses without a make, the sweep moves
    anyway."""
    from minigames.hoops.aim import _sweep_step, MAX_CONSECUTIVE_HOLDS
    holds = 0
    decisions = []
    for _ in range(6):
        advance, holds = _sweep_step(700, 695, holds)  # always in-band
        decisions.append(advance)
    # Pattern: hold, hold, advance, hold, hold, advance.
    expected = []
    h = 0
    for _ in range(6):
        if h >= MAX_CONSECUTIVE_HOLDS:
            expected.append(True); h = 0
        else:
            expected.append(False); h += 1
    assert decisions == expected


def test_sweep_step_advance_resets_hold_counter():
    from minigames.hoops.aim import _sweep_step
    # Way-off miss advances and resets regardless of prior holds.
    advance, holds = _sweep_step(900, 600, 1)
    assert advance and holds == 0


def test_explore_target_stays_inside_bob_margins():
    import random as _random
    from minigames.hoops.aim import _explore_target, PERTURBATION_BOB_MARGIN
    ys = [290, 350, 420, 470, 510]
    rng = _random.Random(0)
    for _ in range(200):
        t = _explore_target(ys, rng=rng)
        assert 290 + PERTURBATION_BOB_MARGIN <= t <= 510 - PERTURBATION_BOB_MARGIN


def test_explore_target_covers_the_range():
    """Sampling must actually spread across the bob range, not cluster —
    the whole point is sweeping (platform_y, vy) space."""
    import random as _random
    from minigames.hoops.aim import _explore_target
    ys = [290, 510]
    rng = _random.Random(1)
    samples = [_explore_target(ys, rng=rng) for _ in range(300)]
    span = max(samples) - min(samples)
    assert span > 150  # range is 210 after margins; uniform easily clears this


def test_explore_target_degenerate_range_returns_none():
    from minigames.hoops.aim import _explore_target
    assert _explore_target([400, 402, 405]) is None


def test_direction_policy_down_at_low_hoops():
    """dir=up is mapped futile at y>=530 (56-shot exploration sweep at
    (691,550), session 2026-06-09 21:41: every launch state overshot by
    68px+). Low hoops fire on the downward crossing for a flatter,
    shorter arc; mid/far hoops keep the default direction."""
    from minigames.hoops.main import (
        _required_direction_for, LOW_HOOP_DOWN_THRESHOLD, REQUIRED_DIRECTION,
    )
    assert _required_direction_for(LOW_HOOP_DOWN_THRESHOLD, 700) == "down"
    assert _required_direction_for(550, 700) == "down"
    assert _required_direction_for(LOW_HOOP_DOWN_THRESHOLD - 1, 700) == REQUIRED_DIRECTION
    assert _required_direction_for(350, 700) == REQUIRED_DIRECTION


def test_direction_policy_band_stays_on_default():
    """The clank-band dir=down override (2026-06-09) was reverted on
    evidence: a 39-shot exploration sweep at (631,326) went 0/39 with
    down, while dir=up has 36 all-time makes in the band including at
    that exact hoop class. The band keeps the default direction; only
    the exhaustively-validated low-hoop override remains."""
    from minigames.hoops.main import _required_direction_for, REQUIRED_DIRECTION
    assert _required_direction_for(326, 631) == REQUIRED_DIRECTION
    assert _required_direction_for(404, 617) == REQUIRED_DIRECTION
    assert _required_direction_for(350, 580) == REQUIRED_DIRECTION


def test_crossing_candidates_from_triangle_wave():
    """#38 candidate builder: a triangle-wave bob yields candidates on
    both directions with sensible vy signs (positive = downward), and
    buckets dedupe repeated crossings."""
    from minigames.hoops.motion import _crossing_candidates
    samples = []
    t = 0.0
    y = 300
    direction = 1
    for _ in range(120):
        samples.append((t, 136, y))
        y += direction * 20
        if y >= 500 or y <= 300:
            direction *= -1
        t += 0.25
    cands = _crossing_candidates(samples)
    assert cands, "expected candidates from a moving platform"
    dirs = {d for _y, _vy, d in cands}
    assert dirs == {"up", "down"}
    for y_c, vy, d in cands:
        assert 300 <= y_c <= 500
        # Mid-swing candidates carry the sweep's sign (window-averaged,
        # so turnaround-adjacent ones may straddle — check the clear ones).
        if 360 <= y_c <= 440:
            assert (vy > 0) == (d == "down")


def test_crossing_candidates_empty_for_static_platform():
    from minigames.hoops.motion import _crossing_candidates
    samples = [(i * 0.25, 136, 400) for i in range(60)]
    assert _crossing_candidates(samples) == []


def test_should_refresh_hoop_only_in_drift_territory_on_approach():
    """Drift re-aim runs only at score >= 10 with the platform closing on
    the target — find_rim costs 30-80ms per call, so it's gated."""
    from minigames.hoops.main import (
        _should_refresh_hoop, DRIFT_SCORE_MIN, DRIFT_REDETECT_APPROACH_PX,
    )
    assert _should_refresh_hoop(DRIFT_SCORE_MIN, 420, 440)
    assert _should_refresh_hoop(15, 440, 440 + DRIFT_REDETECT_APPROACH_PX)
    assert not _should_refresh_hoop(9, 420, 440)             # below drift score
    assert not _should_refresh_hoop(12, 300, 440)            # platform far away


def test_score_implies_prev_make():
    """The 10+ counterpart of the respawn signal (which is disabled there):
    a +1/+2 anchor advance in this shot's pre-read proves the previous
    shot made (observed 2026-06-10 12:36 shot 12: 10->11 with post-OCR
    dropped). Prompt-up pre-reads never count; confirmed makes and
    larger jumps don't trigger."""
    from minigames.hoops.make_detection import _score_implies_prev_make
    assert _score_implies_prev_make(False, False, 11, 10)    # the shot-12 case
    assert _score_implies_prev_make(None, False, 12, 10)     # +2 (two-pointer)
    assert not _score_implies_prev_make(True, False, 11, 10)   # prev confirmed
    assert not _score_implies_prev_make(False, True, 11, 10)   # prompt up = noise
    assert not _score_implies_prev_make(False, False, None, 10)
    assert not _score_implies_prev_make(False, False, 10, 10)  # no advance
    assert not _score_implies_prev_make(False, False, 17, 10)  # OCR-jump garbage


def test_clamp_to_bob_only_moves_unreachable_targets():
    from minigames.hoops.aim import _clamp_to_bob
    ys = [289, 400, 509]
    assert _clamp_to_bob(400, ys) == (400, False)
    assert _clamp_to_bob(509, ys) == (509, False)
    assert _clamp_to_bob(600, ys) == (509, True)
    assert _clamp_to_bob(200, ys) == (289, True)


def _flight(at_rim, peak, landing):
    return {"ball_x_at_rim_height": at_rim, "ball_peak_x": peak, "ball_landing_x": landing}


def test_after_shot_make_resets_the_hoop():
    from minigames.hoops.aim import _HoopTracking
    tracking = _HoopTracking(key=(700, 400), misses=3, holds=1, shots=4, pending_nudge_arm="nudge")
    tracking.after_shot(True, 5, 700, _flight(700, 700, 700))
    assert tracking == _HoopTracking()


def test_after_shot_miss_holds_or_advances_the_sweep():
    from minigames.hoops.aim import _HoopTracking
    tracking = _HoopTracking(key=(700, 400))
    tracking.after_shot(False, 1, 700, _flight(690, 690, 690))  # in-band: re-fire
    assert (tracking.misses, tracking.holds) == (0, 1)
    tracking.after_shot(False, 2, 700, _flight(400, 400, 400))  # way short: step
    assert (tracking.misses, tracking.holds) == (1, 0)


def test_after_shot_back_rim_arm_alternates_and_clears():
    from minigames.hoops.aim import _HoopTracking
    tracking = _HoopTracking(key=(700, 400))
    bounce_out = _flight(500, 750, 500)
    tracking.after_shot(False, 2, 700, bounce_out)
    assert tracking.pending_nudge_arm == "nudge"
    tracking.after_shot(False, 3, 700, bounce_out)
    assert tracking.pending_nudge_arm == "control"
    tracking.after_shot(False, 4, 700, _flight(400, 400, 400))
    assert tracking.pending_nudge_arm is None


def test_attempt_is_counted_without_a_score_reading():
    """No score region picked: the outcome is unknown, the shot still happened."""
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    assert _log_shot_result(stats, None, None) == (None, None, None)
    assert stats == {"makes": 0, "attempts": 1, "session_score": 0}


def test_shots_without_score_region_are_numbered_and_alternate_the_back_rim_arm(tmp_path, monkeypatch):
    """shot_idx comes from stats["attempts"]; uncounted shots all got index 1,
    so the back-rim A/B (#97, by index parity) only ever picked "control"."""
    from minigames.hoops import main
    from minigames.hoops.shot_log import open_db
    monkeypatch.setattr(main, "click", lambda x, y: None)
    monkeypatch.setattr(main, "random_delay", lambda lo, hi: None)
    monkeypatch.setattr(main, "find_game_prompt", lambda frame: (False, 0.1))
    monkeypatch.setattr(main, "capture_region_gray", lambda *a: None)
    monkeypatch.setattr(main, "_flight_trajectory", lambda *a: _flight(500, 750, 500))
    monkeypatch.setattr(main, "MONITOR_MODE", False)
    monkeypatch.setattr(main, "POST_SHOT_COOLDOWN", 0)
    db = open_db(tmp_path / "shots.db")
    session = main._Session("2026-01-01T00:00:00", db, {}, None)
    session.hoop = main._Hoop(700, 400, 0.97, 1.0)
    arms = []
    for _ in range(4):
        session.target = main._Target(430, 30, 0, 30, "predictor", "up", True)
        session.shoot(np.zeros((572, 960, 4), np.uint8), main._Fire(136, 430, 430, False, "up"))
        arms.append(session.tracking.pending_nudge_arm)
    rows = db.execute("SELECT shot_idx, made FROM shots ORDER BY id").fetchall()
    db.close()
    assert rows == [(1, None), (2, None), (3, None), (4, None)]
    assert arms == ["control", "nudge", "control", "nudge"]


def test_a_score_misread_too_high_does_not_stick():
    """Live 2026-12-30: 52 read as 527 before a shot, and the total stayed there."""
    from minigames.hoops.make_detection import _log_shot_result
    crop = _fake_score_crop(1)
    stats = {"makes": 0, "attempts": 0, "session_score": 52}
    _log_shot_result(stats, crop, crop, score_before_int=527, life_lost=False)
    assert stats["session_score"] == 53
    _log_shot_result(stats, crop, crop, score_before_int=54, score_after_int=55, life_lost=False)
    assert stats["session_score"] == 55
    # Two readings that agree are believed: a bot started in the middle of a game.
    stats = {"makes": 0, "attempts": 0, "session_score": 0}
    _log_shot_result(stats, crop, crop, score_before_int=43, score_after_int=45, life_lost=False)
    assert stats["session_score"] == 45


def test_the_hearts_settle_a_shot_whatever_the_score_reads():
    from minigames.hoops.make_detection import _log_shot_result
    crop = _fake_score_crop(1)
    stats = {"makes": 0, "attempts": 0, "session_score": 72}
    # Live 2026-12-30, 72 -> 74 -> 76: the 74 was never read, the 76 was.
    assert _log_shot_result(stats, crop, crop, score_before_int=72, life_lost=False)[0]
    assert stats["session_score"] == 73
    assert _log_shot_result(stats, crop, crop, score_before_int=7, score_after_int=76, life_lost=False)[0]
    assert (stats["session_score"], stats["unread_points"]) == (76, 0)
    # A misread score can't turn a lost life into a make, or move the total.
    assert not _log_shot_result(stats, crop, crop, score_after_int=78, life_lost=True)[0]
    assert (stats["session_score"], stats["makes"], stats["attempts"]) == (76, 2, 3)
