"""Tests for minigames.darts.detector — game-over template fallback path."""
from pathlib import Path

import numpy as np
import pytest

from minigames.darts import detector


def test_find_game_over_returns_false_when_template_missing(tmp_path, monkeypatch):
    """If assets/game_over.png hasn't been captured yet, the function
    must early-return (False, 0.0) so the main loop can fall through to
    the no-pose timeout heuristic instead of crashing on a missing
    template."""
    monkeypatch.setattr(detector, "ASSETS", tmp_path)
    frame = np.zeros((100, 200, 4), dtype=np.uint8)  # BGRA
    is_over, conf = detector.find_game_over(frame)
    assert is_over is False
    assert conf == 0.0


def test_find_game_over_returns_false_when_template_unreadable(tmp_path, monkeypatch):
    """A zero-byte / corrupt template file shouldn't crash either —
    cv2.imread returns None for unreadable files, and the function
    should treat that the same as 'template missing'."""
    monkeypatch.setattr(detector, "ASSETS", tmp_path)
    (tmp_path / "game_over.png").write_bytes(b"")  # not a valid image
    frame = np.zeros((100, 200, 4), dtype=np.uint8)
    is_over, conf = detector.find_game_over(frame)
    assert is_over is False
    assert conf == 0.0


def _frame_with_dart(dart_y: int, dart_x: int = 200, size=(400, 400)) -> np.ndarray:
    """Noisy background with a distinctive textured 'dart' patch at (x, y).
    The patch must have internal variance — TM_CCOEFF_NORMED is degenerate
    on constant templates."""
    rng = np.random.RandomState(7)
    img = rng.randint(0, 60, (*size, 3), dtype=np.uint8)
    patt = ((np.indices((8, 24)).sum(axis=0) * 31) % 180 + 70).astype(np.uint8)
    img[dart_y - 4:dart_y + 4, dart_x - 12:dart_x + 12] = np.stack([patt] * 3, axis=-1)
    return img


def test_compute_dart_dy_measures_vertical_motion():
    """Dart moved down 9px between prev and cur frame: dy = +9.
    Regression scaffolding for the #26 swing-pass discriminator."""
    from minigames.darts.detector import compute_dart_dy
    prev = _frame_with_dart(191)
    cur = _frame_with_dart(200)
    template = cur[196:204, 188:212].copy()  # crop the dart from cur
    dy = compute_dart_dy(prev, 200, 200, template=template)
    assert dy is not None
    assert abs(dy - 9) <= 1


def test_compute_dart_dy_upswing_is_negative():
    from minigames.darts.detector import compute_dart_dy
    prev = _frame_with_dart(230)
    cur = _frame_with_dart(200)  # dart moved UP 30px
    template = cur[196:204, 188:212].copy()
    dy = compute_dart_dy(prev, 200, 200, template=template)
    assert dy is not None
    assert abs(dy - (-30)) <= 1


def test_compute_dart_dy_none_without_prev_or_match():
    from minigames.darts.detector import compute_dart_dy
    cur = _frame_with_dart(200)
    template = cur[196:204, 188:212].copy()
    assert compute_dart_dy(None, 200, 200, template=template) is None
    # Prev frame has no dart anywhere near the window → no confident match.
    rng = np.random.RandomState(8)
    empty = rng.randint(0, 60, (400, 400, 3), dtype=np.uint8)
    assert compute_dart_dy(empty, 200, 200, template=template) is None


def test_match_or_save_wind_sample_returns_stable_name(tmp_path, monkeypatch):
    """Throws must record WHICH wind state they flew under — the
    wind_sample column was silently NULL on every throw because the old
    helper only returned a saved/not-saved bool (#26 follow-up work needs
    the association)."""
    from minigames.darts import wind
    from minigames.darts.main import WIND_DEDUP_THRESHOLD
    monkeypatch.setattr(wind, "WIND_SAMPLES_DIR", tmp_path)
    rng = np.random.RandomState(3)
    state_a = rng.randint(0, 255, (20, 60, 3), dtype=np.uint8)
    state_b = rng.randint(0, 255, (20, 60, 3), dtype=np.uint8)
    seen = []
    name_a = wind.match_or_save_wind_sample(state_a, seen, WIND_DEDUP_THRESHOLD)
    assert name_a is not None and (tmp_path / name_a).exists()
    # Same state again (tiny noise below dedup threshold) → same name.
    jitter = state_a.astype(np.int16) + rng.randint(-2, 3, state_a.shape)
    assert wind.match_or_save_wind_sample(
        jitter.clip(0, 255).astype(np.uint8), seen, WIND_DEDUP_THRESHOLD) == name_a
    # A different state gets its own name.
    name_b = wind.match_or_save_wind_sample(state_b, seen, WIND_DEDUP_THRESHOLD)
    assert name_b is not None and name_b != name_a
    # No crop (wind region not picked) → None.
    assert wind.match_or_save_wind_sample(None, seen, WIND_DEDUP_THRESHOLD) is None


def test_vy_gate_skips_upswing_fires_only():
    """The #26 fire gate: positive centroid-vy = up-swing pass (skip);
    negative or zero fires; None fires (instrument dropout must not
    starve the bot). Thresholds from the validated record: up-swing
    misses at vy +24..+48 px/s, release hits at vy -28..-52 px/s."""
    from minigames.darts.main import _is_upswing_fire, VY_GATE_MAX
    assert _is_upswing_fire(28)           # up-swing miss signature
    assert _is_upswing_fire(VY_GATE_MAX + 1)
    assert not _is_upswing_fire(-32)      # release-pass hit signature
    assert not _is_upswing_fire(VY_GATE_MAX)
    assert not _is_upswing_fire(None)     # dropout → fire, don't starve


def test_find_celebration_on_real_frames():
    """The streak banner ('...one hundred and EIGHTY!', 4 bullseyes in a
    row) replaced the throwing pose and made the no-pose timeout bail
    mid-game (session 2026-06-10 11:52). Template-matched against the
    captured frame; normal-play frames stay under threshold."""
    from pathlib import Path
    import cv2
    from minigames.darts.detector import find_celebration
    root = Path(__file__).parent.parent
    pos = root / "minigames/darts/assets/monitor/throw_003_115303/post_throw.png"
    neg = root / "minigames/darts/assets/monitor/throw_002_115254/post_throw.png"
    if not (pos.exists() and neg.exists()):
        return  # monitor frames cleaned up — skip
    pos_bgra = cv2.cvtColor(cv2.imread(str(pos)), cv2.COLOR_BGR2BGRA)
    neg_bgra = cv2.cvtColor(cv2.imread(str(neg)), cv2.COLOR_BGR2BGRA)
    is_celeb, conf = find_celebration(pos_bgra)
    assert is_celeb and conf > 0.9
    is_celeb_neg, conf_neg = find_celebration(neg_bgra)
    assert not is_celeb_neg and conf_neg < 0.6


def test_release_pose_search_excludes_the_board():
    """Darts stuck in the board (x ~900+) match the dart-shaft template
    at ~0.60 and were winning the best-match slot over genuine player
    poses (2026-06-10 12:01 stall). The search is left-65% only."""
    from minigames.darts.detector import find_release_pose, _load
    tmpl = _load("release.png")
    th, tw = tmpl.shape[:2]
    frame = np.zeros((572, 960, 4), dtype=np.uint8)
    frame[:, :, :3] = 30
    # Plant an exact template copy on the BOARD side only.
    frame[390:390 + th, 900:900 + tw, :3] = tmpl
    pose, conf = find_release_pose(frame, threshold=0.5)
    assert pose is None  # board-side copy must be invisible to the search
    # Same copy on the player side matches.
    frame2 = np.zeros((572, 960, 4), dtype=np.uint8)
    frame2[:, :, :3] = 30
    frame2[330:330 + th, 410:410 + tw, :3] = tmpl
    pose2, conf2 = find_release_pose(frame2, threshold=0.5)
    assert pose2 is not None and conf2 > 0.9


def test_effective_release_threshold_adapts_during_stall():
    """Per-spawn adaptive threshold: after a pose drought with a credible
    sub-threshold ceiling (the 12:01 stall sat at 0.62-0.66 vs base
    0.70), the effective threshold drops to just under that ceiling —
    bounded below by the noise floor and above by the base."""
    from minigames.darts.main import (
        _effective_release_threshold, MIN_RELEASE_THRESHOLD,
    )
    base = 0.70
    # Normal play: base holds.
    assert _effective_release_threshold(2.0, 0.66, base) == base
    # Stall with a 0.66 ceiling: adapt to 0.63.
    assert abs(_effective_release_threshold(10.0, 0.66, base) - 0.63) < 1e-9
    # Ceiling above base: never adapt upward.
    assert _effective_release_threshold(10.0, 0.95, base) == base
    # Garbage ceiling: stay at base (never chase the noise floor).
    assert _effective_release_threshold(10.0, 0.40, base) == base
    # Floor clamp.
    assert _effective_release_threshold(10.0, 0.59, base) >= MIN_RELEASE_THRESHOLD


def test_aim_fire_decision_matrix():
    """#41 vy-band aim: band fires tagged 'band'; out-of-band passes wait
    within the skip budget then 'fallback'; ε-explore throws fire on any
    valid pass; vy dropout never starves. Units are px/s."""
    from minigames.darts.main import (
        _aim_fire_decision, VY_AIM_LO, VY_AIM_HI, MAX_AIM_SKIPS,
    )
    # In-band → fire as 'band'.
    assert _aim_fire_decision(VY_AIM_LO, 0, False) == (True, "band")
    assert _aim_fire_decision(VY_AIM_HI, 0, False) == (True, "band")
    assert _aim_fire_decision(-28, 1, False) == (True, "band")
    # Out-of-band with budget left → wait.
    assert _aim_fire_decision(-44, 0, False) == (False, None)
    assert _aim_fire_decision(-8, MAX_AIM_SKIPS - 1, False) == (False, None)
    # Budget exhausted → fire as 'fallback'.
    assert _aim_fire_decision(-44, MAX_AIM_SKIPS, False) == (True, "fallback")
    # ε-exploration fires on any valid pass, tagged.
    assert _aim_fire_decision(-52, 0, True) == (True, "explore")
    # Instrument dropout WAITS within the skip budget (2026-06-11:
    # blind fires hit 3/10 post-sprint; the budget prevents starvation).
    assert _aim_fire_decision(None, 0, False) == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS - 1, False) == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS, False) == (True, "fallback")
    # Dropout on an explore poll also waits (don't burn exploration blind).
    assert _aim_fire_decision(None, 0, True) == (False, None)


def test_aim_fire_decision_model_band_takes_precedence():
    """#41 step 3: when the wind-conditioned band is supplied it replaces
    the static one entirely — a vy inside the static band but outside
    the model band waits, and vice versa. The band is an inclusive
    (lo, hi) px/s interval: observed vys land between the model's grid
    points, so membership must be a range check."""
    from minigames.darts.main import (
        _aim_fire_decision, VY_AIM_LO, MAX_AIM_SKIPS,
    )
    band = (-48, -40)
    # Inside model band (outside static) → 'model', including between
    # grid points.
    assert _aim_fire_decision(-44, 0, False, band) == (True, "model")
    assert _aim_fire_decision(-43, 0, False, band) == (True, "model")
    # Inside static band but outside model band → wait.
    assert _aim_fire_decision(VY_AIM_LO, 0, False, band) == (False, None)
    # Budget still applies under the model band.
    assert _aim_fire_decision(VY_AIM_LO, MAX_AIM_SKIPS, False, band) == (True, "fallback")
    # Explore behaves as before regardless of the band; dropout waits
    # within the budget (see test_aim_fire_decision_matrix).
    assert _aim_fire_decision(-8, 0, True, band) == (True, "explore")
    assert _aim_fire_decision(None, 0, False, band) == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS, False, band) == (True, "fallback")


def test_find_game_over_cascade_detects_planted_banner():
    """Coarse-to-fine game-over detection: a frame containing the exact
    template must pass the half-res prefilter AND the full-res confirm.
    Guards the cascade's main hazard — a coarse gate so tight it stops
    real game-over screens from ever reaching the full-res match.
    (Measured: a true banner scores 1.000 at half res vs the 0.7 gate.)"""
    from minigames.darts.detector import _load, find_game_over
    tmpl = _load("game_over.png")
    th, tw = tmpl.shape[:2]
    frame = np.zeros((572, 960, 4), dtype=np.uint8)
    frame[:, :, :3] = 25
    frame[100:100 + th, 200:200 + tw, :3] = tmpl
    is_over, conf = find_game_over(frame)
    assert is_over and conf > 0.95


def test_find_game_over_coarse_exit_on_normal_play():
    """Normal-play frames must exit at the coarse pass and report conf
    0.0 — half-res confs run ~0.1 higher than full-res ones (floor
    0.48-0.54 vs ~0.43), so leaking them would push past the overlay
    probe's `go_conf < 0.5` gate and suppress probe clicks during
    droughts."""
    from pathlib import Path
    import cv2
    from minigames.darts.detector import find_game_over
    root = Path(__file__).parent.parent
    neg = root / "minigames/darts/assets/monitor/throw_002_115254/post_throw.png"
    if not neg.exists():
        return  # monitor frames cleaned up — skip
    frame = cv2.cvtColor(cv2.imread(str(neg)), cv2.COLOR_BGR2BGRA)
    is_over, conf = find_game_over(frame)
    assert not is_over
    assert conf == 0.0


def test_parse_wind_on_archived_states():
    """#41 step 2: speed digits + flow direction from the wind panel.
    Validated against the archived state library (gitignored — skip if
    absent). Empirics fixed the sign: the wind FLOWS along the chevron
    base direction (the sprite likely shows the source); with that
    encoding wind_y vs arc and wind_x vs hit-rate both respond with the
    physically right sign."""
    from pathlib import Path
    import cv2
    from minigames.darts.wind import parse_wind
    root = Path(__file__).parent.parent / "minigames/darts/assets/wind_samples"
    if not root.exists():
        return
    calm = root / "sample_backfill_000.png"
    if calm.exists():
        s, a, wx, wy = parse_wind(cv2.imread(str(calm)))
        assert (s, a, wx, wy) == (0, None, 0.0, 0.0)
    nine = root / "sample_backfill_010.png"
    if nine.exists():
        s, a, wx, wy = parse_wind(cv2.imread(str(nine)))
        assert s == 9
        assert abs((wx**2 + wy**2) ** 0.5 - 9) < 0.01  # speed = vector norm
    three = root / "sample_backfill_007.png"
    if three.exists():
        s, a, wx, wy = parse_wind(cv2.imread(str(three)))
        assert s == 3
        # tip points right => flow is LEFTWARD (headwind): wind_x < 0
        assert wx < -2


def test_parse_wind_handles_garbage():
    import numpy as np
    from minigames.darts.wind import parse_wind
    assert parse_wind(None) == (None, None, None, None)
    blank = np.zeros((50, 136, 3), dtype=np.uint8)
    s, a, wx, wy = parse_wind(blank)
    assert s == 0 and wx == 0.0  # no arrow pixels reads as calm


def test_parse_wind_pink_high_speed_tier():
    """At 10+ mph the game colors the wind UI pink instead of blue
    (first seen 2026-06-10). A blue-only mask read the panel as calm
    and a 21-streak died to an unlogged 10 mph headwind. The sample
    also carries the first wind string with a '0'/'1' digit, which
    exposed the mislabeled 0.png template (see distinctness test)."""
    from pathlib import Path
    import cv2
    from minigames.darts.wind import parse_wind
    sample = (Path(__file__).parent.parent
              / "minigames/darts/assets/wind_samples/sample_205107_012.png")
    if not sample.exists():
        return
    s, a, wx, wy = parse_wind(cv2.imread(str(sample)))
    assert s == 10
    assert 120 < a < 145  # flow down-left: headwind, pressing down
    assert wx < -5 and wy > 5


def test_darts_digit_templates_pairwise_distinct():
    """Bootstrap regression guard: a 2026-06-10 re-bootstrap wrote the
    '1' glyph into 0.png, making every '1' read as '0' (score 15 -> 05).
    match_digit is exact-match over the library, so duplicate templates
    silently shadow each other — the library must be pairwise distinct."""
    from pathlib import Path
    import numpy as np
    from common.score_template_ocr import load_templates
    root = Path(__file__).parent.parent / "minigames"
    darts_templates = load_templates(root / "darts/assets/digit_templates")
    assert sorted(darts_templates) == list(range(10))
    # hoops keeps a partial library (digits collected opportunistically) —
    # hold it to the same distinctness bar without requiring completeness.
    for game in ("darts", "hoops"):
        tpl_dir = root / game / "assets/digit_templates"
        if not tpl_dir.exists():
            continue
        templates = load_templates(tpl_dir)
        digits = sorted(templates)
        for i, a in enumerate(digits):
            for b in digits[i + 1:]:
                ta, tb = templates[a], templates[b]
                assert not (ta.shape == tb.shape and np.array_equal(ta, tb)), \
                    f"{game} templates {a}.png and {b}.png are identical"
