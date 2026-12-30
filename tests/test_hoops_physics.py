"""Tests for the hoops physics aim (minigames/hoops/physics.py): the replayed
shots are rows from shots.db where every plausible click delay gives the same
result, so they pin the game's formulas."""
import math
import time

import cv2
import numpy as np
import pytest

from minigames.hoops import physics


def _bob(platform_y, direction, t=0.0):
    """The bob passing platform_y in the given direction at time t."""
    s = max(-1.0, min(1.0, (platform_y - 400) / physics.BOB_AMP))
    phase = math.asin(s) if direction == "down" else math.pi - math.asin(s)
    return physics.Sine(400.0, physics.BOB_AMP, physics.BOB_W, phase - physics.BOB_W * t)


def _points(bob, click_t, hoop_x, hoop_y, delay=0.6, moving_x=False):
    return physics.simulate(*physics.launch(bob, click_t, delay, moving_x), hoop_x, hoop_y, click_t + delay)[0]


@pytest.mark.parametrize("platform_y, direction, hoop_x, hoop_y, made", [
    (303, "up", 640, 336, True),
    (296, "down", 637, 401, True),
    (503, "up", 609, 335, True),
    (479, "down", 694, 529, True),
    (302, "up", 545, 350, False),
    (423, "up", 576, 334, False),
    (503, "down", 603, 352, False),
    (433, "up", 575, 402, False),
])
def test_replays_logged_shots(platform_y, direction, hoop_x, hoop_y, made):
    bob = _bob(platform_y, direction)
    assert (_points(bob, 0.0, physics.still(hoop_x), physics.still(hoop_y)) > 0) == made


@pytest.mark.parametrize("w, amp, span", [
    (physics.BOB_W, physics.BOB_AMP, 1.5),
    (*physics.hoop_x_motion(12), 2.5),
])
def test_fit_sine_predicts_ahead_from_part_of_a_period(w, amp, span):
    truth = physics.Sine(612.0, amp, w, 1.3)
    t0 = 1_800_000_000.0  # time.time() scale
    rng = np.random.default_rng(1)
    samples = [(t0 + t, truth.at(t) + rng.normal(0, 1)) for t in np.arange(0, span, 0.1)]
    fit = physics.fit_sine(samples, w, amp)
    assert fit.rms < 2
    for ahead in (2.0, 5.0, 8.0):
        assert abs(fit.at(t0 + ahead) - truth.at(ahead)) < 6


@pytest.mark.parametrize("x, y", [(575, 300), (600, 420), (664, 400), (739, 400), (739, 560)])
def test_planned_click_survives_100ms_of_timing_error(x, y):
    bob = _bob(400, "down")
    hx, hy = physics.still(x), physics.still(y)
    plan = physics.plan_shot(bob, hx, hy, 0.6, 8.0, 0.6)
    assert plan.margin_s >= 0.1
    assert plan.arrival_x == x
    for late in (-0.1, 0.0, 0.1):
        assert _points(bob, plan.click_at + late, hx, hy) > 0


@pytest.mark.parametrize("score", [10, 15, 25, 35])
def test_planned_click_leads_the_moving_hoop(score):
    bob = _bob(400, "down")
    w, amp = physics.hoop_x_motion(score)
    hx, hy = physics.Sine(660.0, amp, w, 1.0), physics.still(380)
    if score >= 30:
        w, amp = physics.hoop_y_motion(score)
        hy = physics.Sine(400.0, amp, w, 2.0)
    circling = score >= 20
    plan = physics.plan_shot(bob, hx, hy, 0.6, 8.0, 0.6, moving_x=circling)
    assert plan.margin_s >= 0.1
    for late in (-0.08, 0.0, 0.08):
        assert _points(bob, plan.click_at + late, hx, hy, moving_x=circling) > 0
    # The hoop has moved on from where it was at the click.
    assert abs(plan.arrival_x - hx.at(plan.click_at)) > 5


def test_plan_is_none_when_nothing_scores():
    bob = _bob(400, "down")
    assert physics.plan_shot(bob, physics.still(1200), physics.still(400), 0.6, 2.0, 0.6) is None


def test_measure_delay_recovers_the_delay_from_a_flight():
    bob = _bob(350, "up")
    x, y, vy = physics.launch(bob, 0.0, 0.63, False)
    balls = [(x + 21 + 3.9 * n, y + 21 + 32 + vy * n + 0.069 * n * (n + 1) / 2) for n in range(20, 90, 6)]
    assert physics.measure_delay(balls, bob, 0.0) == pytest.approx(0.63, abs=0.01)
    assert physics.measure_delay(balls[:4], bob, 0.0) is None
    assert physics.measure_delay([(bx, by + 40 * (i % 2)) for i, (bx, by) in enumerate(balls)], bob, 0.0) is None


def test_track_ball_to_hoop_centres_the_ball_and_skips_the_rim(tmp_path):
    from minigames.hoops.detector import track_ball_to_hoop
    for i, x in enumerate((220, 300, 380)):
        frame = np.zeros((572, 960, 3), np.uint8)
        cv2.circle(frame, (x, 200), 20, (40, 140, 240), -1)
        cv2.rectangle(frame, (650, 420), (730, 430), (40, 90, 250), -1)  # rim
        cv2.imwrite(str(tmp_path / f"flight_{i:03d}.png"), frame)
    balls = track_ball_to_hoop(tmp_path, 690)
    assert [b[0] for b in balls] == pytest.approx([220, 300, 380], abs=1)
    assert [b[1] for b in balls] == pytest.approx([200] * 3, abs=1)


def test_height_jump_proves_a_make_while_the_hoop_slides():
    from minigames.hoops.make_detection import _respawn_implies_make
    prev = (700, 450)
    assert _respawn_implies_make(prev, (620, 380), False, 12, 0.99)
    assert not _respawn_implies_make(prev, (620, 451), False, 12, 0.99)  # just the slide
    assert not _respawn_implies_make(prev, (620, 380), False, 30, 0.99)  # height moves too


def test_make_after_a_respawn_credited_two_pointer_is_accepted():
    """Live 2026-12-30: 12 -> 14 was credited as +1 from the respawn, then
    14 -> 16 looked like +3 and was logged as a miss."""
    from minigames.hoops.make_detection import _log_shot_result
    crop = np.zeros((10, 20), np.uint8)
    stats = {"makes": 7, "attempts": 7, "session_score": 13, "unread_points": 1}
    assert _log_shot_result(stats, crop, crop, score_before_int=4, score_after_int=16)[0]
    assert (stats["session_score"], stats["unread_points"]) == (16, 0)
    assert not _log_shot_result(stats, crop, crop, score_after_int=19)[0]  # no slack left


def _session(monkeypatch, tmp_path, score, hoop_x):
    """A session that has watched the platform and hoop for 3 s, up to now."""
    from minigames.hoops import main
    from minigames.hoops.shot_log import open_db
    monkeypatch.setattr(main, "PREDICTOR_KIND", "physics")
    now = time.time()
    s = main._Session("2026-01-01T00:00:00", open_db(tmp_path / "shots.db"), {}, None)
    s.window = (0, 0, 960, 572)
    s.stats["session_score"] = score
    s.hoop = main._Hoop(round(hoop_x.at(now)), 400, 0.99, 1.0)
    s.target_set_at = now
    bob = _bob(400, "down", now)
    for i in range(30, -1, -1):
        t = now - i * 0.1
        s.range_samples.append((t, 136, round(bob.at(t))))
        s.hoop_samples.append((t, round(hoop_x.at(t)), 400))
    return main, s, bob


def test_session_waits_for_the_planned_click_and_aims_at_the_arrival(monkeypatch, tmp_path):
    hoop_x = physics.Sine(660.0, *reversed(physics.hoop_x_motion(12)), 0.4)
    main, s, bob = _session(monkeypatch, tmp_path, 12, hoop_x)
    assert s.aiming_by_physics()
    assert s.physics_fire() is None or s.plan.click_at - time.time() < main.PHYSICS_WAIT_CLICK_S
    plan = s.plan
    clock = [plan.click_at - 0.2]
    monkeypatch.setattr(main.time, "time", lambda: clock[0])
    monkeypatch.setattr(main.time, "sleep", lambda d: clock.__setitem__(0, clock[0] + d))
    s.planned_at = clock[0]
    fire = s.physics_fire()
    assert clock[0] == pytest.approx(plan.click_at)
    assert abs(fire.py - bob.at(plan.click_at)) < 6
    assert s.target.target_source == "physics"
    assert s.hoop.x == round(plan.arrival_x)
    assert _points(bob, plan.click_at, hoop_x, physics.still(400), delay=physics.DEFAULT_DELAY_S) > 0


def test_session_keeps_watching_until_the_motion_is_known(monkeypatch, tmp_path):
    main, s, _ = _session(monkeypatch, tmp_path, 12, physics.still(660))
    while len(s.hoop_samples) > 10:
        s.hoop_samples.popleft()  # 1 s of a hoop that slides
    assert s.physics_fire() is None and s.plan is None
    s.window = (0, 0, 1280, 750)
    assert not s.aiming_by_physics()  # constants don't fit this window
