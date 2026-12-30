"""Tests for the darts physics aim (minigames/darts/physics.py). The replayed
throws are flights from the recordings: tip positions in window px."""
import time

import cv2
import numpy as np
import pytest

import minigames.darts.main as darts
from minigames.darts import physics as P
from minigames.darts.shot_log import open_db

T0 = 1_800_000_000.0  # time.time() scale
PLATFORM = (300, 340)


def _swing(hits, phase=0.0):
    amp, speed = P.swing_motion(hits)
    return P.Swing(amp, speed, phase, 0.0, hits)


@pytest.mark.parametrize("hits, amp, per_second", [(0, 38, 97.5), (25, 44.8, 165.75), (125, 50.1, 265.4)])
def test_swing_gets_wider_and_faster(hits, amp, per_second):
    assert P.swing_motion(hits) == pytest.approx((amp, per_second), rel=0.01)


def test_fit_swing_predicts_ahead_from_part_of_a_swing():
    truth = _swing(30, 77.0)
    rng = np.random.default_rng(1)
    t = np.arange(0, 0.45, 0.02)
    fit = P.fit_swing([(T0 + x, truth.at(x) + rng.normal(0, 0.5)) for x in t], 30)
    assert fit.rms < 1
    ahead = np.array([1.0, 2.0, 3.0])
    assert np.abs(fit.at(T0 + ahead) - truth.at(ahead)).max() < 1.5


def test_a_wrong_hit_count_shows_in_the_fit():
    truth = _swing(40)
    samples = [(T0 + x, truth.at(x)) for x in np.arange(0, 1.5, 0.02)]
    assert P.fit_swing(samples, 40).rms < 0.3 < 2.5 < P.fit_swing(samples, 5).rms


@pytest.mark.parametrize("y, hits, ring", [
    (150, 0, 0), (150, 10, None), (220, 25, 1), (220, 26, None), (280, 99, 2), (324, 99, 3), (370, 99, 2),
    (420, 0, 1), (500, 9, 0), (100, 0, None), (540, 0, None),
])
def test_ring_at(y, hits, ring):
    assert P.ring_at(y, hits) == ring


@pytest.mark.parametrize("hits", [0, 12, 40, 100])
@pytest.mark.parametrize("wind", [(0.0, 0.0), (9.0, 4.0), (6.0, -8.0)])
def test_planned_throw_scores(hits, wind):
    """Landing 5ms early or late still scores, and on time it is the middle."""
    swing = _swing(hits, 200.0)
    plan = P.plan_throw(swing, PLATFORM, wind, 0.0, 360 / swing.speed, 0.015)
    lands = P.landing_heights(PLATFORM, swing.at(plan.click_at + 0.015 + np.array([-0.005, 0.0, 0.005])), wind)
    rings = [P.ring_at(float(y), hits) for y in lands]
    assert rings[1] == 3 and None not in rings


def test_wind_down_lands_lower():
    calm, down, up = (P.landing_heights(PLATFORM, np.array([-10.0]), (0.0, w))[0] for w in (0.0, 8.0, -8.0))
    assert up < calm < down


def test_flight_gives_back_the_angle_and_the_delay():
    swing = _swing(20, -37.0)
    clicked = 0.3
    angle = float(swing.at(clicked + 0.02))
    xs, ys = P.fly(PLATFORM, angle, (5.0, 3.0))
    tips = [(float(x), float(y)) for x, y in zip(xs[10:105:8, 0], ys[10:105:8, 0])]
    thrown = P.fit_throw(tips, PLATFORM, (4.5, 3.4))  # the panel is a little off
    assert thrown.angle == pytest.approx(angle, abs=0.3)
    assert thrown.height == pytest.approx(P.landing_heights(PLATFORM, np.array([angle]), (5.0, 3.0))[0], abs=3)
    assert P.measure_delay(swing, clicked, thrown.angle) == pytest.approx(0.02, abs=0.004)


def test_paths_that_are_not_a_dart_are_rejected():
    assert P.fit_throw([(450 + 30 * k, 300 + 40 * (k % 2)) for k in range(10)], PLATFORM, (0.0, 0.0)) is None
    assert P.fit_throw([(450, 300)], PLATFORM, (0.0, 0.0)) is None


def test_measure_delay_is_none_at_the_turn_of_the_swing():
    swing = _swing(20, 90.0)  # at its lowest point at t=0
    assert P.measure_delay(swing, 0.0, float(swing.at(0.0))) is None


def _scene(angle):
    """A drawn window: the platform and the held dart's tip at `angle`."""
    img = np.zeros((572, 960, 3), np.uint8)
    plank = cv2.imread(str(P._PLATFORM))
    x, y = PLATFORM[0] + P._TEMPLATE_DX, PLATFORM[1] + P._TEMPLATE_DY
    img[y:y + plank.shape[0], x:x + plank.shape[1]] = plank
    a = np.radians(angle + P.TIP_TILT)
    tip = PLATFORM[0] + P._PIVOT_X + 60 * np.cos(a), PLATFORM[1] + P._PIVOT_Y + 60 * np.sin(a)
    cv2.circle(img, (round(tip[0]), round(tip[1])), 3, (200, 200, 200), -1)
    return img


@pytest.mark.parametrize("angle", [-60, -20, 15])
def test_reads_platform_and_arm(angle):
    img = _scene(angle)
    assert P.find_platform(img)[0] == PLATFORM
    assert P.read_arm(img, PLATFORM) == pytest.approx(angle, abs=1.5)
    assert P.read_arm(np.zeros_like(img), PLATFORM) is None
    assert P.find_platform(np.zeros_like(img))[0] is None


@pytest.mark.parametrize("angle", [-55, 0, 40])
def test_wind_blows_the_way_the_arrow_points(angle):
    img = np.zeros((572, 960, 3), np.uint8)
    a = np.radians(angle)
    along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([580, 61])
    light, dark = (255, 230, 90), (255, 140, 0)  # BGR: the head is paler than the tail
    head = [c + 18 * along, c + 14 * across, c - 14 * across]
    tail = [c + 6 * across, c - 6 * across, c - 18 * along - 6 * across, c - 18 * along + 6 * across]
    cv2.fillPoly(img, [np.rint(tail).astype(np.int32)], dark)
    cv2.fillPoly(img, [np.rint(head).astype(np.int32)], light)
    wx, wy = P.read_wind(img, 7)
    assert np.hypot(wx, wy) == pytest.approx(6.5)
    assert np.degrees(np.arctan2(wy, wx)) == pytest.approx(angle, abs=8)
    assert P.read_wind(img, 0) == (0.0, 0.0)
    assert P.read_wind(img, None) is None
    assert P.read_wind(np.zeros_like(img), 7) is None


# --- in the bot ------------------------------------------------------------

@pytest.fixture
def bot(monkeypatch, tmp_path):
    """A bot aiming by physics at a drawn arm that swings on a fake clock."""
    now = [T0]
    truth = _swing(0, 40.0 - P.swing_motion(0)[1] * T0 % 360)

    class Clock:
        time = staticmethod(lambda: now[0])

        @staticmethod
        def sleep(s):
            now[0] += s

    db = open_db(tmp_path / "darts.db")
    b = darts.DartsRun("s", db, None, None, [], aiming_since=T0, last_pose_time=T0, drought_start=T0)
    for name, value in {
        "AIM": "physics", "time": Clock, "MONITOR_MODE": False, "MONITOR_FLIGHT": False,
        "parse_wind": lambda crop: (0, None, 0.0, 0.0), "crop_wind": lambda frame: None,
        "capture_region_gray": lambda *a: None, "get_region": lambda *a: None,
        "click": lambda x, y: b.clicks.append(now[0]),
        "grab_region": lambda *a: b.after,
    }.items():
        monkeypatch.setattr(darts, name, value)
    b.clicks, b.now, b.truth, b.after = [], now, truth, _scene(0)
    yield b
    db.close()


BOUNDS = (0, 0, 960, 572)


def _watch(bot, seconds, scene=None):
    end = bot.now[0] + seconds
    while bot.now[0] < end and not bot.clicks:
        frame = _scene(float(bot.truth.at(bot.now[0]))) if scene is None else scene
        if not bot.aim_by_physics(BOUNDS, frame, bot.now[0]):
            return False
        bot.now[0] += 0.03
    return True


def test_bot_clicks_when_the_dart_will_hit_red(bot):
    assert _watch(bot, 6.0)
    assert len(bot.clicks) == 1
    lands = P.landing_heights(PLATFORM, bot.truth.at(np.array([bot.clicks[0] + P.DEFAULT_DELAY_S])), (0.0, 0.0))[0]
    assert P.ring_at(float(lands), 0) == 3
    row = bot.throw_db.execute("SELECT aim_mode, hit, aim_board_y FROM throws").fetchone()
    assert row[:2] == ("physics", 0)  # the platform stayed: a miss
    assert row[2] == pytest.approx(P.RED_Y, abs=20)
    assert bot.arm_samples == [] and bot.makes == 0


def test_a_moved_platform_is_a_hit(bot):
    bot.after = np.roll(_scene(0), 25, axis=1)
    _watch(bot, 6.0)
    assert (bot.makes, bot.throw_db.execute("SELECT hit FROM throws").fetchone()) == (1, (1,))


@pytest.mark.parametrize("why", ["model aim", "window size", "no arm", "wind unread", "patience"])
def test_other_aim_takes_over(bot, monkeypatch, why):
    bounds, frame, at = BOUNDS, _scene(0), T0
    if why == "model aim":
        monkeypatch.setattr(darts, "AIM", "model")
    elif why == "window size":
        bounds = (0, 0, 1280, 720)
    elif why == "no arm":
        frame = np.zeros_like(frame)
    elif why == "wind unread":
        monkeypatch.setattr(darts, "parse_wind", lambda crop: (None, None, None, None))
    else:
        at = T0 + darts.PHYSICS_PATIENCE_S + 1
    assert not bot.aim_by_physics(bounds, frame, at)
    assert bot.clicks == []


def test_a_swing_that_does_not_fit_is_not_thrown(bot):
    assert _watch(bot, 3.0, _scene(-20))  # an arm that stands still
    assert bot.clicks == []
