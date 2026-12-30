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


def _swing(hits, phase=0.0, tick=0.007):
    amp, speed = P.swing_motion(hits)
    return P.Swing(amp, speed, phase, 0.0, hits, tick)


def _shown(swing, t):
    """The arm as the game shows it: still for a tick, then a jump."""
    return swing.at(swing.tick + P.TICK_S * np.rint((t - swing.tick) / P.TICK_S))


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


@pytest.mark.parametrize("hits", [0, 30, 150, 600])
def test_fit_swing_finds_the_ticks(hits):
    """An arm that stands still between ticks: where they are, and the angle
    of each one seconds later."""
    truth = _swing(hits, 77.0, tick=0.0034)
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.010, 0.017, 60))
    fit = P.fit_swing([(T0 + x, _shown(truth, x) + rng.normal(0, 0.15)) for x in t], hits)
    assert fit.rms < 0.3
    off = (fit.tick - T0 - truth.tick + P.TICK_S / 2) % P.TICK_S - P.TICK_S / 2
    assert abs(off) < 0.004
    ticks = np.arange(100, 200) * P.TICK_S
    assert np.abs(fit.at(fit.tick + ticks) - truth.at(fit.tick - T0 - off + ticks)).max() < 1.0


def test_a_wrong_hit_count_shows_in_the_fit():
    truth = _swing(40)
    samples = [(T0 + x, _shown(truth, x)) for x in np.arange(0, 1.5, 0.017)]
    assert P.fit_swing(samples, 40).rms < 0.3 < darts.PHYSICS_MAX_RMS_DEG < P.fit_swing(samples, 5).rms


@pytest.mark.parametrize("y, hits, ring", [
    (150, 0, 0), (150, 10, None), (220, 25, 1), (220, 26, None), (280, 99, 2), (324, 99, 3), (370, 99, 2),
    (420, 0, 1), (500, 9, 0), (100, 0, None), (540, 0, None),
])
def test_ring_at(y, hits, ring):
    assert P.ring_at(y, hits) == ring


@pytest.mark.parametrize("hits", [0, 12, 40, 100, 300, 800])
@pytest.mark.parametrize("wind", [(0.0, 0.0), (9.0, 4.0), (6.0, -8.0)])
def test_planned_throw_hits_red_wherever_the_click_lands_in_its_tick(hits, wind):
    swing = _swing(hits, 200.0)
    plan = P.plan_throw(swing, PLATFORM, wind, 0.0, max(3.0, 360 / swing.speed), 0.021)
    landed = plan.click_at + 0.021 + np.array([-0.009, 0.0, 0.009])
    lands = P.landing_heights(PLATFORM, _shown(swing, landed), wind)
    assert [P.ring_at(float(y), hits) for y in lands] == [3, 3, 3]


def test_wind_down_lands_lower():
    calm, down, up = (P.landing_heights(PLATFORM, np.array([-10.0]), (0.0, w))[0] for w in (0.0, 8.0, -8.0))
    assert up < calm < down


def test_flight_gives_back_the_angle_and_the_delay():
    swing = _swing(20, -37.0)
    clicked = 0.3
    angle = float(_shown(swing, clicked + 0.02))
    xs, ys = P.fly(PLATFORM, angle, (5.0, 3.0))
    tips = [(float(x), float(y)) for x, y in zip(xs[10:105:8, 0], ys[10:105:8, 0])]
    thrown = P.fit_throw(tips, PLATFORM, (4.5, 3.4))  # the panel is a little off
    assert thrown.angle == pytest.approx(angle, abs=0.3)
    assert thrown.height == pytest.approx(P.landing_heights(PLATFORM, np.array([angle]), (5.0, 3.0))[0], abs=3)
    assert P.measure_delay(swing, clicked, thrown.angle) == pytest.approx(0.027)  # to the middle of that tick
    assert P.measure_delay(swing, clicked, float(_shown(swing, clicked + 0.04))) == pytest.approx(0.047)


def test_paths_that_are_not_a_dart_are_rejected():
    assert P.fit_throw([(450 + 30 * k, 300 + 40 * (k % 2)) for k in range(10)], PLATFORM, (0.0, 0.0)) is None
    assert P.fit_throw([(450, 300)], PLATFORM, (0.0, 0.0)) is None


def test_measure_delay_is_none_when_two_ticks_or_none_have_the_angle():
    swing = _swing(20, 90.0)  # at its lowest point at t=0
    assert P.measure_delay(swing, 0.0, float(swing.at(0.0))) is None
    assert P.measure_delay(_swing(200), 0.0, float(_swing(200).at(0.017))) is None  # halfway two ticks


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


def _panel(speed, angle, hearts=False, hue=None):
    """A window with the wind panel drawn from the game's own pieces."""
    img = np.zeros((572, 960, 3), np.uint8)
    arrow = cv2.imread(str(P._ARROW))
    if hue is not None:
        hsv = cv2.cvtColor(arrow, cv2.COLOR_BGR2HSV)
        hsv[hsv[..., 2] > 125, 0] = hue
        arrow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    y0, y1, x0, x1 = P._ARROW_BOX
    turn = cv2.getRotationMatrix2D((26, 26), P._ARROW_POINTS - angle, 1)
    img[y0:y1, x0:x1] = cv2.warpAffine(arrow, turn, arrow.shape[1::-1])
    x = 497
    for d in str(speed):
        digit = cv2.imread(str(P._DIGITS / f"{d}.png"))
        img[P._DIGITS_TOP:P._DIGITS_TOP + digit.shape[0], x:x + digit.shape[1]] = digit
        x += digit.shape[1] + 1
    if hearts:
        img[P._HEARTS_TOP:P._HEARTS_TOP + 13, 485:] = (0, 0, 230)
    return img


@pytest.mark.parametrize("hearts", [False, True])
@pytest.mark.parametrize("speed, angle, hue", [(3, -60, None), (6, 0, None), (9, 35, None), (10, 80, 150), (14, 28, 150), (25, -20, 8)])
def test_wind_blows_the_way_the_arrow_points(speed, angle, hue, hearts):
    wx, wy = P.read_wind(_panel(speed, angle, hearts, hue))
    assert np.hypot(wx, wy) == pytest.approx(speed - 0.5)
    assert np.degrees(np.arctan2(wy, wx)) == pytest.approx(angle, abs=2)


def test_no_arrow_is_calm_and_an_unreadable_panel_is_none():
    assert P.read_wind(np.zeros((572, 960, 3), np.uint8)) == (0.0, 0.0)
    img = _panel(8, 20)
    img[P._DIGITS_TOP:P._DIGITS_TOP + 9, 485:555] = 0
    assert P.read_wind(img) is None
    img = _panel(20, -60)
    img[:, 555:608] = 0  # a speed without an arrow is not calm
    assert P.read_wind(img) is None


def test_counts_the_hits_of_a_running_game():
    truth = _swing(73, 10.0)
    rng = np.random.default_rng(2)
    samples = [(T0 + x, _shown(truth, x) + rng.normal(0, 0.15)) for x in np.arange(0, 5, 0.017)]
    assert P.count_hits(samples, 200).hits == 73
    assert P.count_hits([(T0 + x, 30 * (k % 2)) for k, x in enumerate(np.arange(0, 5, 0.03))], 80) is None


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
        "crop_wind": lambda frame: None,
        "window_covered_by": lambda title, bounds: None,
        "capture_region_gray": lambda *a: None, "get_region": lambda *a: None,
        "click": lambda x, y: b.clicks.append(now[0]),
        "grab_region": lambda *a: b.after,
    }.items():
        monkeypatch.setattr(darts, name, value)
    b.clicks, b.now, b.truth, b.after = [], now, truth, _scene(0)
    yield b
    db.close()


BOUNDS = (0, 0, 960, 572)


def _watch(bot, seconds, scene=None, step=0.013):
    end = bot.now[0] + seconds
    while bot.now[0] < end and not bot.clicks:
        frame = _scene(float(_shown(bot.truth, bot.now[0]))) if scene is None else scene
        if not bot.aim_by_physics(BOUNDS, frame, bot.now[0]):
            return False
        bot.now[0] += step
    return True


def test_bot_clicks_when_the_dart_will_hit_red(bot):
    assert _watch(bot, 6.0)
    assert len(bot.clicks) == 1
    thrown_at = bot.clicks[0] + P.DEFAULT_DELAY_S
    lands = P.landing_heights(PLATFORM, _shown(bot.truth, np.array([thrown_at])), (0.0, 0.0))[0]
    assert P.ring_at(float(lands), 0) == 3
    from_middle = (thrown_at - bot.truth.tick + P.TICK_S / 2) % P.TICK_S - P.TICK_S / 2
    assert abs(from_middle) < 0.005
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
        monkeypatch.setattr(P, "read_wind", lambda bgr: None)
    else:
        at = T0 + darts.PHYSICS_PATIENCE_S + 1
    assert not bot.aim_by_physics(bounds, frame, at)
    assert bot.clicks == []


def test_waits_while_a_notice_covers_the_thrower(bot):
    covered = _scene(0)
    covered[PLATFORM[1] - 60:, PLATFORM[0] - 40:PLATFORM[0] + 200] = 40
    bot.throws_taken = 1
    assert _watch(bot, 25.0, covered, step=5.0)  # past the patience for the older aim
    assert bot.clicks == []
    assert _watch(bot, 6.0)
    assert len(bot.clicks) == 1
    bot.clicks.clear()
    assert not _watch(bot, darts.PHYSICS_HIDDEN_S + 5, covered, step=5.0)  # not forever
    assert bot.clicks == []


def test_orange_wind_reaches_the_log_and_the_older_aim():
    speed, _, wind_x, wind_y = darts._read_wind_panel(_panel(20, -45, hearts=True, hue=8))
    assert speed == 20
    assert (wind_x, wind_y) == pytest.approx((-14.1, 14.1), abs=0.5)


def test_logged_wind_keeps_the_older_readers_terms():
    row = darts._wind_columns((13.5 * np.cos(0.5), 13.5 * np.sin(0.5)))
    assert row["wind_speed"] == 14 and row["wind_x"] < 0 and row["wind_y"] < 0
    assert darts._wind_columns((0.0, 0.0)) == {"wind_speed": 0, "wind_angle_deg": None, "wind_x": 0.0, "wind_y": 0.0}


def test_a_hit_that_leaves_the_platform_in_place_still_counts(bot, monkeypatch):
    monkeypatch.setattr(darts, "capture_region_gray", lambda *a: np.zeros((9, 9), np.uint8))
    monkeypatch.setattr(darts, "_crop_score", lambda *a: np.zeros((9, 9), np.uint8))
    monkeypatch.setattr(darts, "score_changed", lambda *a, **k: (True, 21.0))
    monkeypatch.setattr(darts, "read_throw_score", lambda *a: {"score_increment": 3, "stripe_color": "green", "bullseye": 0})
    _watch(bot, 6.0)
    assert bot.makes == 1


def test_waits_while_another_window_is_in_front(bot, monkeypatch, capsys):
    covered_until = T0 + 60
    monkeypatch.setattr(darts, "window_covered_by", lambda title, bounds: "Claude" if bot.now[0] < covered_until else None)
    monkeypatch.setattr(darts, "check_failsafe", lambda: None)
    bot.arm_samples.append((T0, 0.0))
    assert bot.wait_until_uncovered(BOUNDS)
    assert bot.now[0] >= covered_until and bot.arm_samples == []
    assert min(bot.last_pose_time, bot.aiming_since, bot.drought_start) >= covered_until  # not taken for game over
    assert "'Claude' is in front of the game" in capsys.readouterr().out
    assert not bot.wait_until_uncovered(BOUNDS)


def test_counts_misses_in_a_row(bot):
    for changed in (False, False, True, False, False, False):
        bot._count_result(changed, 0.0)
    assert bot.misses_in_a_row == 3


def test_joins_a_running_game(bot):
    bot.truth = _swing(73, 40.0 - P.swing_motion(73)[1] * T0 % 360)
    _watch(bot, 12.0)
    assert len(bot.clicks) == 1 and bot.makes == pytest.approx(73, abs=2)
    thrown_at = bot.clicks[0] + P.DEFAULT_DELAY_S
    lands = P.landing_heights(PLATFORM, _shown(bot.truth, np.array([thrown_at])), (0.0, 0.0))[0]
    assert P.ring_at(float(lands), 73) == 3


@pytest.mark.parametrize("scene, clicks", [("thrower", 0), ("popup", 1)])
def test_blind_clicks_only_when_the_thrower_is_covered(bot, monkeypatch, scene, clicks):
    monkeypatch.setattr(darts, "find_celebration", lambda frame: (False, 0.0))
    monkeypatch.setattr(darts, "_save_diagnostic", lambda *a: None)
    frame = _scene(0) if scene == "thrower" else np.zeros((572, 960, 3), np.uint8)
    poll = darts.Poll(BOUNDS, frame, 0.0, None, 0.0, T0, None, 0, None)
    bot._dismiss_overlay(poll, darts.UNKNOWN_OVERLAY_PROBE_AFTER_S + 1)
    assert len(bot.clicks) == clicks


def test_a_swing_that_does_not_fit_is_not_thrown(bot):
    assert _watch(bot, 3.0, _scene(-20))  # an arm that stands still
    assert bot.clicks == []
