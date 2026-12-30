"""Tests for the darts main loop, played on scripted polls: no screen, no
clicks, a fake clock and a throwaway DB."""
import dataclasses
import sqlite3
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

import minigames.darts.main as darts
from minigames.darts.shot_log import open_db

FRAME = np.zeros((572, 960, 4), dtype=np.uint8)
UP, RELEASE, OUT_OF_BAND = 30, -28, -90  # centroid_vy: up-swing, in the static band, too fast for it


@pytest.fixture(autouse=True)
def older_aim(monkeypatch):
    monkeypatch.setattr(darts, "AIM", "model")


class Script:
    """Feeds the loop one (seconds since the last poll, conf, vy, pose_y)
    per tick, then the game-over screen."""

    def __init__(self, monkeypatch, tmp_path, polls, end=None):
        self.polls, self.end, self.i = polls, end, -1
        self.now = time.time()
        self.events = []  # ("click", when) / ("poll", threw) / ("print", text)
        self.db_path = tmp_path / "darts.db"
        for name, value in {
            "time": SimpleNamespace(time=lambda: self.now, sleep=lambda s: None),
            "datetime": SimpleNamespace(now=lambda: datetime.fromtimestamp(self.now)),
            "THROW_DB_PATH": self.db_path,
            "LOGS_DIR": tmp_path / "logs",
            "DIAGNOSTICS_DIR": tmp_path / "diagnostics",
            "MONITOR_MODE": False,
            "fit_regime_models": lambda rows: None,
            "current_code_commit": lambda root: None,
            "commit_file_if_changed": lambda *a: self.events.append(("git", None)),
            "check_failsafe": lambda: None,
            "get_bounds": lambda title: (0, 0, 960, 572),
            "window_covered_by": lambda title, bounds: None,
            "grab_region": lambda *a: FRAME,
            "get_region": lambda *a: None,
            "capture_region_gray": lambda *a: None,
            "crop_wind": lambda frame: None,
            "load_wind_samples": lambda: [],
            "find_game_over": self.next_poll,
            "find_celebration": lambda frame: (False, 0.0),
            "find_release_pose": lambda frame, threshold: ((400, self.polls[self.i][3]), self.polls[self.i][1]),
            "click": self.click,
        }.items():
            monkeypatch.setattr(darts, name, value)
        monkeypatch.setattr(darts, "print", lambda *a: self.events.append(("print", a[0])), raising=False)
        monkeypatch.setattr(darts.ArmTracker, "update", lambda tracker, now, bgr: (300, 200, self.polls[self.i][2]))
        log_poll, new_bot = darts.log_poll, darts.DartsRun

        def on_script_clock(*a):
            bot = new_bot(*a)
            for f in dataclasses.fields(bot):
                if f.default_factory is time.time:
                    setattr(bot, f.name, self.now)
            return bot
        monkeypatch.setattr(darts, "DartsRun", on_script_clock)

        def logged(*a, threw, **k):
            self.events.append(("poll", threw))
            log_poll(*a, threw=threw, **k)
        monkeypatch.setattr(darts, "log_poll", logged)

    def next_poll(self, frame):
        self.i += 1
        if self.i == len(self.polls):
            if self.end:
                raise self.end
            return True, 0.97
        self.now += self.polls[self.i][0]
        return False, 0.0

    def click(self, x, y):
        self.events.append(("click", self.now))
        self.now += 5  # a slow click must not leak into fired_at

    def rows(self, sql):
        db = sqlite3.connect(self.db_path)
        try:
            return db.execute(sql).fetchall()
        finally:
            db.close()

    def clicks(self):
        return [when for kind, when in self.events if kind == "click"]


@pytest.mark.parametrize("end", [None, KeyboardInterrupt(), RuntimeError("crash")], ids=["game over", "ctrl-c", "crash"])
def test_every_exit_keeps_the_polls_since_the_last_throw(monkeypatch, tmp_path, end):
    script = Script(monkeypatch, tmp_path, [(0.25, 0.5, None, 300)] * 3, end)
    if end:
        with pytest.raises(type(end)):
            darts.run()
    else:
        darts.run()
    assert script.rows("SELECT COUNT(*) FROM polls") == [(3,)]
    assert script.events[-1] == ("git", None)  # after the DB is written and closed


def test_db_closes_when_the_last_commit_fails(monkeypatch, tmp_path):
    calls = []

    def commit():
        calls.append("commit")
        raise sqlite3.OperationalError("disk full")

    Script(monkeypatch, tmp_path, [])
    monkeypatch.setattr(darts, "open_db", lambda path: SimpleNamespace(commit=commit, close=lambda: calls.append("close")))
    monkeypatch.setattr(darts, "_fit_ev_model", lambda db: None)
    monkeypatch.setattr(darts, "commit_file_if_changed", lambda *a: calls.append("git"))
    with pytest.raises(sqlite3.OperationalError):
        darts.run()
    assert calls == ["commit", "close", "git"]


def _drought(conf):
    """8s of polls peaking at `conf`: the next poll gets the threshold
    adapted to it."""
    return [(0.25, conf, None, 300)] * 32


def test_skipped_pass_leaves_the_threshold_adapted(monkeypatch, tmp_path):
    """A spawn that peaks at 0.66: the up-swing clears the adapted 0.63
    and is skipped, the release pass 250ms later must still be able to
    fire. The throw then puts the full threshold back."""
    script = Script(monkeypatch, tmp_path, _drought(0.66) + [
        (0.25, 0.66, UP, 300), (0.25, 0.65, RELEASE, 300),
        (0.25, 0.6, None, 300), (0.25, 0.66, RELEASE, 300)])
    darts.run()
    assert len(script.clicks()) == 1
    assert script.rows("SELECT release_conf, aim_mode FROM throws") == [(0.65, "band")]


def test_skip_at_the_full_threshold_restarts_the_drought(monkeypatch, tmp_path):
    script = Script(monkeypatch, tmp_path, _drought(0.66) + [(0.25, 0.75, UP, 300), (0.25, 0.65, RELEASE, 300)])
    darts.run()
    assert script.clicks() == []


@pytest.mark.parametrize("best, conf, y", [(0.585, 0.563, 38), (0.611, 0.611, 300)], ids=["scenery", "held pose"])
def test_skip_on_a_still_image_restarts_the_drought(monkeypatch, tmp_path, best, conf, y):
    """Scenery and a held player pose score the same in every poll. Once
    the threshold has adapted below that, they must not count as pass
    after pass until the skip budget is gone and the bot throws blind."""
    script = Script(monkeypatch, tmp_path, _drought(best) + [(0.1, conf, OUT_OF_BAND, y)] * 6)
    darts.run()
    assert script.clicks() == []


def test_celebration_restarts_the_drought(monkeypatch, tmp_path):
    script = Script(monkeypatch, tmp_path, _drought(0.66) + [(0.25, 0.66, RELEASE, 300)])
    monkeypatch.setattr(darts, "find_celebration", lambda frame: (script.i == 30, 0.9))
    darts.run()
    assert len(script.clicks()) == 1  # on the banner
    assert script.rows("SELECT COUNT(*) FROM throws") == [(0,)]


def test_adapted_skip_still_restarts_the_bail_timer(monkeypatch, tmp_path):
    """The bail timer counts from the last match of any kind, not from
    the start of the threshold's drought."""
    script = Script(monkeypatch, tmp_path, _drought(0.66) + [(0.25, 0.66, UP, 300)] + [(1.0, 0.3, None, 300)] * 30)
    monkeypatch.setattr(darts, "MAX_OVERLAY_PROBE_CLICKS", 0)
    monkeypatch.setattr(darts, "save_frame", lambda *a: None)
    darts.run()
    after_skip = script.i - 32
    assert after_skip == darts.GAME_OVER_NO_POSE_SEC + 1  # the first poll past the timeout


def test_click_comes_before_the_poll_row_and_the_log_line(monkeypatch, tmp_path):
    script = Script(monkeypatch, tmp_path, [(0.25, 0.8, RELEASE, 300)])
    darts.run()
    click = next(i for i, (kind, _) in enumerate(script.events) if kind == "click")
    assert not any("Release pose" in str(text) or kind == "poll" for kind, text in script.events[:click])
    assert script.events[click + 1] == ("poll", 1)
    assert script.events[click + 2][1].startswith("Release pose at (400,300), conf=0.80")
    fired_at = datetime.fromtimestamp(script.clicks()[0]).isoformat(timespec="seconds")
    assert script.rows("SELECT fired_at FROM throws") == [(fired_at,)]


def test_match_streak_counts_skipped_polls(monkeypatch, tmp_path):
    script = Script(monkeypatch, tmp_path, [
        (0.25, 0.8, UP, 296), (0.25, 0.8, OUT_OF_BAND, 304), (0.25, 0.8, RELEASE, 310),  # third match in a row
        (0.25, 0.8, RELEASE, 320),                                                       # first after a throw
        (0.25, 0.8, UP, 330), (0.25, 0.4, None, 340), (0.25, 0.8, RELEASE, 350),         # first after a gap
    ])
    darts.run()
    assert script.rows("SELECT match_streak_len_before_fire, prev_match_y FROM throws ORDER BY id") == [
        (3, 304), (1, None), (1, None)]


@pytest.mark.parametrize("wind, text", [
    ((None, None, None, None), "unreadable"), ((0, None, 0.0, 0.0), "calm"), ((9, 0.0, 9.0, 0.0), "9 mph @ +0°")])
def test_wind_change_line_tells_unreadable_from_calm(monkeypatch, tmp_path, capsys, wind, text):
    monkeypatch.setattr(darts, "crop_wind", lambda frame: frame)
    monkeypatch.setattr(darts, "parse_wind", lambda crop: wind)
    db = open_db(tmp_path / "darts.db")
    bot = darts.DartsRun("s", db, None, None, [])
    bot.announce_wind_change(np.zeros((9, 9, 3), np.uint8))
    bot.announce_wind_change(np.full((9, 9, 3), 90, np.uint8))
    db.close()
    assert f"changed (diff=90.0): {text}" in capsys.readouterr().out


def test_five_misses_in_a_row_stop_the_physics_aim(monkeypatch, tmp_path):
    monkeypatch.setattr(darts, "AIM", "physics")

    def miss(bot, bounds, frame, seen_at):
        bot._count_result(False, 0.0)
        return True
    monkeypatch.setattr(darts.DartsRun, "aim_by_physics", miss)
    script = Script(monkeypatch, tmp_path, [(0.25, 0.5, None, 300)] * 20)
    darts.run()
    assert script.i == darts.MAX_MISSES_IN_A_ROW - 1
    assert any("The game is still open" in str(text) for kind, text in script.events if kind == "print")
