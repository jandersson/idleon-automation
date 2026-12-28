"""hoops-observe: one watched click has to end up as one row in the shot DB."""
import numpy as np
import pytest

from minigames.hoops import observe
from minigames.hoops.shot_log import (
    fetch_clean_trajectories, fetch_clean_trajectories_vy, fetch_makes, fetch_shots,
    fetch_vy_labeled, open_db,
)

FRAME = np.zeros((540, 960, 4), np.uint8)


@pytest.fixture
def scores(monkeypatch):
    """Stand-ins for the screen. The list holds the score readings, in order.
    The timer stays a threading.Timer (without the wait), so the row is
    written from a second thread as in a live session."""
    readings = []
    monkeypatch.setattr(observe, "get_bounds", lambda title: (0, 0, 960, 540))
    monkeypatch.setattr(observe, "capture_region_gray", lambda *a: np.zeros((8, 8), np.uint8))
    monkeypatch.setattr(observe, "read_score", lambda crop: readings.pop(0))
    monkeypatch.setattr(observe, "POST_SHOT_COOLDOWN", 0)
    return readings


def _click(db):
    timers = []
    observe._make_handler(db, "2026-01-01T00:00:00", "abc123", timers)(1, 480, 270, FRAME)
    for timer in timers:
        timer.join(timeout=5)


def test_watched_make_is_logged_and_reaches_no_predictor(tmp_path, monkeypatch, scores):
    monkeypatch.setattr(observe, "find_rim", lambda frame: ((700, 400), 0.97, 1.05))
    monkeypatch.setattr(observe, "find_platform", lambda frame: ((136, 430), 0.9))
    scores += [3, 4]
    path = tmp_path / "shots.db"
    db = open_db(path)
    _click(db)
    rows = db.execute(
        'SELECT session_started, shot_idx, hoop_x, hoop_y, hoop_conf, platform_x, platform_y, '
        '"offset", required_direction, made, score_before_int, score_after_int, '
        'score_increment, code_commit, source FROM shots'
    ).fetchall()
    db.close()
    assert rows == [("2026-01-01T00:00:00", 1, 700, 400, 0.97, 136, 430,
                     30, "any", 1, 3, 4, 1, "abc123", "human")]

    db = open_db(path)  # reopening fills in clean_make, which fetch_makes filters on
    assert db.execute("SELECT clean_make FROM shots").fetchall() == [(1,)]
    for direction in ("up", "down"):
        for fetch in (fetch_makes, fetch_shots, fetch_clean_trajectories, fetch_clean_trajectories_vy):
            assert fetch(db, direction) == []
    assert fetch_vy_labeled(db) == []
    db.close()


def test_handler_unpacks_what_the_detectors_return(tmp_path, scores):
    """The detectors themselves on an empty frame: the click is skipped, not lost
    to an exception (find_rim gained a third value on 2026-05-10)."""
    scores += [None]
    db = open_db(tmp_path / "shots.db")
    _click(db)
    assert db.execute("SELECT COUNT(*) FROM shots").fetchone() == (0,)
    db.close()
