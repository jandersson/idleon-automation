"""Tests for common/options.py — env toggles and argv options."""
import sys

import pytest

from common.options import argv_value, env_flag


@pytest.mark.parametrize("raw,default,expected", [
    ("1", False, True), (" TRUE ", False, True), ("yes", False, True), ("on", False, True),
    ("0", False, False), ("", False, False), ("maybe", False, False),
    ("0", True, False), ("Off", True, False), ("no", True, False),
    ("", True, True), ("maybe", True, True), ("1", True, True),
])
def test_env_flag(monkeypatch, raw, default, expected):
    monkeypatch.setenv("IDLEON_TEST_FLAG", raw)
    assert env_flag("IDLEON_TEST_FLAG", default) is expected


@pytest.mark.parametrize("default", [True, False])
def test_env_flag_unset_gives_default(monkeypatch, default):
    monkeypatch.delenv("IDLEON_TEST_FLAG", raising=False)
    assert env_flag("IDLEON_TEST_FLAG", default) is default


def test_argv_value_casts_to_the_defaults_type(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--frame", "12", "--session", "2026-05-24", "--last"])
    assert argv_value("--frame", 8) == 12
    assert argv_value("--session", "") == "2026-05-24"
    assert argv_value("--absent", 3.5) == 3.5
    assert argv_value("--last", 7) == 7  # nothing after it
