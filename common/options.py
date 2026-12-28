"""Option reading shared by the bots and the one-off scripts.

The launcher starts bots with no CLI args, so every toggle it offers is an
env var; the bots accept either the flag or the env var.
"""
import os
import sys

_ON = ("1", "on", "true", "yes")
_OFF = ("0", "off", "false", "no")


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env toggle. Unset or unrecognised text gives `default`."""
    value = os.environ.get(name, "").strip().lower()
    if default:
        return value not in _OFF
    return value in _ON


def argv_value(name: str, default):
    """Value following `name` in sys.argv, cast to `default`'s type; `default`
    when the option is absent or has no value after it."""
    if name in sys.argv:
        i = sys.argv.index(name) + 1
        if i < len(sys.argv):
            return type(default)(sys.argv[i])
    return default
