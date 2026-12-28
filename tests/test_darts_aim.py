"""Tests for the darts aim decision and the calm-air A/B selector (#48).

vy units: px/s (see minigames.darts.stripe_model). The A/B alternates the
static calm-air band against the wind-conditioned model in calm wind only,
tagged band_ab/model_ab so a powered band-vs-model comparison can later
accumulate under the same conditions.
"""
from minigames.darts.main import (
    CALM_WIND_MAX,
    EXPLORE_EVERY_N,
    MAX_AIM_SKIPS,
    RED_CHAIN_FOR_LIFE,
    VY_AIM_HI,
    VY_AIM_LO,
    VY_NOISE_MAX_PX_S,
    _aim_fire_decision,
    _calm_ab_arm,
    _describe_band,
    _is_noise_vy,
    _next_red_streak,
)


# --- _calm_ab_arm: deterministic calm-air split ---

def test_calm_ab_split_is_even_with_explore_throws_left_out():
    """Any 16 throws in a row hold two explore throws and 7 of each arm."""
    arms = [_calm_ab_arm(idx, 0.0, (-44, -16), idx % EXPLORE_EVERY_N == 0) for idx in range(1, 65)]
    for start in range(len(arms) - 15):
        window = arms[start:start + 16]
        assert (window.count("band"), window.count("model"), window.count(None)) == (7, 7, 2)


def test_calm_ab_alternates():
    """The arms alternate throw by throw and are reconstructable from
    throw_idx alone."""
    band = (-44, -16)
    assert _calm_ab_arm(0, 0.0, band, False) == "band"
    assert _calm_ab_arm(1, 0.0, band, False) == "model"
    assert _calm_ab_arm(2, 0.0, band, False) == "band"
    assert _calm_ab_arm(3, 0.0, band, False) == "model"
    assert _calm_ab_arm(4, 1.0, band, False) == "band"
    assert _calm_ab_arm(5, 1.0, band, False) == "model"
    # Pure + deterministic: identical args always pick the same arm, so a
    # throw's arm is stable across its multiple aiming polls.
    assert _calm_ab_arm(2, 0.0, band, False) == _calm_ab_arm(2, 0.0, band, False)


def test_calm_ab_inactive_at_or_above_calm_cut():
    """At/above CALM_WIND_MAX the A/B is off — the windy regime keeps the
    validated model path (#41) untouched."""
    band = (-44, -16)
    assert _calm_ab_arm(2, CALM_WIND_MAX, band, False) is None
    assert _calm_ab_arm(3, CALM_WIND_MAX + 5, band, False) is None
    # Just below the cut is still calm.
    assert _calm_ab_arm(2, CALM_WIND_MAX - 0.5, band, False) == "band"


def test_calm_ab_inactive_without_model_or_wind_or_on_explore():
    band = (-44, -16)
    assert _calm_ab_arm(2, 0.0, None, False) is None    # no model band fitted
    assert _calm_ab_arm(2, None, band, False) is None   # wind unparsed
    assert _calm_ab_arm(2, 0.0, band, True) is None      # exploration throw


# --- _aim_fire_decision: A/B arms fire/skip on their OWN band ---

def test_band_ab_fires_only_inside_static_band():
    """The band arm checks the static [-32,-20] band, not the model band:
    a vy that the (wide) model band would admit must not fire band_ab."""
    band = (-60, -8)  # wide model band that would otherwise admit vy=-12
    assert _aim_fire_decision(VY_AIM_LO, 0, False, band, "band") == (True, "band_ab")
    assert _aim_fire_decision(-28, 0, False, band, "band") == (True, "band_ab")
    assert _aim_fire_decision(VY_AIM_HI, 0, False, band, "band") == (True, "band_ab")
    assert _aim_fire_decision(-12, 0, False, band, "band") == (False, None)


def test_model_ab_fires_only_inside_model_band():
    """The model arm checks the model band, not the static band: a vy in
    the static band but outside the model band must not fire model_ab."""
    band = (-44, -36)  # narrow model band excluding the static [-32,-20]
    assert _aim_fire_decision(-40, 0, False, band, "model") == (True, "model_ab")
    assert _aim_fire_decision(-24, 0, False, band, "model") == (False, None)


def test_model_ab_needs_a_model_band():
    """Defensive: 'model' arm with no model band can't fire as model_ab."""
    assert _aim_fire_decision(-32, 0, False, None, "model") == (False, None)


def test_ab_arms_still_respect_the_skip_budget():
    """An out-of-band vy at the skip ceiling fires as 'fallback' (not the
    A/B tag) so the bot never starves — keeps the tags honest: only clean
    in-band fires carry band_ab/model_ab."""
    band = (-44, -36)
    assert _aim_fire_decision(-12, MAX_AIM_SKIPS, False, band, "band") == (True, "fallback")
    assert _aim_fire_decision(-12, MAX_AIM_SKIPS, False, band, "model") == (True, "fallback")
    # Tight boundary: one below the ceiling still waits, one above still
    # fires as fallback (never with an _ab tag).
    assert _aim_fire_decision(-12, MAX_AIM_SKIPS - 1, False, band, "band") == (False, None)
    assert _aim_fire_decision(-12, MAX_AIM_SKIPS + 1, False, band, "model") == (True, "fallback")


def test_explore_overrides_the_ab_arm():
    """Exploration fires on any valid pass regardless of the A/B arm, so
    the vy->outcome surface keeps getting sampled outside both bands."""
    band = (-44, -36)
    assert _aim_fire_decision(-12, 0, True, band, "band") == (True, "explore")
    assert _aim_fire_decision(-12, 0, True, band, "model") == (True, "explore")
    # ...but explore still needs a vy reading: explore + vy=None consumes
    # the skip budget rather than firing blind, and never tags an _ab.
    assert _aim_fire_decision(None, 0, True, band, "band") == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS, True, band, "model") == (True, "fallback")


# --- tag separability: the A/B's whole premise ---

def test_same_input_yields_distinct_organic_vs_ab_tags():
    """The A/B rests on the tags being separable in darts.db: the SAME
    (vy, model_band) must log 'model' organically but 'model_ab' under the
    model arm and 'band_ab' under the band arm. A regression that
    conflated these would silently corrupt the comparison with no other
    test catching it."""
    band = (-44, -20)
    vy = -30  # inside the model band AND inside the static [-32,-20] band
    assert _aim_fire_decision(vy, 0, False, band, None) == (True, "model")
    assert _aim_fire_decision(vy, 0, False, band, "model") == (True, "model_ab")
    assert _aim_fire_decision(vy, 0, False, band, "band") == (True, "band_ab")


# --- _aim_fire_decision: organic (non-A/B) paths unchanged ---

def test_model_path_unchanged_when_not_ab():
    band = (-44, -20)
    assert _aim_fire_decision(-32, 0, False, band, None) == (True, "model")
    assert _aim_fire_decision(-10, 0, False, band, None) == (False, None)


def test_static_band_path_when_no_model():
    assert _aim_fire_decision(VY_AIM_LO, 0, False, None, None) == (True, "band")
    assert _aim_fire_decision(VY_AIM_HI, 0, False, None, None) == (True, "band")
    assert _aim_fire_decision(0, 0, False, None, None) == (False, None)


def test_vy_none_consumes_skip_budget():
    """No vy reading: don't fire until the budget is exhausted (2026-06-11
    rule — blind fires hit ~3/10)."""
    band = (-44, -20)
    assert _aim_fire_decision(None, 0, False, band, None) == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS, False, band, None) == (True, "fallback")
    # Same under an A/B arm — a None vy never produces an _ab tag.
    assert _aim_fire_decision(None, 0, False, band, "band") == (False, None)
    assert _aim_fire_decision(None, MAX_AIM_SKIPS, False, band, "model") == (True, "fallback")


# --- _is_noise_vy: motion-mask spike rejection (logs 2026-06-17) ---

def test_noise_vy_rejects_implausible_magnitudes_either_direction():
    """A |vy| beyond the ceiling is the mask latching a non-arm object,
    not a release pass — caught in both directions (the -1303 px/s spike
    that broke a 31-streak fired because it passed the vy<=0 gate)."""
    assert _is_noise_vy(-1303) is True
    assert _is_noise_vy(VY_NOISE_MAX_PX_S + 1) is True
    assert _is_noise_vy(-(VY_NOISE_MAX_PX_S + 1)) is True


def test_noise_vy_passes_every_observed_sane_fire():
    """All 574 logged fires sit at |vy| <= 112 px/s; the ceiling must not
    reject any of them (no historical false reject), including the static
    aim band and the p99.5 boundary."""
    assert _is_noise_vy(VY_AIM_LO) is False        # -32
    assert _is_noise_vy(VY_AIM_HI) is False         # -20
    assert _is_noise_vy(-112) is False              # p99.5 sane max
    assert _is_noise_vy(112) is False
    assert _is_noise_vy(VY_NOISE_MAX_PX_S) is False  # boundary is inclusive-pass
    # None (no centroid this poll) is not noise — handled by the skip budget.
    assert _is_noise_vy(None) is False


# --- _next_red_streak: consecutive-bullseye chain (#56) ---

def test_red_streak_counts_only_consecutive_bullseyes():
    """Increments on a confirmed bullseye, reaching the +1-life threshold
    at RED_CHAIN_FOR_LIFE in a row."""
    s = 0
    for _ in range(RED_CHAIN_FOR_LIFE):
        s = _next_red_streak(s, 1)
    assert s == RED_CHAIN_FOR_LIFE


def test_red_streak_breaks_on_non_red_hit_miss_or_unknown():
    """A non-red hit (bullseye=0), a miss, or an unreadable score
    (bullseye=None) all reset the chain — distinct from the any-hit
    streak, and conservative when the score can't be confirmed."""
    assert _next_red_streak(2, 0) == 0       # green/yellow/gray hit
    assert _next_red_streak(2, None) == 0    # score OCR dropped
    # Rebuilds cleanly after a break.
    assert _next_red_streak(0, 1) == 1
    assert _next_red_streak(1, 1) == 2


def test_describe_band_names_the_band_the_pass_was_held_against():
    static = f"[{VY_AIM_LO},{VY_AIM_HI}] px/s"
    model_aim = ((-48, -40), -44, 2.5)
    assert _describe_band(None, None) == f"band {static}"
    assert _describe_band(model_aim, "band") == f"band_ab {static}"
    assert _describe_band(model_aim, None) == "model band [-48,-40] px/s (best vy=-44, ev=2.50)"
    assert _describe_band(model_aim, "model").startswith("model_ab band [-48,-40]")
