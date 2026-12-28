"""FlapPolicy: the flap decision shared by the live bot and the simulator."""
from minigames.catching.controller import ECHO_SUPPRESS_S, Dynamics
from minigames.catching.main import COAST_S, FLAP_MARGIN, MIN_CLICK_INTERVAL, FlapPolicy

PLAY_H = 185
# Hoop whose leading edge is 30px ahead of a fly at x=256: inside launch range.
NEAR_GAP = (60, 100, 286, 303)


def _decide(policy, now, fly_y, vy=20, gap=None, target_y=90):
    return policy.decide(now, 256, fly_y, vy, gap, target_y, PLAY_H)


def test_hand_tuned_launch_starts_a_coast_that_suppresses_hover():
    policy = FlapPolicy()
    assert _decide(policy, 10.0, 90, gap=NEAR_GAP) == (True, "timed", True)
    policy.clicked(10.0, is_launch=True)
    # Same geometry again: no second launch, and no hover flap while coasting.
    assert _decide(policy, 10.2, 90, gap=NEAR_GAP) == (False, "coast", False)
    assert _decide(policy, 10.0 + COAST_S, 90, gap=NEAR_GAP) == (True, "timed", True)


def test_blocked_launch_does_not_start_a_coast():
    policy = FlapPolicy()
    policy.clicked(10.0)
    now = 10.0 + MIN_CLICK_INTERVAL / 2
    flap, _, is_launch = _decide(policy, now, 90, gap=NEAR_GAP)
    assert flap and is_launch and not policy.can_click(now)
    assert policy.coast_until <= now


def test_floor_rescue_beats_the_coast():
    policy = FlapPolicy()
    policy.clicked(10.0, is_launch=True)
    assert _decide(policy, 10.2, PLAY_H - 5, vy=150) == (True, "floor", False)


def test_hover_margin_only_applies_to_the_hand_tuned_path():
    dyn = Dynamics(gravity=388.0, flap_vy=-185.0, approach_speed=78.0)
    below = 90 + FLAP_MARGIN // 2
    assert _decide(FlapPolicy(), 10.0, below)[:2] == (False, "hover")
    assert _decide(FlapPolicy(dyn), 10.0, below)[:2] == (True, "hover")


def test_planner_without_a_ring_hovers_but_not_on_the_flap_echo():
    dyn = Dynamics(gravity=388.0, flap_vy=-185.0, approach_speed=78.0)
    policy = FlapPolicy(dyn, planner=True)
    policy.clicked(10.0)
    assert _decide(policy, 10.0 + ECHO_SUPPRESS_S / 2, 95) == (False, "hover", False)
    assert _decide(policy, 10.0 + ECHO_SUPPRESS_S, 95) == (True, "hover", False)
