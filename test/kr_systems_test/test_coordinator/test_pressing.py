"""
What becomes of the press and of the closing speed where a simulation knows forces.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from coraplex.plans.plan_transformation import PlanRewriting  # noqa: E402
from coraplex.robot_plans.plan_transformations import (  # noqa: E402
    CloseFingersToObjectWidth,
    LetContactCarryTheBodies,
)
from cramph.data_types import LifeCycleValue  # noqa: E402

from kr_systems.coordinator import By, Decision  # noqa: E402
from kr_systems.coordinator.cram import SettingName  # noqa: E402
from kr_systems.coordinator.cram.grasping import pressing as module  # noqa: E402
from kr_systems.coordinator.cram.grasping.closing import CloseToWidthAsFastAsDecided  # noqa: E402
from kr_systems.coordinator.cram.grasping.pressing import PressesAsDecided  # noqa: E402


@pytest.fixture
def asked(monkeypatch):
    """
    :return: What the hand was asked for, in its order.
    """
    asked = []

    class Hand:
        def __init__(self, **about):
            pass

        def press_at_most(self, *, press):
            asked.append(press)

        def press_as_before(self):
            asked.append("as before")

    monkeypatch.setattr(module, "SimulatedHand", Hand)
    return asked


def ticked(*, press, state=LifeCycleValue.RUNNING):
    node = SimpleNamespace(
        life_cycle_state=state, arm=SimpleNamespace(end_effector=None)
    )
    settings = {}
    if press is not None:
        settings[SettingName.PRESS] = Decision(
            step=None,
            field=SettingName.PRESS,
            number=press,
            settled_by=By.BOUND,
            because="worked out",
        )
    one = SimpleNamespace(
        follower=SimpleNamespace(node=node), step=SimpleNamespace(settings=settings)
    )
    PressesAsDecided(one=one, simulation=None).after_tick(executor=None)


def test_the_hand_presses_as_decided_while_it_picks_up(asked):
    ticked(press=5.0)
    assert asked == [5.0]


def test_what_was_set_for_another_thing_does_not_stay(asked):
    ticked(press=None)
    assert asked == ["as before"]


def test_nothing_is_set_after_the_action(asked):
    ticked(press=5.0, state=LifeCycleValue.SUCCEEDED)
    assert asked == []


def test_the_closing_of_coraplex_is_replaced_with_its_squeeze():
    others = LetContactCarryTheBodies()
    rewriting = PlanRewriting(
        transformations=[CloseFingersToObjectWidth(squeeze=0.02), others]
    )
    context = SimpleNamespace(require_extension=lambda *, extension_type: rewriting)
    CloseToWidthAsFastAsDecided.take_over(executor=SimpleNamespace(context=context))
    (closing, other) = rewriting.transformations
    assert isinstance(closing, CloseToWidthAsFastAsDecided) and other is others
    assert closing.squeeze == 0.02
