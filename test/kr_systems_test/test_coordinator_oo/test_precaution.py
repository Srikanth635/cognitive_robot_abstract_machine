"""
A system that breaks could have warned, so nothing goes on as if nobody had to mind
anything. What was decided before is held against the world once more.
"""

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator_oo import Broken, By, IfSystemBreaks, OpenWay, Says

from .conftest import SPEED, WAY
from .test_guarding import CARE, guarded  # noqa: F401  it is a fixture

GONE = RuntimeError("the file is gone")


@pytest.fixture
def careful(guarded):  # noqa: F811
    """
    :return: Makes a kitchen in which 0.05 is careful, and a model finds 0.2.
    """

    def made(*found, **more):
        kitchen = guarded(*found, **more)
        kitchen.careful_most = 0.05
        return kitchen

    return made


def with_a_way(kitchen, *, is_careful=True):
    """
    Adds a way that no system asks for.
    """
    kitchen.ways = [OpenWay(name=WAY, words="slower", is_careful=is_careful)]
    kitchen.model.experts[WAY] = "causes"
    kitchen.model.asks.append((WAY, "causes / risks"))
    return kitchen


# %% when it breaks while everything is decided


def test_a_warning_system_that_breaks_makes_everything_careful(careful):
    kitchen = with_a_way(careful())
    kitchen.causes.says["risks"] = GONE
    step = kitchen.prepared()
    speed, way = step.decisions[SPEED], step.decisions[WAY]
    assert (speed.number, speed.settled_by) == (0.05, By.PRECAUTION)
    assert speed.earlier.number == 0.2 and "the file is gone" in speed.because
    assert way.is_added is True and way.settled_by is By.PRECAUTION
    assert not any(each.is_risk_known for each in step.decisions.values())
    assert step.is_ready


def test_a_way_that_is_not_careful_is_not_added(careful):
    kitchen = with_a_way(careful(), is_careful=False)
    kitchen.causes.says["risks"] = GONE
    way = kitchen.prepared().decisions[WAY]
    assert way.is_added is False and not way.is_risk_known


def test_a_guard_that_breaks_makes_everything_careful_that_it_bounds(careful):
    kitchen = careful()
    kitchen.coordinator.guards[0].found = GONE
    speed = kitchen.prepared().decisions[SPEED]
    assert speed.number == 0.05 and not speed.is_risk_known


def test_what_is_careful_already_stays_and_is_marked(careful):
    kitchen = careful()
    kitchen.model.numbers = {SPEED: (0.02, ())}
    kitchen.causes.says["risks"] = GONE
    speed = kitchen.prepared().decisions[SPEED]
    assert (speed.number, speed.settled_by) == (0.02, By.REASONING)
    assert not speed.is_risk_known


def test_a_guard_that_is_switched_off_or_a_system_that_never_warns_can_break(careful):
    kitchen = careful(is_on=False)
    kitchen.coordinator.guards[0].found = GONE
    kitchen.places.says["usual"] = GONE
    step = kitchen.prepared()
    assert step.broken == [] and step.decisions[SPEED].number == 0.2


def test_that_a_system_has_nothing_to_say_is_no_break(careful):
    step = careful().prepared()
    assert step.broken == []
    assert all(each.is_risk_known for each in step.decisions.values())


def test_the_robot_can_be_told_to_hold_still_instead(careful):
    kitchen = careful(if_a_system_breaks=IfSystemBreaks.HOLD_STILL)
    assert kitchen.prepared().is_ready
    kitchen.causes.says["risks"] = GONE
    step = kitchen.prepared()
    assert not step.is_ready and "causes broke" in step.holds_still_because


def test_what_broke_can_be_queried(careful):
    kitchen = careful()
    kitchen.causes.says["risks"] = GONE
    kitchen.prepared()
    broken = variable(Broken, domain=kitchen.coordinator.stored)
    (found,) = entity(broken).where(broken.system == "causes").tolist()
    assert found.topic == "risks" and SPEED in found.concerned


# %% right before the robot moves


def rechecked(kitchen, step):
    """
    Looks once more, with the model at hand.
    """
    with kitchen.coordinator.asking(kitchen.model, most=30):
        step.recheck()


def test_a_bound_that_changed_counts_right_before_the_step(careful):
    kitchen = careful({"about": SPEED, "most": 0.3})
    step = kitchen.prepared()
    assert step.decisions[SPEED].number == 0.2
    kitchen.coordinator.guards[0].found[0]["most"] = 0.05
    step.recheck()
    assert step.decisions[SPEED].number == 0.05
    kitchen.coordinator.guards[0].found[0]["most"] = 0.3
    step.recheck()
    assert step.decisions[SPEED].number == 0.2


def test_a_step_that_is_forbidden_by_now_is_not_ready_any_more(careful):
    kitchen = careful()
    step = kitchen.prepared()
    kitchen.coordinator.guards[0].found = [
        {"words": "it breaks", "about": "press", "forbids": True}
    ]
    step.recheck()
    assert not step.is_ready


def test_a_new_warning_counts_right_before_the_step(careful):
    kitchen = careful()
    kitchen.materials.says["care"] = []
    step = kitchen.prepared()
    assert step.decisions[SPEED].number == 0.4
    kitchen.materials.says["care"] = [{"words": CARE}]
    rechecked(kitchen, step)
    assert step.decisions[SPEED].number == 0.2


def test_a_new_warning_can_rule_out_what_was_chosen(careful):
    kitchen = careful()
    step = kitchen.prepared()
    assert step.decisions["goal"].value == "shelf"
    kitchen.causes.says["risks"] = [{"words": "the shelf is loose"}]
    kitchen.model.means.append(("loose", "shelf", Says.AGAINST, True, None))
    rechecked(kitchen, step)
    assert step.decisions["goal"].value == "ledge"


def test_a_new_warning_that_nobody_can_read_holds_the_robot_back(careful):
    kitchen = careful()
    step = kitchen.prepared()
    kitchen.causes.says["risks"] = [{"words": "something else could go wrong"}]
    step.recheck()
    assert not step.is_ready


def test_what_breaks_only_then_keeps_what_was_said_before(careful):
    kitchen = careful({"about": SPEED, "most": 0.03})
    step = kitchen.prepared()
    assert step.decisions[SPEED].number == 0.03
    kitchen.coordinator.guards[0].found = GONE
    kitchen.materials.says["care"] = GONE
    step.recheck()
    speed = step.decisions[SPEED]
    assert speed.number == 0.03 and not speed.is_risk_known
    assert [each.words for each in step.said if each.expert is kitchen.materials] == [
        CARE
    ]


def test_what_works_again_is_listened_to(careful):
    kitchen = careful()
    kitchen.causes.says["risks"] = GONE
    step = kitchen.prepared()
    kitchen.causes.says["risks"] = []
    step.recheck()
    assert step.decisions[SPEED].number == 0.2 and step.decisions[SPEED].is_risk_known


def test_nothing_is_decided_or_asked_anew_if_nothing_changed(careful):
    kitchen = careful({"about": SPEED, "most": 0.1})
    step = kitchen.prepared()
    decided, asked = [*kitchen.coordinator.decisions], len(kitchen.model.asked)
    rechecked(kitchen, step)
    assert kitchen.coordinator.decisions == decided
    assert len(kitchen.model.asked) == asked
