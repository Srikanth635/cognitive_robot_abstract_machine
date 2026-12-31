"""
Bounds that a system works out hold whatever was decided before, and only ever make it
more careful.
"""

from dataclasses import dataclass, field

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator_oo import Bound, By, Guard, Says

from .conftest import NUMBER, SPEED, WAY, Told

CARE = "it is brittle"


@dataclass(eq=False, kw_only=True)
class MadeGuard(Guard):
    """
    Works out what the test has it work out.
    """

    name: str = "mechanics"
    topics: tuple = ("speed",)
    found: list = field(default_factory=list)

    def bounds(self, *, topic, step):
        if isinstance(self.found, Exception):
            raise self.found
        return [Bound(guard=self, topic=topic, **each) for each in self.found]


@pytest.fixture
def guarded(make_kitchen):
    """
    :return: Makes a kitchen in which a model finds 0.2 for the speed.
    """

    def made(*found, is_on=True, **more):
        guard = MadeGuard(
            found=[{"words": "worked out"} | each for each in found],
            switched_on=frozenset({"speed"} if is_on else ()),
        )
        kitchen = make_kitchen(guards=[guard], **more)
        kitchen.materials.says["care"] = [{"words": CARE}]
        kitchen.model.means = [(CARE, SPEED, Says.TAKE_CARE, False, None)]
        kitchen.model.numbers = {SPEED: (0.2, ())}
        return kitchen

    return made


def test_a_number_is_lowered_to_the_bound_and_says_what_it_was(guarded):
    decision = guarded({"about": SPEED, "most": 0.1}).prepared().decisions[SPEED]
    assert decision.number == 0.1 and decision.settled_by is By.BOUND
    assert decision.earlier.number == 0.2
    assert decision.rests_on == decision.beside
    assert "worked out" in decision.because and "0.2" in decision.because


def test_a_number_that_keeps_to_the_bound_stays(guarded):
    decision = guarded({"about": SPEED, "most": 0.3}).prepared().decisions[SPEED]
    assert (decision.number, decision.settled_by) == (0.2, By.REASONING)
    assert decision.earlier is None and len(decision.beside) == 1


def test_a_number_that_nobody_minded_is_held_to_it_too(guarded):
    kitchen = guarded({"about": SPEED, "most": 0.1})
    kitchen.model.means = []
    decision = kitchen.prepared().decisions[SPEED]
    assert decision.number == 0.1 and decision.earlier.settled_by is By.USUAL


def test_a_number_from_an_earlier_step_is_held_to_it_too(guarded):
    kitchen = guarded(is_on=False)
    assert kitchen.prepared().decisions[SPEED].number == 0.2
    (guard,) = kitchen.coordinator.guards
    guard.switched_on = frozenset({"speed"})
    guard.found = [{"words": "worked out", "about": SPEED, "most": 0.1}]
    decision = kitchen.prepared().decisions[SPEED]
    assert decision.number == 0.1 and decision.earlier.is_known


def test_the_number_that_is_kept_for_later_steps_is_the_one_before_the_bound(guarded):
    kitchen = guarded({"about": SPEED, "most": 0.1})
    kitchen.prepared()
    assert [each.number for each in kitchen.coordinator.experience.numbers] == [0.2]


@pytest.mark.parametrize(("most", "number"), [(0.0, 0.01), (5.0, 0.2)])
def test_it_stays_within_what_the_action_can_have(guarded, most, number):
    decision = guarded({"about": SPEED, "most": most}).prepared().decisions[SPEED]
    assert decision.number == number


def test_the_strictest_bound_counts(guarded):
    kitchen = guarded(
        {"about": SPEED, "most": 0.15},
        {"about": SPEED, "most": 0.05},
        {"about": SPEED, "most": 0.1},
    )
    decision = kitchen.prepared().decisions[SPEED]
    assert decision.number == 0.05
    assert [each.most for each in decision.rests_on] == [0.05]


def test_what_is_switched_off_only_stands_beside_the_decision(guarded):
    kitchen = guarded({"about": SPEED, "most": 0.1}, is_on=False)
    decision = kitchen.prepared().decisions[SPEED]
    assert (decision.number, decision.settled_by) == (0.2, By.REASONING)
    assert [each.most for each in decision.beside] == [0.1]


def test_no_question_mentions_it(guarded):
    kitchen = guarded({"about": SPEED, "most": 0.1})
    kitchen.prepared()
    assert not any("mechanics" in each.text for each in kitchen.model.asked)


def test_what_nobody_can_tell_changes_nothing(guarded):
    kitchen = guarded({"about": SPEED, "worth_measuring": ("weight",)})
    decision = kitchen.prepared().decisions[SPEED]
    assert decision.number == 0.2 and not decision.beside[0].counts


def test_a_way_that_is_needed_is_added_with_its_number(guarded):
    kitchen = guarded(
        {"about": WAY, "is_needed": True}, {"about": NUMBER, "least": 2.0}
    )
    kitchen.can_wait()
    decisions = kitchen.prepared().decisions
    assert decisions[WAY].value is True and decisions[WAY].settled_by is By.BOUND
    assert decisions[WAY].earlier.value is False
    assert decisions[NUMBER].number == 2.0


def test_a_way_is_needed_although_a_system_is_against_it(guarded):
    kitchen = guarded({"about": WAY, "is_needed": True})
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": "the hand gets tired"}]
    kitchen.model.means.append(("tired", WAY, Says.AGAINST, False, None))
    assert kitchen.prepared().decisions[WAY].value is True


def test_a_system_that_breaks_is_noted_and_the_step_goes_on(guarded):
    kitchen = guarded()
    kitchen.coordinator.guards[0].found = ValueError("no such thing")
    step = kitchen.prepared()
    assert step.decisions[SPEED].number == 0.2 and step.is_ready
    assert "no such thing" in step.not_worked_out["speed"]


def test_it_is_as_much_a_hypothesis_as_what_it_rests_on(guarded):
    guess = Told(words="it bears little", said_by="a model")
    kitchen = guarded({"about": SPEED, "most": 0.1, "original": guess})
    (behind,) = kitchen.prepared().decisions[SPEED].rests_on
    assert behind.said_by == "a model" and behind.is_hypothesis


def test_bounds_can_be_asked_for_like_everything_else(guarded):
    kitchen = guarded({"about": SPEED, "most": 0.1})
    kitchen.prepared()
    bound = variable(Bound, domain=kitchen.coordinator.stored)
    assert len(entity(bound).where(bound.most < 0.2).tolist()) == 1


# %% what is no field of an action


def test_what_is_only_worked_out_is_set(guarded):
    step = guarded({"about": "press", "sets": 12.0}).prepared()
    assert step.settings["press"].number == 12.0
    assert step.settings["press"].settled_by is By.BOUND
    assert step.is_ready


def test_what_is_uncertain_is_set_and_settled_by_nobody(guarded):
    step = guarded(
        {"about": "press", "sets": 12.0, "warning": "it may break"}
    ).prepared()
    setting = step.settings["press"]
    assert setting.number == 12.0 and setting.settled_by is By.NOBODY
    assert "it may break" in setting.because and step.is_ready


def test_what_does_harm_in_any_case_holds_the_step_back(guarded):
    step = guarded({"about": "press", "forbids": True}).prepared()
    setting = step.settings["press"]
    assert setting.settled_by is By.CARE and not setting.is_made
    assert not step.is_ready


def test_nothing_is_set_by_what_is_switched_off(guarded):
    step = guarded({"about": "press", "forbids": True}, is_on=False).prepared()
    assert step.settings == {} and step.is_ready
