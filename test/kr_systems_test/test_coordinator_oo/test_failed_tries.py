"""
What did not work in a try is kept with the reason, and something else is taken next.
"""

import json

import pytest
from kr_systems.knowledge_core import Standing, StandingOf
from krrood.entity_query_language.factories import entity, set_of, variable

from kr_systems.coordinator_oo import (
    By,
    Cause,
    Decision,
    FailedValue,
    KnownNumber,
    Rather,
    RestsOn,
    Trouble,
    WentWrong,
)

from .conftest import PHYSICS, ROBOT, SPEED, Kitchen

STUCK = WentWrong(trouble=Trouble.NOT_CARRIED_OUT, movement="MoveGripper")


def slowly(kitchen, number=0.02):
    """
    Has the model ask for a careful speed.
    """
    kitchen.materials.says["care"] = [{"words": "what hits the shelf hard breaks"}]
    kitchen.model.means = [("breaks", SPEED, "take care", True, None)]
    kitchen.model.numbers = {SPEED: (number, ())}


def prepared(kitchen, *, is_in_simulation=True, **more):
    """
    :return: A step that is ready to be tried.
    """
    step = kitchen.step(**more)
    step.is_in_simulation = is_in_simulation
    with kitchen.coordinator.asking(kitchen.model, most=30):
        step.prepare()
    return step


def fails(kitchen, step, *, source=PHYSICS, rather=Rather.HIGHER, asking=True):
    """
    Has the speed fail in a try.
    """
    cause = Cause(
        decision=step.decisions[SPEED],
        went_wrong=STUCK,
        rather=rather,
        because="the fingers did not begin to move",
    )
    if not asking:
        return step.learn_from_try(worked=False, source=source, causes=[cause])
    with kitchen.coordinator.asking(kitchen.model, most=30):
        return step.learn_from_try(worked=False, source=source, causes=[cause])


def test_the_model_hears_what_failed_and_may_not_repeat_it(kitchen):
    slowly(kitchen)
    step = prepared(kitchen)
    kitchen.model.numbers = {SPEED: (0.1, ())}
    (failed,) = fails(kitchen, step)
    decision = step.decisions[SPEED]
    assert decision.number == 0.1 and decision.settled_by is By.REASONING
    assert decision.earlier.number == 0.02 and failed in decision.rests_on
    asked = kitchen.model.asked[-1].text
    assert "0.02 m/s failed once in simulation with forces" in asked
    assert "could not be carried out during MoveGripper" in asked


def test_a_model_that_insists_is_not_followed(kitchen):
    slowly(kitchen)
    step = prepared(kitchen)
    fails(kitchen, step)
    decision = step.decisions[SPEED]
    assert decision.settled_by is By.FAILED_TRY
    assert decision.number == pytest.approx(0.02 + 0.1 * 0.39)


def test_without_a_model_it_goes_further_with_every_failure(kitchen):
    slowly(kitchen)
    step, numbers = prepared(kitchen), []
    for _ in range(6):
        fails(kitchen, step, asking=False)
        numbers.append(step.decisions[SPEED].number)
        if numbers[-1] is None:
            break
    found = [each for each in numbers if each is not None]
    assert found == sorted({*found}) and found[-1] == 0.4, "each only once"
    assert numbers[-1] is None and not step.is_ready, "nothing is left"


def test_it_is_right_away_something_else_in_the_next_step(kitchen):
    slowly(kitchen)
    first = prepared(kitchen)
    kitchen.model.numbers = {SPEED: (0.1, ())}
    fails(kitchen, first)
    asked = len(kitchen.model.asked)
    second = prepared(kitchen)
    assert second.decisions[SPEED].number == 0.1 and second.decisions[SPEED].is_known
    assert len(kitchen.model.asked) == asked


def test_one_failure_in_a_simulation_does_not_bind_a_real_robot(kitchen):
    slowly(kitchen)
    fails(kitchen, prepared(kitchen), asking=False)
    assert prepared(kitchen).decisions[SPEED].number > 0.02
    real = prepared(kitchen, is_in_simulation=False)
    assert real.decisions[SPEED].number == 0.02
    (failed,) = kitchen.coordinator.experience.failures
    failed.evidence *= 3
    assert prepared(kitchen, is_in_simulation=False).decisions[SPEED].number > 0.02


def test_one_failure_of_a_real_robot_does(kitchen):
    slowly(kitchen)
    step = prepared(kitchen, is_in_simulation=False)
    fails(kitchen, step, asking=False, source=ROBOT)
    assert prepared(kitchen, is_in_simulation=False).decisions[SPEED].number > 0.02


def test_in_another_sort_of_step_it_is_only_told(kitchen):
    slowly(kitchen)
    fails(kitchen, prepared(kitchen), asking=False)
    other = prepared(kitchen, substance="oil")
    assert other.decisions[SPEED].number == 0.02
    asked = [each.text for each in kitchen.model.asked if "numbers" in each.subject]
    assert "numbers_that_failed_elsewhere_and_may_be_right_here" in asked[-1]


def test_what_worked_after_all_is_taken_again(kitchen):
    slowly(kitchen)
    step = prepared(kitchen)
    (failed,) = fails(kitchen, step, asking=False)
    again = prepared(kitchen, is_in_simulation=False)
    assert again.decisions[SPEED].number == 0.02
    assert again.learn_from_try(worked=True, source=PHYSICS) == [failed]
    assert failed.standing is Standing.MIXED and failed.weight == 0
    assert prepared(kitchen).decisions[SPEED].number == 0.02


def test_a_simulation_says_nothing_against_a_real_robot(kitchen):
    slowly(kitchen)
    (failed,) = fails(kitchen, prepared(kitchen), asking=False, source=ROBOT)
    other = kitchen.step()
    other.is_in_simulation = True
    other.decisions[SPEED] = failed_again = Decision(
        step=other, field=SPEED, number=0.02, settled_by=By.USUAL, because=""
    )
    other.ground()
    assert failed_again.is_made
    assert other.learn_from_try(worked=True, source=PHYSICS) == []
    assert other.learn_from_try(worked=True, source=ROBOT) == [failed]


def test_a_place_stays_possible_and_the_try_is_noted(kitchen):
    step = prepared(kitchen)
    goal = step.decisions["goal"]
    touched = WentWrong(trouble=Trouble.TOUCHED, moving="jar", other="Door")
    cause = Cause(decision=goal, went_wrong=touched, because="it hit the door")
    (failed,) = step.learn_from_try(worked=False, source=PHYSICS, causes=[cause])
    assert step.decisions["goal"] is goal and goal.chosen.failed == ["it hit the door"]
    assert failed.number is None and "jar touched Door" in str(failed)


def test_it_can_be_asked_for(kitchen):
    slowly(kitchen)
    step = prepared(kitchen)
    fails(kitchen, step, asking=False)
    stored = kitchen.coordinator.stored
    failed, decision = variable(FailedValue, stored), variable(Decision, stored)
    [row] = (
        set_of(failed, decision)
        .where(
            failed.went_wrong.movement == "MoveGripper",
            failed.is_simulation == True,  # noqa: E712
            StandingOf(statement=failed) == Standing.AGREED,
            RestsOn(statement=failed, decision=decision),
        )
        .tolist()
    )
    assert row[failed].number == 0.02
    assert row[decision] is step.decisions[SPEED]
    assert entity(failed).where(failed.weight >= 3).tolist() == []


def test_it_is_kept_in_the_file_and_older_files_can_be_read(tmp_path):
    path = tmp_path / "experience.json"
    kitchen = Kitchen(memory=path)
    slowly(kitchen)
    fails(kitchen, prepared(kitchen), asking=False)
    again = Kitchen(memory=path)
    (failed,) = again.coordinator.experience.failures
    assert failed.rather is Rather.HIGHER and failed.went_wrong == STUCK
    assert failed.times_failed == 1 and failed.number == 0.02
    slowly(again)
    assert prepared(again).decisions[SPEED].number > 0.02
    (file,) = [
        each for each in tmp_path.iterdir() if "what did not work" in each.read_text()
    ]
    data = json.loads(file.read_text())
    del data["what did not work"]
    file.write_text(json.dumps(data))
    assert Kitchen(memory=path).coordinator.experience.failures == []


def test_what_a_rule_found_is_not_kept_as_a_reasoned_number(kitchen):
    slowly(kitchen)
    step = prepared(kitchen)
    fails(kitchen, step, asking=False)
    assert not [
        each
        for each in kitchen.coordinator.experience.everything
        if isinstance(each, KnownNumber) and each.number > 0.02
    ], "a rule found the new number, and nobody else is to take it for a reason"
