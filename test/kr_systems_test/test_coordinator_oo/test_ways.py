"""
Ways of doing it that can be added to an action: only if a system asks for them, with
the reason, and their numbers only then.
"""

from .conftest import KINEMATIC, NUMBER, WAY
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator_oo import By, Decision, Reading, RestsOn, Says
from kr_systems.coordinator_oo.questions import Unread, WhatItMeans, WhatWasRead

DROPS = "it drops if the hand opens too early"
LATE = "the hand gets tired if it waits"


def test_it_is_added_if_a_system_asks_for_it(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    kitchen.model.means = [(DROPS, WAY, Says.FOR, False, None)]
    step = kitchen.prepared()
    added, number = step.decisions[WAY], step.decisions[NUMBER]
    assert (
        added.value is True
        and added.settled_by is By.EXPERT
        and "causes" in added.because
        and step.is_ready
    )
    assert (number.value, number.settled_by) == (1.0, By.USUAL)
    decision = variable(Decision, kitchen.coordinator.decisions)
    assert entity(decision).where(
        decision.is_added == True,
        RestsOn(decision=decision, statement=step.said_by_label["s3"]),
    ).tolist() == [added]  # noqa: E712


def test_it_is_left_out_if_nobody_does_and_its_number_is_not_open_then(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": "the shelf creaks"}]
    step = kitchen.prepared()
    assert (
        step.decisions[WAY].value is False
        and step.decisions[WAY].settled_by is By.USUAL
        and "nothing concerns it" in step.decisions[WAY].because
    )
    assert NUMBER not in step.decisions and step.is_ready


def test_its_number_is_found_like_any_other(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    kitchen.model.means = [
        (DROPS, WAY, Says.FOR, False, None),
        (DROPS, NUMBER, Says.TAKE_CARE, False, None),
    ]
    kitchen.model.numbers = {NUMBER: (2.5, ())}
    number = kitchen.prepared().decisions[NUMBER]
    assert (number.number, number.settled_by) == (2.5, By.REASONING) and [
        each.said.words for each in number.rests_on
    ] == [DROPS]


def test_the_expert_counts_if_another_system_is_against_it(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"], kitchen.materials.says["care"] = (
        [{"words": DROPS}],
        [{"words": LATE}],
    )
    kitchen.model.means = [
        (DROPS, WAY, Says.FOR, False, None),
        (LATE, WAY, Says.AGAINST, False, None),
    ]
    added = kitchen.prepared().decisions[WAY]
    assert (
        added.value is True
        and added.settled_by is By.EXPERT
        and [each.said.words for each in added.overruled] == [LATE]
    )


def test_reasoning_tells_if_the_expert_itself_says_both(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}, {"words": LATE}]
    kitchen.model.means = [
        (DROPS, WAY, Says.FOR, False, None),
        (LATE, WAY, Says.AGAINST, False, None),
    ]
    kitchen.model.left = (f"without: {WAY}", (LATE,))
    decision = kitchen.prepared().decisions[WAY]
    assert (
        decision.value is False
        and decision.settled_by is By.REASONING
        and [each.words for each in decision.rests_on] == [LATE]
    )


def test_without_a_model_the_robot_does_not_begin(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    step = kitchen.step()
    assert (
        not step.prepare()
        and step.decisions[WAY].settled_by is By.NOBODY
        and step.decisions[WAY].value is None
    )


def test_what_got_lost_on_the_way_is_seen(kitchen):
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    kitchen.model.means = [(DROPS, WAY, Says.FOR, False, None)]
    step = kitchen.prepared()
    assert step.reached(**{WAY: False}) == [step.decisions[WAY]]
    kitchen.stands = False
    assert step.finish(done=True, source=KINEMATIC).whose == WAY


def test_it_is_decided_the_same_from_memory(make_kitchen):
    first = make_kitchen()
    first.can_wait()
    first.causes.says["risks"] = [{"words": DROPS}]
    first.model.means = [(DROPS, WAY, Says.FOR, False, None)]
    first.prepared()
    again = make_kitchen()
    again.can_wait()
    again.causes.says["risks"] = [{"words": DROPS}]
    step = again.step()
    assert step.prepare() and step.decisions[WAY].value is True


def test_a_reason_for_leaving_it_out_that_is_about_a_statement_is_not_taken(kitchen):
    """
    Once it was left out because the warnings were "only" about fragile things that
    stood beside it.
    """
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    step = kitchen.prepared()
    about = Unread(step=step, said=step.said_by_label)
    label = next(
        each for each, said in step.said_by_label.items() if said.words == DROPS
    )
    free = dict.fromkeys(("lowering_speed", NUMBER), "nothing concerns it")
    assert not WhatItMeans().check(
        about,
        WhatWasRead(readings=[], nothing_to_mind=free | {WAY: "nothing concerns it"}),
    )
    assert not WhatItMeans().check(
        about,
        WhatWasRead(
            readings=[],
            nothing_to_mind=free | {WAY: f"{label} only says how heavy it is"},
        ),
    )  # it warns of nothing at all
    del free[NUMBER]
    warns = Reading(
        said=step.said_by_label[label],
        about=NUMBER,
        says=Says.TAKE_CARE,
        because="it falls",
    )
    (problem,) = WhatItMeans().check(
        about,
        WhatWasRead(
            readings=[warns],
            nothing_to_mind=free | {WAY: f"only {label} has to do with it"},
        ),
    )
    assert WAY in problem and label in problem


def test_what_is_warned_of_is_not_left_out(kitchen):
    kitchen.can_wait()
    answer = kitchen.model._means
    kitchen.model._means = lambda text: (
        answer(text)
        | {
            "nothing_to_mind": [
                each | {"is_warned_of": "yes" if each["about"] == WAY else "no"}
                for each in answer(text)["nothing_to_mind"]
            ]
        }
    )
    kitchen.causes.says["risks"] = [{"words": DROPS}]
    assert (
        not kitchen.prepared().is_ready
    )  # the model never says what the warning means for it
