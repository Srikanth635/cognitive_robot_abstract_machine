"""
What was worked out or seen in one step is used in later ones that are similar, and a
mistake is followed back to where it came from.
"""

import pytest
from .conftest import KINEMATIC, PHYSICS, SPEED, Told
from kr_systems.knowledge_core import Learned, Model, NoAnswer
from kr_systems.knowledge_core.contracts import Call, Question
from krrood.entity_query_language.factories import entity, variable
from kr_systems.image_schemas_oo import ImageSchemaError
from kr_systems.coordinator_sdt.learning import SceneFollower

from kr_systems.coordinator_oo import (
    Check,
    ComesFrom,
    Ended,
    IsFromExperience,
    KnownMeaning,
    KnownNumber,
    Lesson,
    Measured,
    Mistake,
    Named,
    Reading,
    Said,
    Says,
    Value,
    WasWrong,
)
from kr_systems.coordinator_oo.experience import generalized
from kr_systems.coordinator_oo.remembering import KeptAnswers, Remembering

CARE = "if it is lowered hard, it breaks"
HEAVY = "it is heavy and hard to hold"


def careful(kitchen, *more):
    kitchen.materials.says["care"] = [{"words": each} for each in (CARE, *more)]
    kitchen.model.means = [
        ("lowered hard", SPEED, Says.TAKE_CARE, False, None),
        ("heavy", SPEED, Says.TAKE_CARE, False, None),
    ]
    kitchen.model.numbers = {SPEED: (0.1, ())}


def test_names_become_what_they_stand_for():
    names = {
        "milk": "the thing",
        "full_mug": "something around",
        "mug": "something around",
        "vase": "something around",
    }
    assert (
        generalized("Beside milk stand full_mug, vase, mug.", names)
        == "Beside the thing stand something around."
    )
    assert generalized("a milky mug_2", names) == "a milky mug_2"


def test_what_was_worked_out_for_one_thing_is_used_for_another(kitchen):
    careful(kitchen)
    make, kitchen.step = (
        kitchen.step,
        lambda **more: _named(make(moves=kitchen.now), kitchen.now),
    )
    kitchen.now = "jar"
    kitchen.materials.says["care"] = [
        {"words": f"jar: {CARE}", "what": Named(name="breaks")}
    ]
    first, asked = kitchen.prepared(), len(kitchen.model.asked)
    kitchen.now = "tin"
    kitchen.materials.says["care"] = [
        {"words": f"tin: {CARE}", "what": Named(name="breaks")}
    ]
    second = kitchen.prepared()
    assert len(kitchen.model.asked) == asked  # nobody was asked anything
    assert (
        second.decisions[SPEED].number == first.decisions[SPEED].number == 0.1
        and second.decisions[SPEED].is_known
        and not first.decisions[SPEED].is_known
    )
    reading = variable(Reading, kitchen.coordinator.readings)
    assert {
        id(each)
        for each in entity(reading).where(IsFromExperience(statement=reading)).tolist()
    } == {id(each) for each in second.readings if each.said_by}


def _named(step, name):
    step.names = {name: "the thing that is moved", "jar": "the thing that is moved"}
    return step


def test_only_what_is_new_is_read(kitchen):
    careful(kitchen)
    kitchen.prepared()
    before = len(kitchen.model.asked)
    careful(kitchen, HEAVY)
    step = kitchen.prepared()
    new = kitchen.model.asked[before:]
    assert [each.subject.partition(" for ")[0] for each in new] == [
        "what it means",
        *["numbers"] * 3,
    ]
    assert HEAVY in new[0].text and CARE not in new[0].text
    careful(
        kitchen
    )  # and a number that keeps to more than has to be minded does as well
    before = len(kitchen.model.asked)
    assert (
        kitchen.prepared().decisions[SPEED].number == step.decisions[SPEED].number
        and len(kitchen.model.asked) == before
    )


def test_a_warning_is_read_once_more_if_something_else_counts_as_damage(kitchen):
    careful(kitchen)
    kitchen.prepared()
    kitchen.coordinator.counts_as_damage = "Dust counts as damage."
    kitchen.model.means = [("lowered hard", SPEED, Says.TAKE_CARE, True, None)]
    for _ in range(2):
        before = len(kitchen.model.asked)
        (reading,) = (
            each for each in kitchen.prepared().readings if each.about == SPEED
        )
        assert reading.cannot_be_undone
        new = kitchen.model.asked[before:]
        if new:
            assert "Dust counts as damage" in new[0].text
            first = new
    assert first and not new, "it is read only once"


def test_it_is_kept_in_a_file(make_kitchen):
    kitchen = make_kitchen()
    careful(kitchen)
    kitchen.prepared()
    again = make_kitchen()
    careful(again)
    assert again.prepared().decisions[SPEED].number == 0.1 and not again.model.asked


def test_what_no_run_could_show_is_said(kitchen):
    careful(kitchen)
    kitchen.prepared().finish(done=True, source=KINEMATIC)
    [number] = kitchen.coordinator.experience.numbers
    assert (
        number.used == 1
        and number.standing == "open"
        and number.not_shown_by == (KINEMATIC.name,)
        and number.is_hypothesis
    )
    kitchen.found = True
    kitchen.prepared().finish(done=True, source=PHYSICS)
    [number] = kitchen.coordinator.experience.numbers
    assert (
        number.used == 2 and number.standing == "agreed" and number.is_hypothesis
    )  # what a model said stays a hypothesis
    known = variable(KnownNumber, kitchen.coordinator.stored)
    assert len(entity(known).where(known.name == SPEED).tolist()) == 1


def test_what_turned_out_wrong_is_not_used_again(kitchen):
    kitchen.causes.says["risks"] = [{"words": "it slides off the shelf"}]
    kitchen.model.means = [
        ("slides off", "shelf", Says.AGAINST, False, "it stands on the goal")
    ]
    kitchen.prepared().finish(done=True, source=PHYSICS)  # it stood there
    [meaning] = [
        each
        for each in kitchen.coordinator.experience.meanings
        if isinstance(each, KnownMeaning)
    ]
    assert meaning.standing == "disagreed"
    before = len(kitchen.model.asked)
    kitchen.prepared()
    assert "what it means" in kitchen.model.subjects()[before:]


def test_a_number_in_the_middle_counts(kitchen):
    careful(kitchen)
    given = iter([0.3, 0.05, 0.1])
    asked = kitchen.model._numbers
    kitchen.model._numbers = lambda text: {
        "numbers": [{**each, "number": next(given)} for each in asked(text)["numbers"]]
    }
    assert kitchen.prepared().decisions[SPEED].number == 0.1


@pytest.mark.parametrize("alone, kept", [(1, True), (2, False)])
def test_one_answer_that_no_number_is_enough_does_not_count_alone(kitchen, alone, kept):
    careful(kitchen)
    given = iter([True] * alone + [False] * (3 - alone))
    asked = kitchen.model._numbers

    def answer(text):
        numbers = asked(text)["numbers"]
        if next(given):
            numbers = [
                {**each, "keeps": [], "cannot_keep": each["keeps"]} for each in numbers
            ]
        return {"numbers": numbers}

    kitchen.model._numbers = answer
    assert (not kitchen.prepared().decisions[SPEED].overruled) is kept


# Whose mistake it was ------------------------------------------------------------------------------------


def goes_by_a_note(kitchen, note=0.9, really=0.5, others=()):
    """
    The materials read a note, the causes go by what the materials say, and it turns out
    otherwise.
    """

    def values(step):
        noted = Value(
            thing="jar",
            kind="Jar",
            property_name="fill_level",
            value=note,
            source="a note about jar",
            is_a_fact=True,
        )
        return [
            Value(
                thing="jar",
                kind="Jar",
                property_name="fill_level",
                value=note,
                source="materials",
                got_from=[noted],
            ),
            *others,
        ]

    kitchen.materials.values = values
    kitchen.causes.says["risks"] = [{"words": "it runs out at once"}]
    kitchen.causes.measured = lambda step, source: [
        Measured(
            thing="jar",
            property_name="fill_level",
            value=really,
            how="by when it ran out",
        )
    ]
    kitchen.causes.look_back = lambda step, source: [
        Said(expert=kitchen.causes, words="it ran out too late", original=Told(words=""), went_by=Value(thing="jar", kind="Jar", property_name="fill_level", value=note, source="causes", got_from=[step.reliable_value(property_name="fill_level")]))
    ] if really != note else []  # fmt: skip


def test_a_wrong_note_is_nobodys_mistake_who_only_read_it(kitchen):
    goes_by_a_note(kitchen)
    kitchen.stands = False
    ending = _over(kitchen)
    assert ending.mistake is Mistake.A_FACT and ending.whose == "a note about jar"
    [wrong] = ending.was_wrong  # one mistake, although two systems went by it
    assert (
        wrong.is_a_fact
        and wrong.is_measured
        and {*wrong.passed_on_by} == {"materials", "causes"}
    )
    assert "handed on by" in str(ending) and not kitchen.coordinator.trust_changes


def _over(kitchen, **more):
    step = kitchen.prepared(**more)
    step.reliable_value(property_name="fill_level")
    return step.finish(done=True, source=PHYSICS)


def test_it_is_said_also_if_the_step_ended_well(kitchen):
    goes_by_a_note(kitchen)
    ending = _over(kitchen)
    assert (
        ending.ended is Ended.AS_WANTED
        and ending.mistake is None
        and "fill level of jar was said to be 0.9, and was 0.5" in str(ending)
    )
    value, origin = (
        variable(Value, kitchen.coordinator.values),
        variable(
            Value, [o for each in kitchen.coordinator.values for o in each.origins]
        ),
    )
    assert (
        entity(value)
        .where(
            ComesFrom(value=value, origin=origin),
            origin.source == "a note about jar",
            value.source == "materials",
        )
        .tolist()
    )
    assert variable(WasWrong, ending.was_wrong) is not None


def test_a_system_that_said_it_itself_has_made_the_mistake(kitchen):
    goes_by_a_note(kitchen)
    kitchen.materials.values = lambda step: [
        Value(
            thing="jar",
            kind="Jar",
            property_name="fill_level",
            value=0.9,
            source="materials",
        )
    ]
    kitchen.stands = False
    ending = _over(kitchen)
    assert (ending.mistake, ending.whose) == (Mistake.A_STATEMENT, "materials")


def test_if_the_value_was_right_the_reason_was_something_else(kitchen):
    goes_by_a_note(kitchen, note=0.5)
    kitchen.causes.look_back = lambda step, source: [
        Said(
            expert=kitchen.causes,
            words="it ran too late",
            went_by=step.reliable_value(property_name="fill_level"),
        )
    ]
    kitchen.stands = False
    ending = _over(kitchen)
    assert (ending.mistake, ending.whose) == (Mistake.A_STATEMENT, "causes")


def test_if_two_say_something_different_it_turns_out_who_was_right(kitchen):
    other = Value(
        thing="jar", kind="Jar", property_name="fill_level", value=0.5, source="places"
    )
    goes_by_a_note(kitchen, others=[other])
    for number in range(4):
        _over(kitchen, day=number)
    assert all(
        clash.right == "places"
        for clash in kitchen.coordinator.clashes
        if clash.sort == "fill_level of a Jar"
    )
    [change] = kitchen.coordinator.trust_changes
    assert (change.trusted, change.over) == ("places", "materials")
    step = kitchen.prepared(day="later")
    assert step.reliable_value(property_name="fill_level").source == "places"


def test_notes_that_were_always_wrong_are_not_gone_by_any_more(make_kitchen):
    kitchen = make_kitchen()
    goes_by_a_note(kitchen)
    for number in range(3):
        _over(kitchen, day=number)
    _over(kitchen, day=2)  # the same situation shows nothing new
    assert (
        kitchen.prepared(day=5).reliable_value(property_name="fill_level") is not None
    )
    _over(kitchen, day=4)
    again = make_kitchen()
    goes_by_a_note(again)
    assert again.prepared(day=6).reliable_value(property_name="fill_level") is None
    check = variable(Check, again.coordinator.stored)
    assert len(entity(check).where(check.agrees == False).tolist()) == 4  # noqa: E712


def test_every_system_can_keep_what_a_step_showed(kitchen):
    kitchen.places.learn = lambda step, ending, source: ["that it stood well there"]
    kitchen.causes.learn = lambda step, ending, source: 1 / 0
    kitchen.prepared().finish(done=True, source=PHYSICS)
    lesson = variable(Lesson, kitchen.coordinator.stored)
    assert [
        each.system for each in entity(lesson).where(lesson.is_learned == True).tolist()
    ] == ["places"]  # noqa: E712
    assert any(
        "ZeroDivisionError" in each.words for each in kitchen.coordinator.lessons
    )


def test_a_warning_that_nothing_can_be_done_about_is_written_down(kitchen):
    slowly, sharp = (
        {"words": "lower it slowly, or it spills"},
        {"words": "do not cut yourself on the lid"},
    )
    kitchen.materials.says["care"] = [slowly, sharp]
    kitchen.model.means = [("slowly", SPEED, Says.TAKE_CARE, False, None)]
    kitchen.prepared()
    said = variable(Said, kitchen.coordinator.without_help)
    assert [each.words for each in entity(said).tolist()] == [sharp["words"]]


class Counting(Model):
    """
    Says something else each time, and counts how often it is asked.
    """

    def __init__(self):
        self.times = 0

    def answer(self, question):
        self.times += 1
        return {"kilos": self.times}, None


def ask(lent, is_good=True):
    answer, _ = lent.answer(
        Question(
            subject="what the jar weighs", system="", text="How heavy is it?", form={}
        )
    )
    lent.note(
        Call(
            contract="WhatItWeighs",
            subject="the jar",
            attempt=1,
            seconds=0.1,
            usage=None,
            problems=() if is_good else ("that is too much",),
            answer=answer,
        )
    )
    return answer["kilos"]


def test_no_system_has_the_model_asked_the_same_in_every_step(tmp_path):
    model = Counting()
    lend = lambda whose="materials": Remembering(
        model=model,
        kept=Learned(tmp_path / "told.json", sorts=tuple(KeptAnswers)),
        system=whose,
    )  # noqa: E731
    assert [ask(each) for each in [lend()] * 3] == [
        1,
        2,
        3,
    ]  # it wants to know whether three answers agree
    assert [ask(each) for each in [lend()] * 3] == [1, 2, 3] and model.times == 3
    assert ask(lend("causes")) == 4


def test_a_refused_answer_is_only_kept_if_the_system_got_along(tmp_path):
    model, kept = Counting(), Learned(tmp_path / "told.json", sorts=tuple(KeptAnswers))
    assert (
        ask(Remembering(model=model, kept=kept, system="materials"), is_good=False) == 1
    )
    got_along = Remembering(model=model, kept=kept, system="materials")
    assert ask(got_along, is_good=False) == 2
    got_along.keep_what_was_no_use()
    with pytest.raises(
        NoAnswer
    ):  # nobody is asked, and it gets along without, as before
        ask(Remembering(model=model, kept=kept, system="materials"))
    assert (
        model.times == 2
        and ask(Remembering(model=model, kept=kept, system="causes")) == 3
    )


def test_an_action_that_nobody_described_does_not_stop_the_robot():
    from types import SimpleNamespace as Some

    def imagine(action, **things):
        raise ImageSchemaError("There are no scenes for it.")

    arm, thing = Some(end_effector="hand"), Some(root="whisk")
    one = Some(
        action="Stirring", arm=arm, thing=thing, open=None, follower=Some(node=Some())
    )
    follower = SceneFollower(system=Some(imagine=imagine), one=one)
    follower.after_tick(executor=None)
    follower.after_tick(executor=None)
    assert follower.following is None
