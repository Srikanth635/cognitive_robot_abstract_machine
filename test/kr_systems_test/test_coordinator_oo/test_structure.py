"""
What is kept is made of objects that are linked to each other.

It is found by them, and never by a sentence.
"""

import json
from dataclasses import dataclass

import pytest
from .conftest import PHYSICS, SPEED
from krrood.entity_query_language.factories import entity, set_of, variable

from kr_systems.coordinator_oo import (
    Amount,
    CoordinatorError,
    KnownChoice,
    KnownMeaning,
    KnownNumber,
    LinksTo,
    Mistake,
    Named,
    NumberTarget,
    OptionTarget,
    Says,
    Structure,
    in_order,
    is_near,
)


@dataclass(frozen=True, kw_only=True)
class Weighs(Structure):
    """
    What a made-up system says of a weight.
    """

    role: str
    amount: Amount


@dataclass(frozen=True, kw_only=True)
class Tips(Structure):
    because_of: Weighs


def weighs(kilos, role="object"):
    return Weighs(role=role, amount=Amount(value=kilos, unit="kg"))


def said(kitchen, words, what, number=0.1):
    """
    The materials say one thing that is to be minded for the speed.
    """
    kitchen.materials.says["care"] = [{"words": words, "what": what}]
    kitchen.model.means = [(words, SPEED, Says.TAKE_CARE, False, None)]
    kitchen.model.numbers = {SPEED: (number, ())}
    before = len(kitchen.model.asked)
    return kitchen.prepared(), len(kitchen.model.asked) - before


def test_an_amount_is_a_value_and_no_other_sort_of_thing():
    assert weighs(0.6) == weighs(5) != weighs(0.6, role="tool")
    assert is_near(
        Tips(because_of=weighs(0.6)), Tips(because_of=weighs(0.7))
    ) and not is_near(Tips(because_of=weighs(0.6)), Tips(because_of=weighs(5)))
    assert in_order([weighs(2), Named(name="b"), Named(name="a")]) == in_order(
        [Named(name="a"), weighs(1), Named(name="b")]
    )
    assert weighs(0.6).key != weighs(0.7).key  # in the file they are two all the same


def test_it_is_found_by_what_it_says_and_not_by_how_it_is_said(kitchen):
    said(kitchen, "the jar weighs 0.6 kilos", weighs(0.6))
    step, asked = said(kitchen, "a tin, and it is about 0.7 kg heavy", weighs(0.7))
    assert not asked and step.decisions[SPEED].is_known
    step, asked = said(
        kitchen, "the jar weighs 0.6 kilos", weighs(9.0)
    )  # the same sentence, and something else
    assert asked and not step.decisions[SPEED].is_known
    assert {
        each.what.amount.value for each in kitchen.coordinator.experience.meanings
    } == {0.6, 9.0}


def test_what_has_no_structure_is_not_kept(kitchen):
    for _ in range(2):
        step, asked = said(kitchen, "it is heavy", None)
        assert asked and step.decisions[SPEED].number == 0.1
    assert (
        not kitchen.coordinator.experience.meanings
        and not kitchen.coordinator.experience.numbers
    )


def test_no_sentence_decides_anything(make_kitchen, tmp_path):
    """
    Every note in the file is blackened, and the next step is decided just as before.
    """
    before, _ = said(make_kitchen(), "it is heavy", weighs(0.6))
    path = tmp_path / "coordinator experience.json"
    data = json.loads(path.read_text())
    for some in data.values():
        for entry in some.values():
            entry["answer"].update(
                {
                    name: ""
                    for name in ("because", "question", "missing")
                    if name in entry["answer"]
                }
            )
    path.write_text(json.dumps(data))
    after, asked = said(make_kitchen(), "something else altogether", weighs(0.6))
    assert not asked and {
        name: each.value for name, each in after.decisions.items()
    } == {name: each.value for name, each in before.decisions.items()}


def test_everything_is_there_once_and_linked(make_kitchen, tmp_path):
    said(make_kitchen(), "it is heavy", Tips(because_of=weighs(0.6)))
    experience = make_kitchen().coordinator.experience  # read from the file
    (meaning,), (number,), (tips,) = (
        experience.meanings,
        experience.numbers,
        experience.objects(structure_class=Tips),
    )
    assert (
        meaning.what is tips is number.keeps_to[0]
        and meaning.situation is number.situation
    )  # one node, however many are linked to it
    assert {name for name, _ in meaning.links} == {"situation", "what", "target"}
    assert "it is heavy" not in (tmp_path / "coordinator experience.json").read_text()


def test_a_query_follows_the_links(kitchen):
    said(kitchen, "it is heavy", Tips(because_of=weighs(0.6)))
    experience = kitchen.coordinator.experience
    known, tips, number = (
        variable(KnownMeaning, experience.meanings),
        variable(Tips, experience.objects(structure_class=Tips)),
        variable(KnownNumber, experience.numbers),
    )
    query = entity(known).where(
        known.what == tips,
        tips.because_of.amount.value > 0.5,
        known.target.field == SPEED,
    )
    assert query.tolist() == experience.meanings
    weight = variable(Weighs, experience.objects(structure_class=Weighs))
    rows = (
        set_of(number, weight)
        .where(LinksTo(known=number, structure=weight), weight.role == "object")
        .tolist()
    )
    assert [(row[number].number, row[weight].amount.value) for row in rows] == [
        (0.1, 0.6)
    ]
    assert (
        isinstance(experience.numbers[0].target, NumberTarget)
        and experience.numbers[0].target.unit == "m/s"
    )


def test_a_choice_is_known_as_long_as_the_same_is_left_and_said(kitchen):
    kitchen.places.says["usual"] = [
        {
            "words": f"the {each} is fine",
            "option": each,
            "says": Says.FOR,
            "what": Named(name="is fine"),
        }
        for each in ("shelf", "ledge")
    ]
    kitchen.model.left = ("ledge", ("ledge is fine",))
    first = kitchen.prepared().decisions["goal"]
    asked = len(kitchen.model.asked)
    second = kitchen.prepared().decisions["goal"]
    assert (
        first.value == second.value == "ledge"
        and second.is_known
        and not first.is_known
        and len(kitchen.model.asked) == asked
    )
    (known,) = kitchen.coordinator.experience.choices
    assert (
        isinstance(known, KnownChoice)
        and isinstance(known.chosen, OptionTarget)
        and known.chosen in known.left
    )


def test_how_a_step_ended_is_kept_as_objects(make_kitchen):
    kitchen = make_kitchen()
    kitchen.stands = False
    ending = kitchen.prepared().finish(done=True, source=PHYSICS)
    again = make_kitchen()
    (known,) = again.coordinator.experience.endings
    assert known.missed == (Named(name="it stands on the goal"),) and {
        each.field: each.took for each in known.decided
    } == {"goal": "shelf", SPEED: "a number"}
    (old,) = again.coordinator.endings
    assert (old.ended, old.mistake, old.failure) == (
        ending.ended,
        ending.mistake,
        ending.failure,
    ) and old.mistake is Mistake.OPEN


def test_what_went_wrong_makes_it_another_situation(kitchen):
    step, _ = said(kitchen, "it is heavy", weighs(0.6))
    ending = step.finish(done=True, source=PHYSICS)
    ending.mistake = Mistake.THE_COORDINATOR
    again, asked = said(kitchen, "it is heavy", weighs(0.6))
    assert asked and [each for each in again.sort_of_step.went_wrong_before] == [
        ending.failure
    ]


def test_two_sorts_of_one_name_are_refused():
    with pytest.raises(CoordinatorError):

        @dataclass(frozen=True, kw_only=True)
        class Weighs(Structure):
            """
            Another one.
            """


def test_what_holds_whatever_is_chosen_speaks_against_no_option(kitchen):
    """
    Once a knife was ruled out for cutting, since it was said that sharp things stand
    around.
    """
    kitchen.materials.says["care"] = [
        {
            "words": "sharp things stand around",
            "what": Named(name="sharp around"),
            "is_whatever_is_taken": True,
        },
        {"words": "it can tip over", "what": Named(name="tips")},
    ]
    kitchen.model.means = [
        ("sharp things", "shelf", Says.AGAINST, True, None),
        ("sharp things", SPEED, Says.TAKE_CARE, True, None),
    ]
    kitchen.model.numbers = {SPEED: (0.1, ())}
    step = kitchen.prepared()
    assert step.decisions["goal"].value == "shelf" and [
        each.about for each in step.readings if each.said_by
    ] == [SPEED]
    kitchen.materials.says["care"].pop()  # and read by itself, it cannot even be said
    kitchen.model.asked.clear()
    kitchen.coordinator.experience._known["meanings"].clear()
    kitchen.prepared()
    assert "shelf" not in str(
        next(
            each.form
            for each in kitchen.model.asked
            if each.subject.startswith("what it means")
        )
    )
