"""Things that only mean something together: people at the table that the used dishes are on."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
)
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.records import pack, unpack
from kr_systems.knowledge_systems.frames.frame_classes.situations import (
    SITUATIONS,
    Relation,
    SituationDescription,
    Terminal,
)
from kr_systems.knowledge_systems.frames.knowledge.checks import check_situation, check_state
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain

DESCRIBED = {situation.name: situation for situation in SITUATIONS}


def dish(name, used, category="Plate"):
    features = {"width": 250, "height": 20, "has_handle": False}
    return {"name": name, "category": category, "features": features, "state": {"used": used}}


def jam(name):
    return {"name": name, "category": "JamJar", "features": {"width": 70, "height": 90, "has_handle": False}}


def two_tables(first, second, people=(), visit="1"):
    views = {"table_1": {"things": list(first)}, "table_2": {"things": list(second)}}
    surfaces = {"table_1": "DiningTable", "table_2": "DiningTable", "sink_1": "Sink"}
    someone = [{"name": f"person {number}", "at": place} for number, place in enumerate(people, start=1)]
    data = {"context": "dining room", "surfaces": surfaces, "views": views, "people": someone, "visit": visit}
    return Beliefs.from_data(data)


def generator():
    return FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))


def going_on(beliefs):
    return generator().recognise(beliefs).representation().going_on


USED = [dish("plate_1", True), dish("plate_2", True)]


def test_people_at_another_table_are_not_having_this_meal():
    assert going_on(two_tables(USED, [], ["table_1"])).frame == "MealInProgress"
    found = going_on(two_tables(USED, [], ["table_2"]))
    assert found.frame == "MealFinished"
    rejected = {other.kind: other.why_not for other in found.runners_up}
    assert "nobody sits where the used dishes are" in rejected["MealInProgress"]


def test_only_what_belongs_together_fills_the_terminals():
    known = generator()
    shown = known.recognise(two_tables(USED, [dish("plate_3", True)], ["table_2"])).representation()
    assert shown.going_on.frame in ("MealInProgress", "MealFinished")
    filled = {
        shown.frame(slot.frame).grounding.entity
        for slot in shown.frame(shown.going_on.frame).slots
        if slot.name.startswith("used_dishes")
    }
    assert filled == ({"plate_3"} if shown.going_on.frame == "MealInProgress" else {"plate_1", "plate_2"})


def test_jam_on_another_table_does_not_speak_for_breakfast():
    assert going_on(two_tables([*USED, jam("jam_1")], [], ["table_1"])).frame == "BreakfastInProgress"
    assert going_on(two_tables(USED, [jam("jam_1")], ["table_1"])).frame == "MealInProgress"


def test_relations_are_inherited_and_explained():
    knowledge = generator().knowledge
    relations = knowledge.situation("BreakfastInProgress").relations
    assert set(knowledge.situation("MealInProgress").relations) < set(relations)
    said = explain(knowledge, "BreakfastInProgress", "dining room")
    assert "people_at_table.location == used_dishes.location" in said


def test_a_relation_that_nobody_can_tell_is_unknown():
    assert Relation(condition="a.location == b.location", if_apart="").verdict({}) is Verdict.UNKNOWN


# End states ----------------------------------------------------------------------------


def test_a_rule_can_be_about_two_things():
    clean, used = dish("plate_1", False), dish("plate_2", True)
    wish = InstructionInput("make the room sorted")
    together = generator().understand(wish, two_tables([clean, used], [])).representation()
    apart = generator().understand(wish, two_tables([clean], [used])).representation()
    kinds = {frame.kind: frame for frame in together.frames}
    assert together.goals == ("SortedRoom",) and "Placing" in kinds
    moved = next(slot.frame for slot in kinds["Placing"].slots if slot.name == "target")
    assert together.frame(moved).grounding.entity == "plate_1"
    assert "Placing" not in {frame.kind for frame in apart.frames}


def test_the_partner_of_a_rule_is_checked():
    knowledge = generator().knowledge
    state = ExampleDescriber()._states["sorted"]
    assert not check_state(knowledge, state, "sorted")
    ghost = (dataclasses.replace(state.rules[0], partner="Ghost"),)
    assert "Ghost is not a known class" in " ".join(
        check_state(knowledge, dataclasses.replace(state, rules=ghost), "sorted")
    )
    alone = (dataclasses.replace(state.rules[0], partner=None),)
    assert check_state(knowledge, dataclasses.replace(state, rules=alone), "sorted")


# Three things that belong together ------------------------------------------------------

SEATED = SituationDescription(
    name="SomebodyEats",
    parent="MealInProgress",
    summary="Somebody sits where a plate and a knife are.",
    terminals=(
        Terminal(name="plate", kind="Plate", confidence=0.9, if_filled="there is a plate", if_empty="no plate"),
        Terminal(name="knife", kind="Knife", confidence=0.9, if_filled="there is a knife", if_empty="no knife"),
        Terminal(name="eater", kind="Person", confidence=0.9, if_filled="somebody is there", if_empty="nobody"),
    ),
    relations=(
        Relation(
            condition="knife.seat == plate.seat and plate.seat == eater.seat",
            if_apart="nobody sits where the plate and the knife are",
        ),
    ),
)


def at_seats(plate, knife, eater):
    things = [
        dish("plate_1", True) | {"spot": f"{plate}, middle"},
        {"name": "knife_1", "category": "Knife", "features": KNIFE, "state": {"used": True}, "spot": f"{knife}, right"},
    ]
    return Beliefs.from_data(
        {
            "context": "dining room",
            "surfaces": {"table_1": "DiningTable"},
            "views": {"table_1": {"things": things}},
            "people": [{"name": "person 1", "at": "table_1", "seat": eater}],
        }
    )


KNIFE = {"width": 20, "height": 15, "length": 210, "has_handle": True}


def knowing_seats():
    known = generator()
    assert not check_situation(known.knowledge, SEATED)
    known.knowledge.learn_situation(SEATED)
    return known


def seated(*seats):
    shown = knowing_seats().recognise(at_seats(*seats)).representation()
    return shown.going_on


def test_a_knife_a_plate_and_a_person_at_one_seat_belong_together():
    assert seated("seat 1", "seat 1", "seat 1").frame == "SomebodyEats"


@pytest.mark.parametrize("seats", [("seat 1", "seat 2", "seat 1"), ("seat 1", "seat 1", "seat 2")])
def test_two_of_three_are_not_enough(seats):
    found = seated(*seats)
    assert found.frame != "SomebodyEats"
    [other] = [other for other in found.runners_up if other.kind == "SomebodyEats"]
    assert "nobody sits where the plate and the knife are" in other.why_not


def test_a_relation_is_about_two_at_least():
    alone = dataclasses.replace(SEATED, relations=(Relation(condition="plate.used == True", if_apart="it is clean"),))
    assert any("two terminals, or more" in said for said in check_situation(generator().knowledge, alone))


@pytest.mark.parametrize(
    "condition, problem",
    [
        ("used_dishes.location == ghosts.location", "no terminal ghosts"),
        ("used_dishes.used == True", "two terminals"),
        ("used_dishes.nonsense == people_at_table.location", "nonsense"),
        ("used_dishes.location ==", ""),
    ],
)
def test_wrong_relations_are_noticed(condition, problem):
    knowledge, meal = generator().knowledge, DESCRIBED["MealFinished"]
    renamed = dataclasses.replace(meal, name="FeastFinished")
    assert not check_situation(knowledge, renamed)
    wrong = dataclasses.replace(renamed, relations=(Relation(condition=condition, if_apart="apart"),))
    problems = check_situation(knowledge, wrong)
    assert problems and problem in " ".join(problems)


def test_older_descriptions_without_relations_are_read():
    data = pack(DESCRIBED["MealFinished"])
    assert unpack(SituationDescription, data) == DESCRIBED["MealFinished"]
    del data["relations"]
    assert unpack(SituationDescription, data).relations == ()
