"""End states as frames: slots with defaults, inheritance, how far they are, and which one is meant."""

import copy
import dataclasses
import json
import pathlib

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    KnowledgeBase,
    Lookalike,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError
from kr_systems.knowledge_systems.frames.frame_classes.states import STATES, GoalSlot, StateDescription
from kr_systems.knowledge_systems.frames.knowledge.checks import check_state
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain

MORNING = json.loads((pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames" / "example_morning.json").read_text())
MORNING["people"] = []
MISHAP = copy.deepcopy(MORNING)
MISHAP["views"]["table_1"]["things"] = []
MISHAP["surfaces"]["floor"] = "Floor"
MISHAP["views"]["floor"] = {"things": [{"name": "glass_1", "category": "Glass", "state": {"broken": True}}]}


def generator():
    return FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))


def shown(text, data=MORNING, known=None):
    return (known or generator()).understand(text, Beliefs.from_data(copy.deepcopy(data))).representation()


def goal_of(representation):
    (goal,) = representation.of_role("end state")
    return goal


def broken_rules(representation):
    return {x.sentence for x in goal_of(representation).expectations if x.verdict == "violated"}


def test_clean_up_means_what_the_situation_calls_for():
    breakfast, mishap = shown("clean up"), shown("clean up", MISHAP)
    assert (goal_of(breakfast).kind, goal_of(mishap).kind) == ("ClearedRoom", "SweptRoom")
    assert breakfast.frame(goal_of(breakfast).slot("place").frame).grounding.entity == "table_1"
    assert mishap.frame(goal_of(mishap).slot("place").frame).grounding.entity == "floor"
    assert "plate_1: it is where used dishes go" in broken_rules(breakfast)
    assert broken_rules(mishap) == {"glass_1: nothing broken is lying about"}
    assert any("because of what is going on: BreakfastFinished" in reason for reason in breakfast.assumptions)
    nothing = copy.deepcopy(MISHAP)
    del nothing["views"]["floor"]
    assert goal_of(shown("clean up", nothing)).kind == "TidyRoom"


def test_who_says_it_plainly_is_taken_at_their_word():
    assert goal_of(shown("clear the table", MISHAP)).kind == "ClearedRoom"
    assert goal_of(shown("clean up the kitchen")).kind == "TidyRoom"


def test_what_breaks_elsewhere_is_swept_there():
    data = copy.deepcopy(MISHAP)
    data["views"]["worktop_1"] = data["views"].pop("floor")
    representation = shown("clean up", data)
    place = goal_of(representation).slot("place")
    assert representation.frame(place.frame).grounding.entity == "worktop_1" and place.status == "inferred"


def goes(shown):
    """Which thing usually goes where, by the actions that put it right."""
    placing = [node for node in shown.of_role("action") if node.kind == "Placing"]
    return {
        (shown.frame(n.slot("target").frame).grounding.entity, shown.frame(n.slot("destination").frame).kind)
        for n in placing
    }


def test_a_goal_inherits_slots_and_rules():
    representation = shown("clean up")
    goal = goal_of(representation)
    assert goal.lineage == ("ClearedRoom", "TidyRoom", "RoomState", "Scenario")
    assert representation.frame(goal.slot("dish_place").frame).kind == "Sink"
    assert goes(representation) >= {("plate_1", "Sink"), ("jam_1", "Countertop")}  # where jam is kept
    text = explain(KnowledgeBase(describer=Lookalike()), "ClearedRoom", "flat 7")
    assert "dish_place = Sink" in text and "place = DiningTable, or where there are used_dishes" in text


def test_a_filled_slot_is_learned_for_its_heirs_too():
    known = generator()
    understanding = known.understand("clear the table", Beliefs.from_data(copy.deepcopy(MORNING)))
    understanding.fill("dish_place", "worktop_1")
    assert ("plate_1", "Countertop") in goes(understanding.representation())
    again = shown("tidy up", known=known)
    assert again.frame(goal_of(again).slot("dish_place").frame).kind == "Countertop"
    elsewhere = shown("tidy up", MORNING | {"context": "flat 8"}, known)
    assert elsewhere.frame(goal_of(elsewhere).slot("dish_place").frame).kind == "Sink"
    with pytest.raises(ContractError):
        understanding.fill("colour", "red")


def test_how_far_a_goal_is():
    (fit,) = shown("clean up").goal_fits
    assert fit.fit == 0.0 and len(fit.missing) == 5
    data = copy.deepcopy(MORNING)
    data["views"]["sink_1"] = {"things": data["views"]["table_1"]["things"][:2]}
    data["views"]["table_1"] = {"things": [], "surface_state": {"clean": True}}
    (fit,) = shown("clear the table", data).goal_fits
    assert (fit.fit, fit.missing) == (1.0, ())
    (table,) = shown("set the table for 1 for breakfast").goal_fits
    assert table.fit == 0.0 and "Cup at seat 1, back right" in table.missing


def test_only_the_place_that_is_meant_is_tidied():
    data = copy.deepcopy(MORNING)
    data["views"]["shelf_1"] = {"things": [{"name": "apple_1", "category": "Apple"}]}
    assert not any("plate_1" in sentence for sentence in broken_rules(shown("tidy up the shelf", data)))
    assert any("plate_1" in sentence for sentence in broken_rules(shown("tidy the kitchen", data)))


def test_where_things_are_during_a_meal_is_not_where_they_are_kept():
    known = generator()
    shown("clean up", known=known)
    known.learn()
    assert "table_1" not in str(known.knowledge.sightings("Plate", "location"))
    assert not known.knowledge.sightings("Plate", "location")


def test_another_goal_takes_a_parent_and_what_is_different(tmp_path):
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    drained = StateDescription(
        word="drained",
        parent="cleared",
        summary="Like cleared, but dishes go to the countertop.",
        slots=(GoalSlot(name="dish_place", typical="Countertop", confidence=0.6),),
        rules=(),
    )
    assert check_state(knowledge, drained, "drained") == []
    knowledge.describer.describe_state = lambda _, word: drained
    frame = knowledge.state_or_new("drained")
    assert [kind.__name__ for kind in frame.lineage()][:3] == ["DrainedRoom", "ClearedRoom", "TidyRoom"]
    assert len(frame.described_by.rules) == len(STATES[0].rules)
    knowledge.save(tmp_path / "learned.json")
    again = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert again.slots(again.state_or_new("drained"))["dish_place"].typical == "Countertop"


@pytest.mark.parametrize(
    "changes, complaint",
    [
        ({"parent": "festive"}, "not a known state"),
        ({"slots": (GoalSlot(name="Dish Place"),)}, "cannot be the name"),
        ({"slots": (GoalSlot(name="target"),)}, "cannot be the name"),
        ({"slots": (GoalSlot(name="rack", kind="Cup"),)}, "not a known surface"),
        ({"slots": (GoalSlot(name="rack", typical="Moon"),)}, "not a known Surface"),
        ({"slots": (GoalSlot(name="rack", filled_by="ghosts"),)}, "no situation has a terminal ghosts"),
        ({"slots": (GoalSlot(name="rack", confidence=2.0),)}, "between 0 and 1"),
    ],
)
def test_bad_goal_slots_are_explained(changes, complaint):
    description = dataclasses.replace(STATES[1], word="neat", **changes)
    problems = check_state(KnowledgeBase(describer=Lookalike()), description, "neat")
    assert complaint in " ".join(problems)
