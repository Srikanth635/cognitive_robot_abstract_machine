"""Beliefs that are not certain, and what may be learned from being told the same thing twice."""

import json

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError


def world(*on_table, visit=None, on_shelf=None, context="flat 7", **confidence):
    views = {"table_1": {"things": list(on_table)}}
    if on_shelf is not None:
        views["shelf_1"] = {"things": on_shelf}
    return Beliefs.from_data(
        json.loads(
            json.dumps(
                {
                    "context": context,
                    "surfaces": {"table_1": "DiningTable", "shelf_1": "Shelf", "sink_1": "Sink"},
                    "robot_at": "sink_1",
                    "views": views,
                    "visit": visit,
                }
            )
        )
    )


def thing(name="cup_1", category="Cup", state=None, confidence=None, **features):
    features = {"width": 80, "height": 95, "has_handle": True} | features
    return {
        "name": name,
        "category": category,
        "features": features,
        "state": state or {},
        "confidence": confidence or {},
    }


def generator():
    return FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))


def picture(beliefs, text="bring the cup to the sink"):
    return generator().understand(InstructionInput(text), beliefs).representation()


def test_a_doubtful_belief_gives_way_to_a_strong_default():
    doubtful = picture(world(thing(has_handle=False, confidence={"has_handle": 0.4})))
    slot = doubtful.frame("Cup").slot("has_handle")
    assert (slot.value, slot.status, slot.confidence) == (True, "default", 0.9)
    assert any("has_handle was seen as false" in remark and "0.40" in remark for remark in doubtful.remarks)
    certain = picture(world(thing(has_handle=False, confidence={"has_handle": 0.95}))).frame("Cup").slot("has_handle")
    assert (certain.value, certain.status, certain.confidence) == (False, "observed", 0.95)


def test_a_doubtful_belief_that_agrees_with_the_default_is_no_weaker_than_it():
    slot = picture(world(thing(confidence={"has_handle": 0.4}))).frame("Cup").slot("has_handle")
    assert (slot.value, slot.status, slot.confidence) == (True, "observed", 0.9)


def test_what_was_hardly_seen_somewhere_is_looked_for_where_it_is_usually_kept():
    beliefs = world(thing(confidence={"location": 0.2}))
    shown = picture(beliefs)
    assert shown.frame("Cup").slot("location").frame == "Shelf"
    seen = picture(world(thing(confidence={"location": 0.2}), on_shelf=[]))  # and there it is not
    assert seen.frame("Cup").slot("location").frame == "DiningTable"


def test_of_two_cups_the_one_that_is_surely_there_is_taken():
    beliefs = world(thing("cup_1", confidence={"location": 0.3}), thing("cup_2"))
    assert picture(beliefs, "bring a cup to the sink").frame("Cup").grounding.entity == "cup_2"


def test_a_name_that_is_only_a_hint_gives_way_to_the_looks():
    odd = thing("x", "Cup", confidence={"category": 0.3}, width=245, height=25, has_handle=False)
    shown = picture(world(odd), "bring the plate to the sink")
    assert shown.frame("Plate").grounding.entity == "x"
    assert any("may have been named a Cup (0.30), but it looks like a Plate" in remark for remark in shown.remarks)
    named = thing("x", "Cup", confidence={"category": 0.9}, width=245, height=25, has_handle=False)
    assert picture(world(named), "bring the plate to the sink").frame("Plate").grounding.entity is None


def test_confidence_has_to_be_a_number_between_0_and_1():
    with pytest.raises(ContractError):
        world(thing(confidence={"width": 1.5}))


# Learning ------------------------------------------------------------------------------


def told(*worlds, slot, kind="Cup"):
    known = generator()
    for beliefs in worlds:
        known.understand(InstructionInput("bring the cup to the sink"), beliefs)
        known.learn()
    return [e.value for e in known.knowledge.sightings(kind, slot)], known.knowledge


def test_one_cup_that_is_sent_three_times_teaches_one_lesson():
    once, a = told(world(thing(width=70)), slot="width")
    thrice, b = told(*[world(thing(width=70))] * 3, slot="width")
    assert once == thrice == [70.0]
    assert a.slots(a.kind("Cup"), "flat 7")["width"] == b.slots(b.kind("Cup"), "flat 7")["width"]
    several, _ = told(world(*(thing(f"cup_{n}", width=70) for n in range(3))), slot="width")
    assert several == [70.0] * 3


def test_a_habit_is_learned_from_several_visits():
    same_day, _ = told(*[world(thing(), visit="monday")] * 3, slot="location")
    assert same_day == ["DiningTable"]
    days, _ = told(*[world(thing(), visit=day) for day in ("monday", "tuesday", "wednesday")], slot="location")
    assert days == ["DiningTable"] * 3
    unknown, _ = told(*[world(thing())] * 3, slot="location")
    assert unknown == ["DiningTable"]
    moved, _ = told(world(thing()), world(on_shelf=[thing()]), world(thing()), slot="location")
    assert moved == ["DiningTable", "Shelf", "DiningTable"]


def test_a_doubtful_observation_counts_less():
    def confidence(sure):
        _, knowledge = told(world(thing(confidence={"location": sure}), on_shelf=[]), slot="location")
        slot = knowledge.slots(knowledge.kind("Cup"), "flat 7")["location"]
        return slot.typical, slot.confidence

    assert confidence(1.0)[1] < confidence(0.3)[1]  # one sure sighting elsewhere shakes the default more
    assert confidence(0.3)[0] == "Shelf"


def test_nothing_is_learned_from_a_thing_that_was_only_perhaps_a_cup():
    seen, _ = told(world(thing(confidence={"category": 0.5}, width=70)), slot="width")
    assert seen == []


def test_a_surer_observation_of_the_same_thing_replaces_the_other():
    seen, _ = told(world(thing(width=60, confidence={"width": 0.4})), world(thing(width=78)), slot="width")
    assert seen == [78.0]
    seen, _ = told(world(thing(width=78)), world(thing(width=60, confidence={"width": 0.4})), slot="width")
    assert seen == [78.0]
