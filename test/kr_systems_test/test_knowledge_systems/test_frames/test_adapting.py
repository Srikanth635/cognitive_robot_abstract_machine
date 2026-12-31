"""Frames made out of the nearest one, once something that nothing explains keeps coming back."""

import json

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    FrameGenerator,
    KnowledgeBase,
    Lookalike,
)
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep

SURFACES = {"table_1": "DiningTable", "worktop_1": "Countertop", "shelf_1": "Shelf", "sink_1": "Sink"}


def room(visit, *things, people=(), context="flat 7"):
    """Every thing is a name, a kind, a place and what else is known of it."""
    views = {
        place: {"things": [{"name": n, "category": c, "state": s} for n, c, at, s in things if at == place]}
        for place in SURFACES
    }
    data = {"context": context, "surfaces": SURFACES, "robot_at": "table_1", "visit": visit, "views": views}
    return Beliefs.from_data(data | {"people": [{"name": f"person {at}", "at": at} for at in people]})


def generator(describer=None, **options):
    return FrameGenerator(knowledge=KnowledgeBase(describer=describer or Lookalike()), **options)


def used(name, kind, place="worktop_1"):
    return name, kind, place, {"used": True}


# Situations ----------------------------------------------------------------------------


def test_the_nearest_situation_is_changed_when_something_odd_comes_again():
    known = generator()
    for visit in ("monday", "tuesday"):
        assert known.recognise(room(visit, used("knife_1", "Knife"))).problem  # used things, and no cook
    understood = known.recognise(room("wednesday", used("spoon_1", "Spoon")))
    assert understood.problem is None
    going_on = understood.representation().going_on
    assert going_on.frame == "CookingInProgressWithoutCook"
    frame = known.knowledge.situation(going_on.frame)
    assert frame.described_by.origin == "derived"
    assert [(t.name, t.expected) for t in frame.terminals.values()] == [("cook", False), ("used_tools", True)]
    assert "Like CookingInProgress, but nobody is at the countertop." in explain(known.knowledge, going_on.frame, "x")
    assert any("is a new situation (derived)" in line for line in understood.representation().new)
    assert not Upkeep(knowledge=known.knowledge).problems()


def test_it_is_no_special_case_of_what_it_contradicts():
    known = generator()
    for visit in ("monday", "tuesday", "wednesday"):
        known.recognise(room(visit, used("knife_1", "Knife")))
    assert not known.knowledge.is_case_of("CookingInProgressWithoutCook", "CookingInProgress")
    cooking = known.recognise(room("thursday", used("knife_1", "Knife"), people=["worktop_1"]))
    assert cooking.representation().going_on.frame == "CookingInProgress"


@pytest.mark.parametrize(
    "visit, thing",
    [
        ("tuesday", used("knife_1", "Knife")),  # still the same
        ("wednesday", ("jug_1", "Jug", "sink_1", {})),  # something else
    ],
)
def test_twice_may_be_chance(visit, thing):
    known = generator()
    for before in ("monday", "tuesday"):
        known.recognise(room(before, used("knife_1", "Knife")))
    assert known.recognise(room(visit, thing)).problem
    assert not known.knowledge.learned_situations


def test_another_room_is_another_occasion():
    known = generator()
    known.recognise(room("monday", used("knife_1", "Knife")))
    known.recognise(room(None, used("knife_1", "Knife")))
    assert known.recognise(room(None, used("knife_1", "Knife"))).problem  # nobody says that this is another day
    assert not known.recognise(room(None, used("knife_1", "Knife"), context="flat 8")).problem


def test_without_a_near_frame_what_was_seen_twice_makes_a_new_one():
    known = generator()
    known.recognise(room("monday", used("cup_1", "Cup", "shelf_1"), people=["shelf_1"]))
    known.recognise(room("tuesday", used("glass_1", "Glass", "shelf_1"), people=["shelf_1"]))
    going_on = known.recognise(room("wednesday", used("jug_1", "Jug", "shelf_1"), people=["shelf_1"])).representation()
    assert going_on.going_on.frame == "SomebodyAtShelfAndUsedVesselOnShelf"
    terminals = known.knowledge.situation(going_on.going_on.frame).terminals
    assert set(terminals) == {"somebody_at_shelf", "used_vessel_on_shelf"}


def test_a_single_sign_makes_no_situation():
    known = generator()
    for visit in ("monday", "tuesday", "wednesday", "thursday"):
        assert known.recognise(room(visit, people=["shelf_1"])).problem


def test_a_derived_situation_is_learned_from_and_saved(tmp_path):
    known = generator()
    for visit in ("monday", "tuesday", "wednesday", "thursday", "friday"):
        known.recognise(room(visit, used("knife_1", "Knife")))
    known.learn()
    name = "CookingInProgressWithoutCook"
    slot = known.knowledge.slots(known.knowledge.situation(name), "flat 7")["cook"]
    assert slot.typical is False and slot.confidence > 0.8
    known.knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert name in loaded.situations and loaded.odd_situations == known.knowledge.odd_situations != []
    data = json.loads((tmp_path / "learned.json").read_text())
    del data["odd_situations"]  # as saved before there were any
    (tmp_path / "old.json").write_text(json.dumps(data))
    assert KnowledgeBase.load(tmp_path / "old.json", Lookalike()).odd_situations == []


def test_nothing_is_kept_without_learning():
    known = generator(learning=False)
    for visit in ("monday", "tuesday", "wednesday"):
        assert known.recognise(room(visit, used("knife_1", "Knife"))).problem
    assert not known.knowledge.odd_situations


class Asked(Lookalike):
    times = 0

    def describe_situation(self, knowledge, clues):
        self.times += 1
        return ()


def test_a_describer_is_asked_less():
    describer = Asked()
    known = generator(describer)
    for visit in ("monday", "tuesday", "wednesday", "thursday"):
        known.recognise(room(visit, used("knife_1", "Knife")))
    assert describer.times == 2
