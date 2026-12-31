import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cup, Item, Jug, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.conflicts import (
    ContradictsPerson,
    DisputedFact,
    InconsistentReadings,
)
from kr_systems.knowledge_systems.frames.knowledge.describer import Looks
from kr_systems.knowledge_systems.frames.knowledge.evidence import Episode, Evidence, Observation, Source
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination

LIKE_A_JUG = Looks(features={"width": 78.0, "height": 240.0, "has_handle": True}, context="k")


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=Lookalike())


def seen(knowledge, context, *observations, source=Source.SIMULATION, confirmed=()):
    return knowledge.absorb(
        Episode(
            context=context,
            source=source,
            observations=[Observation(kind=k, slot=s, value=v) for k, s, v in observations],
            confirmed=list(confirmed),
        )
    )


def believed(knowledge, kind, slot, context=None):
    return knowledge.slots(knowledge.kind(kind), context)[slot].typical


def test_an_odd_kitchen_changes_only_its_own_defaults(knowledge):
    for _ in range(20):
        seen(knowledge, "odd", ("Cup", "location", "Sink"))
    assert believed(knowledge, "Cup", "location", "odd") == "Sink"
    assert believed(knowledge, "Cup", "location") == "Shelf"
    assert believed(knowledge, "Cup", "location", "never visited") == "Shelf"


def test_many_kitchens_change_the_stereotype(knowledge):
    for number in range(3):
        seen(knowledge, f"kitchen {number}", ("Cup", "location", "Countertop"))
    assert believed(knowledge, "Cup", "location") == "Countertop"


def test_real_execution_outweighs_simulation(knowledge):
    seen(knowledge, "k", ("Apple", "location", "Sink"), source=Source.EXECUTION)
    seen(knowledge, "k", ("Apple", "location", "Shelf"))
    seen(knowledge, "k", ("Apple", "location", "Shelf"))
    assert believed(knowledge, "Apple", "location", "k") == "Sink"


def test_a_person_is_not_outvoted_but_asked_again(knowledge):
    knowledge.record(Evidence(kind="Cup", slot="location", value="Shelf", source=Source.PERSON, context="k"))
    assert seen(knowledge, "k", ("Cup", "location", "Sink")) == []
    assert seen(knowledge, "k", ("Cup", "location", "Sink")) == []
    (conflict,) = seen(knowledge, "k", ("Cup", "location", "Sink"))
    assert isinstance(conflict, ContradictsPerson)
    assert believed(knowledge, "Cup", "location", "k") == "Shelf"
    knowledge.settle(conflict, "Sink")
    assert believed(knowledge, "Cup", "location", "k") == "Sink"
    assert knowledge.conflicts == []


def test_a_person_can_speak_for_every_kitchen(knowledge):
    conflict = DisputedFact(kind="Cup", slot="weight", context="k", said=9.0, objection="")
    knowledge.settle(conflict, 0.5, everywhere=True)
    assert believed(knowledge, "Cup", "weight", "anywhere") == 0.5


def test_only_critical_disagreement_is_a_conflict(knowledge):
    for weight, place in ((0.7, "Sink"), (1.7, "Shelf"), (0.7, "Countertop")):
        assert seen(knowledge, "k", ("Jug", "weight", weight), ("Jug", "location", place)) == []
    found = seen(knowledge, "k", ("Jug", "weight", 1.7), ("Jug", "location", "DiningTable"))
    assert [(type(c), c.slot) for c in found] == [(InconsistentReadings, "weight")]


def test_learned_kinds_are_real_dataclasses(knowledge):
    pitcher = knowledge.kind_or_new("Gourd", Item)
    assert pitcher.__base__ is Item and knowledge.is_bare("Gourd")
    knowledge.learn_kind(*knowledge.describer.describe(knowledge, "Gourd", Item, LIKE_A_JUG))
    pitcher = knowledge.kind("Gourd")
    assert dataclasses.is_dataclass(pitcher) and pitcher.__base__ is Vessel
    assert (pitcher().weight, pitcher().beliefs["weight"].confidence) == (0.9, 0.2)
    assert knowledge.origin(pitcher) is Origin.BORROWED


def test_a_thing_changes_class_when_it_is_recognised(knowledge):
    imagination = Imagination(knowledge=knowledge, context="k")
    pitcher = imagination.the("Gourd", Item)
    pitcher.observe("height", 210.0)
    knowledge.learn_kind(*knowledge.describer.describe(knowledge, "Gourd", Item, LIKE_A_JUG))
    imagination.recognise()
    assert isinstance(pitcher, Vessel)
    assert (pitcher.weight, pitcher.height) == (0.9, 210.0)


def test_nothing_is_borrowed_from_something_too_different(knowledge):
    looks = Looks(features={"width": 190.0, "height": 180.0, "has_handle": False}, context="k")
    assert knowledge.describer.describe(knowledge, "Melon", Item, looks) == ()
    assert knowledge.describer.nearest(knowledge, Item, LIKE_A_JUG) is Jug


def test_provisional_until_it_has_fitted_often_enough(knowledge):
    knowledge.kind_or_new("Gourd", Item)
    for _ in range(3):
        assert knowledge.is_provisional("Gourd")
        seen(knowledge, "k", confirmed=["Gourd"])
    assert not knowledge.is_provisional("Gourd")


def learn_age(knowledge):
    knowledge.learn_slot(Item, Slot(name="age", unit="days"))


def test_learning_does_not_touch_the_written_classes(knowledge):
    learn_age(knowledge)
    other = KnowledgeBase(describer=Lookalike())
    assert "age" in knowledge.slots(Cup) and "age" not in other.slots(Cup)
    assert not hasattr(Cup, "age")
    cup = Imagination(knowledge=knowledge, context="k").the("Cup", Item)
    assert cup.age is None  # but the cups this knowledge base imagines have it


def test_everything_survives_saving(knowledge, tmp_path):
    learn_age(knowledge)
    knowledge.learn_kind(*knowledge.describer.describe(knowledge, "Gourd", Item, LIKE_A_JUG))
    for weight in (0.7, 1.7, 0.7, 1.7):
        seen(knowledge, "k", ("Jug", "weight", weight), ("Gourd", "age", 40.0))
    knowledge.settle(DisputedFact(kind="Cup", slot="weight", context="k", said=9.0, objection=""), 0.4)
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert loaded == knowledge and loaded.conflicts
    assert loaded.slots(loaded.kind("Gourd"), "k") == knowledge.slots(knowledge.kind("Gourd"), "k")


def test_kinds_can_build_on_learned_kinds(knowledge, tmp_path):
    for name, parent in (("Pot", "Vessel"), ("Teapot", "Pot")):
        knowledge.learn_kind(
            Description(
                name=name,
                parent=parent,
                summary="",
                origin=Origin.MODEL,
                defaults={"weight": Default(value=1.0, confidence=0.5)},
            )
        )
    knowledge.save(tmp_path / "learned.json")
    teapot = KnowledgeBase.load(tmp_path / "learned.json", Lookalike()).kind("Teapot")
    assert [k.__name__ for k in teapot.lineage()] == ["Teapot", "Pot", "Vessel", "Item", "Entity"]


def test_values_can_be_traced(knowledge):
    seen(knowledge, "other", ("Cup", "location", "Sink"))
    seen(knowledge, "k", ("Cup", "location", "Sink"))
    reasons = knowledge.reasoned_slots(Cup, "k")["location"].reasons
    assert [r.split(":")[0] for r in reasons] == [
        "Cup class, handwritten",
        "votes of 1 contexts",
        "1 observations in k",
    ]
