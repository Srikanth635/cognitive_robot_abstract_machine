import pytest

from kr_systems.knowledge_systems.frames import KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.frame_classes.actions import (
    ACTIONS,
    PickingUp,
    Searching,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cup, Entity, Item, Robot, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind, own_slots
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination


def check(action, name):
    return getattr(type(action), name).check(action)


def test_is_a_is_inheritance():
    assert Cup.lineage() == [Cup, Vessel, Item, Entity]
    assert set(own_slots(Vessel)) == {"capacity"}
    assert accepted_kind(PickingUp, "target") is Item


def test_an_instance_starts_with_the_defaults_of_its_class():
    cup = Cup()
    assert (cup.weight, cup.beliefs["weight"].status, cup.beliefs["weight"].confidence) == (0.3, Status.DEFAULT, 0.5)
    assert cup.present is True  # inherited from Item
    assert Item().beliefs["width"].status is Status.UNKNOWN


def test_observations_replace_defaults_and_outlast_them():
    cup = Cup()
    cup.observe("weight", 0.5)
    cup.assume(own_slots(Cup)["weight"], 0.3)
    assert (cup.weight, cup.beliefs["weight"].status) == (0.5, Status.OBSERVED)


def test_expectations_are_methods_with_repairs(imagination):
    robot, cup = Robot(), Cup()
    cup.observe("present", False)
    action = PickingUp(robot=robot, target=cup)
    assert check(action, "target_is_found").verdict is Verdict.VIOLATED
    repair = PickingUp.target_is_found.repair(action, imagination)
    assert isinstance(repair, Searching) and repair.target is cup
    assert PickingUp.target_is_light_enough.is_repairable is False


def test_what_is_missing_leaves_an_expectation_open():
    action = PickingUp(robot=Robot(), target=Cup())
    assert check(action, "target_is_near").verdict is Verdict.UNKNOWN


def test_a_verdict_knows_what_it_rests_on():
    heavy = Item()
    heavy.observe("weight", 9.0)
    result = check(PickingUp(robot=Robot(), target=heavy), "target_is_light_enough")
    assert result.verdict is Verdict.VIOLATED
    rests_on = {(reading.frame.kind, reading.name) for reading in result.readings}
    assert {("Item", "weight"), ("Robot", "payload")} <= rests_on


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=Lookalike())


@pytest.fixture
def imagination(knowledge):
    return Imagination(knowledge=knowledge, context="k")


def test_things_are_shared(imagination):
    assert imagination.the("Cup", Item).location is imagination.the("Shelf", Surface)
    assert imagination.the("Apple", Item).location is not imagination.the("Shelf", Surface)


def test_every_expectation_reads_as_a_sentence():
    for action in ACTIONS:
        for expectation in action.written_expectations():
            assert " " in str(expectation)
