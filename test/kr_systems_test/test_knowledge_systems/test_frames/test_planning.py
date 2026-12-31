"""Every action is one of KRROOD as well: what it expects and what it changes, in its query language."""

import dataclasses

import pytest
from krrood.entity_query_language.factories import a, literal
from krrood.planning.assertive_knowledge_action import AssertiveKnowledgeAction
from krrood.planning.exceptions import KnowledgeActionIsNotApplicable
from krrood.planning.state import State

from kr_systems.knowledge_systems.frames import KnowledgeBase, household, learn_library
from kr_systems.knowledge_systems.frames.frame_classes.actions import Navigating, PickingUp, Placing
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import DiningTable, Entity, Item, Robot, Shelf
from kr_systems.knowledge_systems.frames.frame_classes.expressions import parse
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind
from kr_systems.knowledge_systems.frames.frame_classes.symbolic import symbolic
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination


@pytest.fixture(scope="module")
def knowledge():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    return knowledge


@pytest.fixture
def scene():
    table, shelf = DiningTable(), Shelf()
    return Robot(location=table), Item(location=table), shelf


def test_what_is_so_after_one_action_is_what_the_next_one_expects(scene):
    robot, item, shelf = scene
    placing = Placing(robot=robot, target=item, destination=shelf)
    lifted = State().apply_action(action=PickingUp(robot=robot, target=item))
    with pytest.raises(KnowledgeActionIsNotApplicable):  # the robot is still at the table
        lifted.apply_action(action=placing)
    there = lifted.apply_action(action=Navigating(robot=robot, target=shelf))
    placed = there.apply_action(action=placing)
    assert literal(item).location.tolist(state=placed) == [shelf]
    assert literal(robot).hand_empty.tolist(state=placed) == [True]


def test_the_things_themselves_stay_as_they_are(scene):
    robot, item, _ = scene
    table = item.location
    State().apply_action(action=PickingUp(robot=robot, target=item))
    assert item.location is table and item.held is False and robot.hand_empty is True


def test_nothing_fits_what_is_not_known(scene):
    robot, item, _ = scene
    item.weight = None  # which could not even be compared with what the robot can carry
    with pytest.raises(KnowledgeActionIsNotApplicable):
        State().apply_action(action=PickingUp(robot=robot, target=item))


def test_two_actions_are_the_same_only_if_they_are_one(scene):
    robot, item, _ = scene
    one, other = PickingUp(robot=robot, target=item), PickingUp(robot=robot, target=item)
    assert one != other and one.is_same_as(other) and len({one, other, one}) == 2


def test_every_action_of_the_library_can_be_put_so(knowledge):
    """Its things are imagined, as they are for an answer."""
    imagination = Imagination(knowledge=knowledge, context="flat")
    assert len(knowledge.actions) > 70
    for kind in knowledge.actions:
        roles = {f.name: accepted_kind(kind, f.name) for f in dataclasses.fields(kind) if f.init}
        things = {
            name: imagination.thing(Designator(kind=accepted.__name__, tag=name), accepted)
            for name, accepted in roles.items()
            if isinstance(accepted, type) and issubclass(accepted, Entity)
        }
        action = imagination.make(kind, **things)
        assert isinstance(action, AssertiveKnowledgeAction)
        said = action.to_symbolic()
        said.precondition()
        after = State().apply_effects(*said.effects())
        for change in kind.transition().changes:
            slot, becomes = parse(change.slot), parse(change.becomes)
            wanted = symbolic(becomes, action)
            assert symbolic(slot, said).tolist(state=after) == [wanted], (kind, change)


def test_conditions_can_be_asked_of_many_things():
    light, heavy = Item(weight=0.2), Item(weight=9.0)
    item, robot = a(Item).from_(domain=[light, heavy]), Robot(payload=3.0)
    action = PickingUp(robot=robot, target=item)
    condition = symbolic(parse("target.weight <= robot.payload"), action)
    assert item.where(condition).tolist() == [light]
