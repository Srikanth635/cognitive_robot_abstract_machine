"""
The coordinator is asked before the robot moves.

What it finds out by asking Claude Haiku is in the folder ``recorded``, so that no model
is needed here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kr_systems.coordinator_oo import Coordinator
from kr_systems.coordinator_sdt import all_five
from kr_systems.knowledge_core import Model, NobodyThere
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from kr_systems.planner_sdt.advised_carrying import AdvisedCarrier, AdvisedErrand
from kr_systems.planner_sdt.planning import Planner

from .carriers import put_in_hand


class Silent(Model):
    """
    A model that never answers.
    """

    name = "claude-haiku-5-5"

    def answer(self, question):
        raise NobodyThere("nobody is there")


def advised_carrier(*, robot: PR2, memory: Path) -> AdvisedCarrier:
    """
    :param memory: What the coordinator and the five systems remember.
    """
    experts = all_five(robot._world, "kitchen", keep=memory)
    return AdvisedCarrier(
        robot=robot,
        coordinator=Coordinator(experts=experts, memory=memory / "coordinator.json"),
        model=Silent(),
    )


@pytest.fixture
def remembering(robot, tmp_path) -> AdvisedCarrier:
    """
    Remembers what was found out for this scene.
    """
    recorded = Path(__file__).with_name("recorded")
    memory = tmp_path / "memory"
    shutil.copytree(recorded, memory)
    return advised_carrier(robot=robot, memory=memory)


@pytest.fixture
def forgetful(robot, tmp_path) -> AdvisedCarrier:
    """
    Remembers nothing, and nobody answers.
    """
    return advised_carrier(robot=robot, memory=tmp_path)


def test_knife_is_brought_as_advised(remembering, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    remembering.carry_out(action=step.action, goal=comparison)
    advised = variable(AdvisedErrand, domain=remembering.advised)
    (done,) = entity(advised).where(advised.succeeded).tolist()
    assert done.errand.thing is step.action.thing
    assert comparison.is_in_spot(thing=step.action.thing, spot=step.action.spot)
    assert [each.action.__name__ for each in done.actions] == [
        "PickUpAction",
        "PlaceAction",
    ]
    assert done.undecided == []
    assert all(each.step.ending.ended.is_well for each in done.actions)


def test_robot_does_not_begin_while_something_is_open(forgetful, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    hands = [arm.end_effector.tool_frame for arm in forgetful.robot.all_arms]
    before = [hand.global_transform.to_np().tolist() for hand in hands]
    forgetful.carry_out(action=step.action, goal=comparison)
    (advised,) = forgetful.advised
    assert not advised.is_decided
    assert not advised.succeeded
    assert len(advised.undecided) > 0
    assert [hand.global_transform.to_np().tolist() for hand in hands] == before


def test_what_is_held_is_only_put_down(forgetful, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    put_in_hand(thing=step.action.thing, arm=forgetful.robot.all_arms[0])
    forgetful.carry_out(action=step.action, goal=comparison)
    assert [
        [each.action.__name__ for each in advised.actions]
        for advised in forgetful.advised
    ] == [["PlaceAction"], ["PlaceAction"]]


def test_coordinator_hears_of_what_stands_near(forgetful, scene, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    near = scene.put_at(want=comparison.wanted[0])
    forgetful.carry_out(action=step.action, goal=comparison)
    pick_up, put_down = forgetful.advised[0].actions
    assert near in put_down.around
    assert near not in pick_up.around


def test_plate_loses_the_region_on_its_top_before_it_is_carried(scene):
    plate = scene.add_thing(name="plate", annotation_type=Plate, x=0, y=0)
    with scene.world.modify_world():
        region = plate.calculate_supporting_surface()
    AdvisedCarrier._forget_top(thing=plate)
    assert plate.supporting_surface is None
    assert region not in scene.world.kinematic_structure_entities
