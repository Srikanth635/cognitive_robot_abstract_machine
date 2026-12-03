"""
The objects lying free that a robot's grippers touch, which an action run in a
hypothetical world lets them go on touching.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.touched_free_objects import TouchedFreeObjects
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


# %% what the grippers touch
@pytest.fixture
def world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created anew for a test that
        moves an object.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture
def robot(world: World) -> PR2:
    """
    :return: The robot of the world.
    """
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    return robot


def test_a_gripper_may_go_on_touching_the_object_between_its_fingers(
    world: World, robot: PR2
) -> None:
    (milk,) = world.get_semantic_annotations_by_type(Milk)
    end_effector = robot.right_arm.end_effector
    milk.root.parent_connection.origin = HomogeneousTransformationMatrix(
        end_effector.tool_frame.global_transform.to_np(), reference_frame=world.root
    )

    allowances = TouchedFreeObjects(world=world, robot=robot).create_allowances()

    assert [
        (rule.body_group_a, rule.body_group_b)
        for rule in allowances
        if isinstance(rule, AllowCollisionBetweenGroups)
    ] == [(end_effector.bodies_with_collision, [milk.root])]


def test_grippers_touching_nothing_are_allowed_nothing(
    world: World, robot: PR2
) -> None:
    assert TouchedFreeObjects(world=world, robot=robot).create_allowances() == []
