"""
What counts as being in a hand if the digital twin does not say so.
"""

import pytest
from kr_systems.knowledge_systems.frames.digital_twin import Glass
from kr_systems.world.world_agent import HeldBy, IsFree, ThingsInHands
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World

from ..test_planner.scene import Scene


@pytest.fixture
def robot():
    """
    :return: The HSR with open fingers, and a glass between them.
    """
    scene = Scene(world=World.create_with_root_body(root_body_name="root"))
    robot = RobotSpecification(semantic_annotation_type=HSRB).spawn(world=scene.world)
    scene.add_thing(name="glass", annotation_type=Glass, x=2.0, y=0.0)
    return robot


def put_glass(*, robot, sideways):
    """
    Puts the glass between the fingertips, or beside there.

    :param sideways: How far towards one of the fingers, in m.
    :return: The glass.
    """
    world, hand = robot._world, robot.all_arms[0].end_effector
    (glass,) = world.get_semantic_annotations_by_type(semantic_annotation_type=Glass)
    thumb, finger = (
        each.global_transform.to_np()[:3, 3] for each in hand.fingertips.both
    )
    middle = (thumb + finger) / 2
    middle += sideways * (thumb - finger) / max(abs(thumb - finger).max(), 1e-6)
    pose = hand.tool_frame.global_transform.to_np().copy()
    pose[:3, 3] = middle
    glass.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        data=pose, reference_frame=world.root
    )
    return glass


def test_a_thing_between_both_fingers_is_held(robot):
    glass = put_glass(robot=robot, sideways=0.0)
    (arm,) = robot.all_arms
    assert HeldBy(thing=glass)() is arm
    assert ThingsInHands(robot=robot)() == [glass.root]
    assert not IsFree(hand=arm.end_effector).said


def test_a_thing_beside_one_finger_is_not_held(robot):
    glass = put_glass(robot=robot, sideways=0.2)
    assert HeldBy(thing=glass)() is None
    assert ThingsInHands(robot=robot)() == []
