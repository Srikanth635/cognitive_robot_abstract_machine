"""
A plan of the pouring scene, with the cup in the gripper, sent to another process: read
back against the world rebuilt there, it refers to that world's entities.
"""

from __future__ import annotations

import pytest
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.exceptions import ReferencedEntityMissing
from llm_reasoner.inner_world.serialized_world import SerializedWorld

from ..development_world.pouring_scene import PouringScene


# %% the plan and the receiving world
@pytest.fixture
def plan(pouring_scene_with_held_cup: PouringScene) -> list[Action]:
    """
    :return: Parking both arms, driving in front of the bowl and pouring the held cup
        into it, of the scene's world.
    """
    scene = pouring_scene_with_held_cup
    return [
        ParkArmsAction(arms=scene.robot.all_arms),
        NavigateAction(
            planar_goal_pose=Pose2D.from_xy_yaw(
                x=1.7, y=2.9, yaw=0.0, reference_frame=scene.world.root
            )
        ),
        PouringAction(
            arm=scene.robot.right_arm,
            target_container=scene.bowl.root,
            source_container=scene.cup,
        ),
    ]


@pytest.fixture
def receiving_world(pouring_scene_with_held_cup: PouringScene) -> World:
    """
    :return: The scene's world, rebuilt as the receiving process rebuilds it.
    """
    return SerializedWorld.from_world(
        world=pouring_scene_with_held_cup.world
    ).to_world()


@pytest.fixture
def received_plan(plan: list[Action], receiving_world: World) -> list[Action]:
    """
    :return: The plan, read back against the receiving world.
    """
    return EntityReferencingPickle.from_object(written=plan).to_object(
        world=receiving_world
    )


# %% reading the plan back
def test_the_arms_to_park_are_those_of_the_receiving_world(
    received_plan: list[Action], plan: list[Action], receiving_world: World
) -> None:
    parking, _, _ = received_plan
    for received_arm, sent_arm in zip(parking.arms, plan[0].arms, strict=True):
        assert received_arm is receiving_world.find_world_entity_with_id(sent_arm.id)


def test_the_containers_poured_between_are_those_of_the_receiving_world(
    received_plan: list[Action], plan: list[Action], receiving_world: World
) -> None:
    _, _, pouring = received_plan
    sent_pouring = plan[2]
    assert (pouring.source_container, pouring.target_container) == (
        receiving_world.find_world_entity_with_id(sent_pouring.source_container.id),
        receiving_world.find_world_entity_with_id(sent_pouring.target_container.id),
    )


def test_the_goal_to_drive_to_is_the_same_pose_of_the_receiving_root(
    received_plan: list[Action], plan: list[Action], receiving_world: World
) -> None:
    _, driving, _ = received_plan
    goal = driving.planar_goal_pose
    assert goal.reference_frame is receiving_world.root
    assert goal.to_np() == pytest.approx(plan[1].planar_goal_pose.to_np())


def test_a_plan_read_against_a_world_without_its_entities_is_refused(
    plan: list[Action],
) -> None:
    with pytest.raises(ReferencedEntityMissing):
        EntityReferencingPickle.from_object(written=plan).to_object(world=World())
