"""
An action of the robot tried in a hypothetical world: the PR2 raises its torso, alone,
where nothing is in its way, and in the pouring scene with the cup in its right gripper,
where the cup runs into the countertop above it.
"""

from __future__ import annotations

import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction
from llm_reasoner.inner_world.contact_policy import OnlyTheHoldingHand
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.situations import Situation
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)

from ..development_world.pouring_scene import PouringScene
from .scene_names import BesideTheHeldCupName, RobotBodyName


# %% the torso
def raised_torso(*, robot: PR2) -> dict[str, float]:
    """
    :return: The positions of the torso's joints when it is raised, by joint name.
    """
    raised = robot.get_torso().get_joint_state_by_type(TorsoState.HIGH)
    return {
        connection.name.name: target
        for connection, target in zip(raised.connections, raised.target_values)
    }


def torso_positions(*, robot: PR2, world: World) -> dict[str, float]:
    """
    :return: The positions of the torso's joints in the world, by joint name.
    """
    return {
        name: world.get_connection_by_name(name).position
        for name in raised_torso(robot=robot)
    }


def try_raising_the_torso(
    *, mirror: PhysicsMirror, robot: PR2, watched: WatchedBodies
) -> tuple[TriedAction, dict[str, float]]:
    """
    :return: How raising the torso went in a hypothetical world of the mirror, and where
        the torso's joints were at its end.
    """
    with mirror.hypothetical_world() as hypothetical:
        tried = ActionTrial(
            hypothetical=hypothetical, robot=robot, watched=watched
        ).try_action(action=MoveTorsoAction(torso_state=TorsoState.HIGH))
        return tried, torso_positions(robot=robot, world=hypothetical.world)


# %% where nothing is in the way
@pytest.fixture
def lone_robot(pr2_world_copy: World) -> PR2:
    """
    :return: The PR2 in a world of its own.
    """
    (robot,) = pr2_world_copy.get_semantic_annotations_by_type(PR2)
    return robot


@pytest.fixture
def lone_robot_mirror(pr2_world_copy: World) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the PR2's world, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=pr2_world_copy)
    yield mirror
    mirror.stop()


def test_a_tried_action_is_performed_in_the_hypothetical_world_alone(
    pr2_world_copy, lone_robot, lone_robot_mirror
):
    """
    The torso is raised in the hypothetical world, the palm is told to move with it, and
    the torso stays down in the believed world.
    """
    world = pr2_world_copy
    palm = world.get_body_by_name(RobotBodyName.RIGHT_PALM)
    before = torso_positions(robot=lone_robot, world=world)

    tried, at_the_end = try_raising_the_torso(
        mirror=lone_robot_mirror,
        robot=lone_robot,
        watched=WatchedBodies(bodies=[palm]),
    )

    assert tried.failure is None
    assert at_the_end == pytest.approx(raised_torso(robot=lone_robot), abs=0.02)
    assert torso_positions(robot=lone_robot, world=world) == before
    assert (
        tried.run.detected_events[0].kind,
        tried.run.detected_events[0].individuals,
    ) == (
        DetectedEventKind.TRANSLATION_STARTED,
        (palm.id,),
    )


# %% where the held cup runs into the countertop
@pytest.fixture
def raising_the_held_cup(
    pouring_scene_with_held_cup: PouringScene, scene_mirror: PhysicsMirror
) -> TriedAction:
    """
    :return: How raising the torso went, with the cup expected to touch nothing but the
        right gripper holding it.
    """
    scene = pouring_scene_with_held_cup
    tried, _ = try_raising_the_torso(
        mirror=scene_mirror,
        robot=scene.robot,
        watched=WatchedBodies(
            bodies=[scene.cup.root],
            contact_policy=OnlyTheHoldingHand(
                held=scene.cup.root, hand=scene.robot.right_arm.end_effector
            ),
        ),
    )
    return tried


def test_an_action_that_is_stopped_fails(raising_the_held_cup):
    assert isinstance(raising_the_held_cup.failure, MotionMadeNoProgress)


def test_what_stopped_the_action_is_an_unexpected_contact(
    raising_the_held_cup, pouring_scene_with_held_cup
):
    """
    The hand touches the countertop, through the cup it holds.
    """
    scene = pouring_scene_with_held_cup
    unexpected = {
        held.situation
        for held in raising_the_held_cup.run.held_situations
        if held.situation.relation is RelationDefinition.UNEXPECTED_CONTACT
    }

    assert (
        Situation(
            relation=RelationDefinition.UNEXPECTED_CONTACT,
            individuals=(
                scene.robot.right_arm.end_effector.id,
                scene.world.get_body_by_name(BesideTheHeldCupName.COUNTERTOP).id,
            ),
        )
        in unexpected
    )


def test_the_cup_held_throughout_is_not_lost(
    raising_the_held_cup, pouring_scene_with_held_cup
):
    """
    The right gripper holds the cup from the start of the run to its end.
    """
    scene = pouring_scene_with_held_cup
    holds = [
        (held.situation, held.span.start, held.span.end)
        for held in raising_the_held_cup.run.held_situations
        if held.situation.relation
        in (RelationDefinition.HOLDS, RelationDefinition.HOLD_LOST)
    ]

    assert holds == [
        (
            Situation(
                relation=RelationDefinition.HOLDS,
                individuals=(scene.robot.right_arm.end_effector.id, scene.cup.root.id),
            ),
            0.0,
            raising_the_held_cup.run.duration,
        )
    ]
