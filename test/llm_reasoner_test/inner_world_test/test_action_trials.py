"""
Actions of the robot tried in a hypothetical world, kept clear of what is around it:

the PR2 raises its torso alone, below a slab in its way, and in the pouring scene with
the cup in its right gripper below the countertop; it raises and lowers its torso as one
plan, alone and below the slab.
"""

from __future__ import annotations

import numpy as np
import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction, TriedPlan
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
from .commanded_joints import CommandedJoint
from .scene_names import JointName, RobotBodyName


# %% the torso
def torso_targets(*, robot: PR2, state: TorsoState) -> dict[str, float]:
    """
    :return: The positions of the torso's joints in the state, by joint name.
    """
    joint_state = robot.get_torso().get_joint_state_by_type(state)
    return {
        connection.name.name: target
        for connection, target in zip(
            joint_state.connections, joint_state.target_values
        )
    }


def torso_positions(*, robot: PR2, world: World) -> dict[str, float]:
    """
    :return: The positions of the torso's joints in the world, by joint name.
    """
    return {
        name: world.get_connection_by_name(name).position
        for name in torso_targets(robot=robot, state=TorsoState.HIGH)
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

    assert tried.evidence is None
    assert at_the_end == pytest.approx(
        torso_targets(robot=lone_robot, state=TorsoState.HIGH), abs=0.02
    )
    assert torso_positions(robot=lone_robot, world=world) == before
    assert (
        tried.run.detected_events[0].kind,
        tried.run.detected_events[0].individuals,
    ) == (
        DetectedEventKind.TRANSLATION_STARTED,
        (palm.id,),
    )


# %% the servos from one action to the next
def test_a_servo_pressed_against_its_joint_limit_follows_again_once_an_action_is_tried(
    lone_robot: PR2, lone_robot_mirror: PhysicsMirror
) -> None:
    with lone_robot_mirror.hypothetical_world() as hypothetical:
        head_tilt = CommandedJoint(
            hypothetical=hypothetical, joint_name=JointName.HEAD_TILT
        )
        head_tilt.press_against_lower_limit(commanded_beyond=1.0)

        ActionTrial(
            hypothetical=hypothetical,
            robot=lone_robot,
            watched=WatchedBodies(bodies=[]),
        ).try_action(action=MoveTorsoAction(torso_state=TorsoState.LOW))
        head_tilt.command_move(distance=0.2)

        assert head_tilt.settled_position() == pytest.approx(
            head_tilt.lower_limit + 0.2, abs=0.01
        )


# %% where something is in the way
@pytest.fixture
def raising_the_torso_below_the_slab(
    pr2_world_copy, lone_robot, slab_above_the_lone_robot
) -> TriedAction:
    """
    :return: How raising the torso went below the slab, watching the slab.
    """
    mirror = PhysicsMirror(believed_world=pr2_world_copy)
    tried, _ = try_raising_the_torso(
        mirror=mirror,
        robot=lone_robot,
        watched=WatchedBodies(bodies=[slab_above_the_lone_robot]),
    )
    mirror.stop()
    return tried


def test_an_action_kept_from_what_is_in_its_way_fails(raising_the_torso_below_the_slab):
    assert (
        raising_the_torso_below_the_slab.evidence.failure_kind
        == MotionMadeNoProgress.__name__
    )


def test_a_plan_stops_at_the_action_that_failed(
    pr2_world_copy, lone_robot, slab_above_the_lone_robot
):
    mirror = PhysicsMirror(believed_world=pr2_world_copy)
    with mirror.hypothetical_world() as hypothetical:
        tried = ActionTrial(
            hypothetical=hypothetical,
            robot=lone_robot,
            watched=WatchedBodies(bodies=[slab_above_the_lone_robot]),
        ).try_plan(
            actions=[
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                MoveTorsoAction(torso_state=TorsoState.LOW),
            ]
        )
    mirror.stop()

    assert len(tried.tried_actions) == 1
    assert tried.evidence.failure_kind == MotionMadeNoProgress.__name__


def test_what_is_in_the_way_of_an_action_is_not_touched(
    raising_the_torso_below_the_slab,
):
    assert [
        held
        for held in raising_the_torso_below_the_slab.run.held_situations
        if held.situation.relation is RelationDefinition.IN_CONTACT_WITH
    ] == []


# %% a plan of actions
@pytest.fixture
def raising_and_lowering_the_torso(
    lone_robot, lone_robot_mirror
) -> tuple[TriedPlan, dict[str, float]]:
    """
    :return: How raising and then lowering the torso of the lone robot went as one plan,
        and where the torso's joints were at its end.
    """
    with lone_robot_mirror.hypothetical_world() as hypothetical:
        tried = ActionTrial(
            hypothetical=hypothetical,
            robot=lone_robot,
            watched=WatchedBodies(bodies=[]),
        ).try_plan(
            actions=[
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                MoveTorsoAction(torso_state=TorsoState.LOW),
            ]
        )
        return tried, torso_positions(robot=lone_robot, world=hypothetical.world)


def test_a_plan_whose_actions_all_succeed_succeeds(raising_and_lowering_the_torso):
    tried, _ = raising_and_lowering_the_torso

    assert [action.evidence for action in tried.tried_actions] == [None, None]
    assert tried.evidence is None


def test_each_action_of_a_plan_starts_where_the_one_before_left_the_world(
    raising_and_lowering_the_torso, lone_robot
):
    _, at_the_end = raising_and_lowering_the_torso

    assert at_the_end == pytest.approx(
        torso_targets(robot=lone_robot, state=TorsoState.LOW), abs=0.02
    )


def torso_trajectory(*, tried: TriedAction, robot: PR2) -> np.ndarray:
    """
    :return: Where the torso lift joint was at each tick of the tried action.
    """
    joint = robot.get_torso().get_joint_state_by_type(TorsoState.HIGH).connections[0]
    return tried.trajectory.degree_of_freedom_positions(name=str(joint.dof.name))


def test_a_trajectory_has_a_row_for_every_tick_from_the_start_on(
    raising_and_lowering_the_torso,
):
    tried, _ = raising_and_lowering_the_torso
    trajectory = tried.tried_actions[0].trajectory

    assert trajectory.times[0] == 0.0
    assert np.all(np.diff(trajectory.times) > 0.0)
    assert trajectory.positions.shape == (
        len(trajectory.times),
        len(trajectory.degree_of_freedom_names),
    )


def test_the_trajectory_of_each_action_follows_the_torso(
    raising_and_lowering_the_torso, lone_robot
):
    tried, _ = raising_and_lowering_the_torso
    high, low = (
        lone_robot.get_torso().get_joint_state_by_type(state).target_values[0]
        for state in (TorsoState.HIGH, TorsoState.LOW)
    )
    raising, lowering = (
        torso_trajectory(tried=action, robot=lone_robot)
        for action in tried.tried_actions
    )

    assert (raising[-1], lowering[0], lowering[-1]) == pytest.approx(
        (high, high, low), abs=0.02
    )


# %% what the robot may touch
@pytest.fixture
def robot_trial(scene_mirror, pouring_scene) -> Iterator[ActionTrial]:
    """
    :return: A trial of actions of the pouring scene's robot, in a hypothetical world in
        use until the test ends.
    """
    with scene_mirror.hypothetical_world() as hypothetical:
        yield ActionTrial(
            hypothetical=hypothetical,
            robot=pouring_scene.robot,
            watched=WatchedBodies(bodies=[]),
        )


def checked_pairs(*, trial: ActionTrial) -> list[tuple[bool, bool]]:
    """
    :return: For every pair of bodies the trial's world is checked for while an action
        is tried, whether each of the two is the robot's.
    """
    manager = trial.hypothetical.world.collision_manager
    rules = trial.create_allowed_collision_rules()
    manager.put_temporary_rules_in_force(rules)
    robot_bodies = set(
        trial.hypothetical.world.rebind_world_entities(trial.robot).bodies
    )
    floors = {
        floor.root
        for floor in trial.hypothetical.world.get_semantic_annotations_by_type(Floor)
    }
    pairs = [
        (check.body_a in robot_bodies, check.body_b in robot_bodies)
        for check in manager.collision_matrix.collision_checks
        if not floors & {check.body_a, check.body_b}
    ]
    floor_pairs = [
        check
        for check in manager.collision_matrix.collision_checks
        if floors & {check.body_a, check.body_b}
    ]
    manager.take_temporary_rules_out_of_force(rules)
    assert floor_pairs == []
    return pairs


def test_the_robot_may_touch_itself_and_its_floor(robot_trial):
    assert (True, True) not in checked_pairs(trial=robot_trial)


def test_the_robot_kept_from_touching_itself_may_touch_its_floor_alone(robot_trial):
    robot_trial.self_collisions_avoided = True

    assert (True, True) in checked_pairs(trial=robot_trial)


# %% where the held cup is below the countertop
@pytest.fixture
def raising_the_held_cup(
    pouring_scene_with_held_cup: PouringScene, scene_mirror: PhysicsMirror
) -> TriedAction:
    """
    :return: How raising the torso went in the pouring scene, with the cup expected to
        touch nothing but the right gripper holding it.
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


def test_an_action_kept_clear_of_the_countertop_succeeds(raising_the_held_cup):
    assert raising_the_held_cup.evidence is None


def test_the_held_cup_touches_nothing_unexpected(raising_the_held_cup):
    assert [
        held
        for held in raising_the_held_cup.run.held_situations
        if held.situation.relation is RelationDefinition.UNEXPECTED_CONTACT
    ] == []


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
