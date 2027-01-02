"""
What a hand holds where only forces hold it, so that the digital twin does not know of
it.
"""

from types import SimpleNamespace

import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from kr_systems import Happening
from kr_systems.knowledge_systems.frames.digital_twin import Glass
from kr_systems.language_model_backend.held_by_forces import HeldByForces
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World

from ..test_planner.scene import Scene


class Closes(GraspingAction):
    """
    Fingers that close on something, in whatever state they are said to be.
    """

    life_cycle_state = LifeCycleValue.NOT_STARTED


def thought(*, thing, arm, happens):
    """
    :return: A step that runs and is about a thing. Its fingers have not closed yet.
    """
    node = SimpleNamespace(
        life_cycle_state=LifeCycleValue.RUNNING, descendants=[object.__new__(Closes)]
    )
    follower = SimpleNamespace(node=node)
    one = SimpleNamespace(thing=thing, arm=arm, happens={happens}, follower=follower)
    return SimpleNamespace(is_over=False, is_at_home=True, one=one)


@pytest.fixture
def scene():
    """
    :return: The HSR and a glass that it does not hold as far as the twin knows.
    """
    scene = Scene(world=World.create_with_root_body(root_body_name="root"))
    RobotSpecification(semantic_annotation_type=HSRB).spawn(world=scene.world)
    scene.add_thing(name="glass", annotation_type=Glass, x=2.0, y=0.0)
    return scene


def touched_by(*, world):
    """
    :return: The bodies that the glass must not touch.
    """
    glass = world.get_body_by_name(name="glass")
    manager = world.collision_manager
    manager.update_collision_matrix()
    checked = manager.collision_matrix.checked_distances
    return {each for pair in checked if glass in pair for each in pair} - {glass}


@pytest.fixture
def robot(scene):
    return scene.world.get_semantic_annotations_by_type(semantic_annotation_type=HSRB)[
        0
    ]


@pytest.fixture
def glass(scene):
    return scene.world.get_semantic_annotations_by_type(semantic_annotation_type=Glass)[
        0
    ]


@pytest.fixture
def taking(robot, glass):
    return thought(thing=glass, arm=robot.all_arms[0], happens=Happening.TAKEN)


def close_fingers(*, taking):
    """
    Says that the fingers have closed, while the action still goes on.
    """
    (closes,) = taking.one.follower.node.descendants
    closes.life_cycle_state = LifeCycleValue.SUCCEEDED


def test_a_robot_does_not_avoid_what_it_holds(scene, robot, glass, taking):
    world, (arm,) = scene.world, robot.all_arms
    executor = SimpleNamespace(context=SimpleNamespace(world=world))
    putting = thought(thing=glass, arm=arm, happens=Happening.LET_GO)
    held = HeldByForces(shared=SimpleNamespace(thoughts=[taking, putting]))
    world.collision_manager.put_temporary_rules_in_force(
        rules=[
            AvoidCollisionBetweenGroups(
                body_group_a=[*arm.end_effector.bodies_with_collision],
                body_group_b=[glass.root],
            )
        ]
    )
    before = touched_by(world=world)
    held.after_tick(executor=executor)
    assert before and touched_by(world=world) == before

    close_fingers(taking=taking)
    held.after_tick(executor=executor)
    assert touched_by(world=world) == before - {*robot.bodies_with_collision}

    taking.is_over = True
    putting.one.follower.node.life_cycle_state = LifeCycleValue.SUCCEEDED
    held.after_tick(executor=executor)
    assert touched_by(world=world) == before


def test_a_trial_has_in_the_hand_what_is_held(scene, robot, taking):
    world, (arm,) = scene.world, robot.all_arms
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world, extensions=[RobotAccess(robot=robot)]
        )
    )
    held = HeldByForces(shared=SimpleNamespace(thoughts=[taking]))
    close_fingers(taking=taking)
    held.after_tick(executor=executor)
    trial = held.trial_like(trial=executor.child_chooser.trial)
    seen = []

    class Looks:
        def build_for_trial(self, *, world):
            copied = world.get_body_by_name(name="glass")
            seen.append(copied.parent_kinematic_structure_entity.name)
            (robot,) = world.get_semantic_annotations_by_type(
                semantic_annotation_type=HSRB
            )
            return ParkArmsAction(arms=[*robot.all_arms])

        def carry_over_conditions(self):
            pass

    assert trial.succeeds(rebuild=Looks())
    assert seen == [arm.end_effector.tool_frame.name]
    copied = trial._copy().get_body_by_name(name="glass")
    assert copied.parent_kinematic_structure_entity.name == world.root.name
