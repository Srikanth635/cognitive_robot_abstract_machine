"""
While a thing is carried to where it is put down, nothing may be touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.executor import Executor, TickingExecutorExtension
from cramph.statechart import Statechart
from kr_systems.careful_execution.touch_nothing_on_the_way import TouchNothingOnTheWay
from kr_systems.knowledge_systems.frames.digital_twin import Glass
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
    MilkCarton,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from ..test_coordinator.small_scene import pull_arms_in
from ..test_planner.carriers import put_in_hand
from ..test_planner.scene import Scene

# %% a hand that has something between it and where it puts a glass


@dataclass(kw_only=True)
class Closest(TickingExecutorExtension):
    """
    Sees how close two bodies get.
    """

    moved: Body
    """
    What is carried.
    """

    other: Body
    """
    What is in the way.
    """

    distance: float = field(default=1.0, init=False)
    """
    The least so far, in m, and below 0 if one was inside the other.
    """

    def after_tick(self, *, executor: Executor) -> None:
        detector = executor.context.world.collision_manager.collision_detector
        found = detector.check_collision_between_bodies(
            body_a=self.moved, body_b=self.other, distance=0.05
        )
        if found is not None:
            self.distance = min(self.distance, float(found.distance))


@pytest.fixture
def scene() -> Scene:
    scene = Scene(world=World.create_with_root_body(root_body_name="root"))
    scene.add_table(name="table", annotation_type=DiningTable, size=(0.8, 1.6))
    return scene


@pytest.fixture
def robot(scene) -> PR2:
    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-1.0)
    return RobotSpecification(
        semantic_annotation_type=PR2, localization_pose=pose
    ).spawn(world=scene.world)


@dataclass(kw_only=True)
class Carried:
    """
    What became of a glass that was put down.
    """

    place: PlaceAction
    """
    The action.
    """

    outcome: PlanOutcome
    """
    Whether it worked.
    """

    closest: Closest
    """
    How close the glass got to the carton on the table.
    """


def carry_glass(*, scene: Scene, robot: PR2, carton_y: float) -> Carried:
    """
    Puts a glass on the table with an arm that is pulled in.

    :param carton_y: Where a high carton stands near the edge. The glass goes along
        between 0.1 and 0.45.
    """
    world, arm = scene.world, robot.left_arm
    carton = scene.add_thing(
        name="carton",
        annotation_type=MilkCarton,
        x=-0.38,
        y=carton_y,
        bottom=0.7,
        scale=Scale(x=0.03, y=0.03, z=0.28),
    )
    glass = scene.add_thing(name="glass", annotation_type=Glass, x=2.0, y=2.0)
    high = robot.torso.get_joint_state_by_type(state_type=TorsoState.HIGH)
    (high.connections[0].position,) = high.target_values
    pull_arms_in(robot=robot)
    put_in_hand(thing=glass, arm=arm)
    on_the_table = Pose3Dimensional.from_xyz_rpy(
        x=-0.3, y=0.1, z=0.765, reference_frame=world.root
    )
    place = PlaceAction(arm=arm, graspable=glass, goal_pose=on_the_table)
    context = StatechartContext.with_extensions(
        world=world,
        extensions=[
            RobotAccess(robot=robot),
            PlanRewriting(transformations=[TouchNothingOnTheWay()]),
        ],
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=context, collision_avoidance=True
    )
    closest = Closest(moved=glass.root, other=carton.root)
    executor.extensions.append(closest)
    chart = Statechart(context=context)
    chart.add_node(node=Sequence(nodes=[place]))
    executor.compile(statechart=chart)
    return Carried(place=place, outcome=executor.attempt(), closest=closest)


# %% tests


def test_a_glass_does_not_pass_through_what_is_in_its_way(scene, robot):
    assert carry_glass(scene=scene, robot=robot, carton_y=0.25).closest.distance > 0


def test_contact_is_allowed_from_above_the_target(scene, robot):
    carried = carry_glass(scene=scene, robot=robot, carton_y=-0.5)
    assert carried.outcome.succeeded, carried.outcome
    (rule,) = carried.place.temporary_collision_rules
    assert isinstance(rule, AllowCollisionForEndEffector)
    assert not scene.world.collision_manager.temporary_rules
