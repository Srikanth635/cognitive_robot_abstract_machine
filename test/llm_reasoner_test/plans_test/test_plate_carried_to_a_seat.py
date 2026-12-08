"""
The PR2 carries a plate from the kitchen island to a seat at the dining table in
kinematic simulation, by a plan written by hand that takes the plate by a grasp the
belief state offers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.composite.transporting import MoveAndPlaceAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate
from semantic_digital_twin.world import World

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.goal_check import GoalChecker, SlotCheck, SlotState
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)
from llm_reasoner.world_source.seat import Seat

from ..planner_test.table_for_two import NeededThing
from ..planner_test.written_activity import table_for_two_in_home


# %% the plan written by hand
@dataclass(frozen=True, kw_only=True)
class StanceByHand:
    """
    Where the robot's base stands for a step of the plan, chosen by hand.
    """

    x: float
    """
    The position along the world's x axis, in metres.
    """

    y: float
    """
    The position along the world's y axis, in metres.
    """

    yaw: float
    """
    The way the base faces, in radians about the world's z axis.
    """

    def in_world(self, *, world: World) -> Pose2D:
        """
        :return: The stance as a pose on the floor of the world.
        """
        return Pose2D.from_xy_yaw(
            x=self.x, y=self.y, yaw=self.yaw, reference_frame=world.root
        )


@dataclass(kw_only=True)
class CarriedPlate:
    """
    The belief state after the plan ran, the plate carried, where it was to be put and
    how the plan ended.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the plan ran in.
    """

    plate: Plate
    """
    The plate carried.
    """

    goal_position: np.ndarray
    """
    Where the plate's root was to be put, in the frame of the world.
    """

    outcome: PlanOutcome
    """
    How the plan ended.
    """


def plate_carried_to_the_seat(
    *,
    stance_at_the_plate: StanceByHand,
    stance_at_the_seat: StanceByHand,
    distance_ahead_of_the_seat: float,
) -> CarriedPlate:
    """
    :param stance_at_the_plate: Where the robot stands to pick the plate up.
    :param stance_at_the_seat: Where the robot stands to put the plate down.
    :param distance_ahead_of_the_seat: How far ahead of the seat towards the kitchen
        the middle of the plate is put, in metres.
    :return: The plate on the kitchen island carried to that seat with the left arm,
        taken by whichever grasp the belief state offers that works.
    """
    world = Pr2InApartmentWithTableware().create_world()
    belief_state = BeliefState(world=world)
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    (plate,) = [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    (seat,) = [
        seat
        for seat in world.get_semantic_annotations_by_type(Seat)
        if seat.root.name.name == WorldBodyName.SEAT_TOWARDS_THE_KITCHEN
    ]
    seen_from = seat.root.global_transform.to_np()
    goal_position = seen_from[:3, 3] + distance_ahead_of_the_seat * seen_from[:3, 0]
    goal_position[2] -= plate.root.collision.combined_mesh.bounds[0][2]
    goal_pose = Pose.from_xyz_rpy(
        x=goal_position[0],
        y=goal_position[1],
        z=goal_position[2],
        reference_frame=world.root,
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world,
            extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)],
        ),
        collision_avoidance=True,
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                NavigateAction(
                    planar_goal_pose=stance_at_the_plate.in_world(world=world)
                ),
                a(PickUpAction)(
                    grasp_candidate=variable(
                        GraspCandidate,
                        domain=belief_state.grasps.grasps_of(graspable=plate),
                    ),
                    arm=robot.left_arm,
                ),
                ParkArmsAction(arms=robot.all_arms),
                MoveAndPlaceAction.from_standing_position(
                    standing_position=stance_at_the_seat.in_world(world=world),
                    graspable=plate,
                    goal_pose=goal_pose,
                    arm=robot.left_arm,
                ),
                ParkArmsAction(arms=robot.all_arms),
            ]
        )
    )
    executor.compile(statechart=statechart)
    return CarriedPlate(
        belief_state=belief_state,
        plate=plate,
        goal_position=goal_position,
        outcome=executor.attempt(),
    )


@pytest.fixture(scope="module")
def carried_plate() -> CarriedPlate:
    """
    :return: The plate carried once, picked up from in front of the island and put
        down from behind the seat, its middle 15 cm onto the table.
    """
    return plate_carried_to_the_seat(
        stance_at_the_plate=StanceByHand(x=1.75, y=2.8, yaw=0.0),
        stance_at_the_seat=StanceByHand(x=4.2, y=4.0, yaw=0.0),
        distance_ahead_of_the_seat=0.15,
    )


def plate_slot_of_the_first_seat(*, carried_plate: CarriedPlate) -> SlotCheck:
    """
    :return: How the plate of the place setting at the seat towards the kitchen stands
        after the plan, for a table set for two.
    """
    profiles = ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    check = GoalChecker(
        home=BelievedHome(belief_state=carried_plate.belief_state)
    ).check(stereotype=table_for_two_in_home(profiles=profiles))
    (plate_slot,) = [
        slot for slot in check.sets[0].slots if slot.slot_key == NeededThing.PLATE
    ]
    return plate_slot


# %% how the plan ends
def test_the_plan_succeeds(carried_plate: CarriedPlate) -> None:
    assert carried_plate.outcome.succeeded


def test_the_plate_rests_where_it_was_to_be_put(carried_plate: CarriedPlate) -> None:
    np.testing.assert_allclose(
        carried_plate.plate.root.global_pose.position.to_np()[:3],
        carried_plate.goal_position,
        atol=0.005,
    )


def test_the_plate_is_no_longer_held(carried_plate: CarriedPlate) -> None:
    world = carried_plate.belief_state.world
    assert carried_plate.plate.root.parent_connection.parent is world.root


# %% what the goal check reads afterwards
def test_the_plate_of_the_seat_is_laid_by_the_plate_carried(
    carried_plate: CarriedPlate,
) -> None:
    plate_slot = plate_slot_of_the_first_seat(carried_plate=carried_plate)

    assert plate_slot.state is SlotState.LAID
    assert plate_slot.filled_by == carried_plate.belief_state.handles.handle_of(
        individual=carried_plate.plate
    )
