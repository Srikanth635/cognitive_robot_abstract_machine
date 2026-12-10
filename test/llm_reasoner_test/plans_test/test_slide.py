"""
The PR2 slides the plate on the kitchen island towards the island's nearest edge in
kinematic simulation, its closed fingertips pressed into the plate from above.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from llm_reasoner.belief_state.support_edges import EdgeOfSupport, SupportEdgeFinder
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.action_kinds import ActionKinds
from llm_reasoner.plans.slide import SlideToTheEdgeAction
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)


# %% the slide carried out once
@dataclass(kw_only=True)
class SlidPlate:
    """
    The plate on the kitchen island before and after the robot slid it.
    """

    plate: Plate
    """
    The plate.
    """

    edge_before: EdgeOfSupport
    """
    The edge of the island nearest the plate before the slide.
    """

    edge_after: EdgeOfSupport
    """
    The edge of the island nearest the plate after the slide.
    """

    world_P_plate_before: np.ndarray
    """
    Where the plate's origin was before the slide.
    """

    drag_distance: float
    """
    How far the slide was to drag the plate.
    """

    outcome: PlanOutcome
    """
    How the slide ended.
    """


@pytest.fixture(scope="module")
def slid() -> SlidPlate:
    """
    :return: The plate slid 9 cm towards the island's edge from in front of the island,
        the fingertips' ends 13 mm above the island's top and 65 mm from the plate's
        origin, as the slide that worked in Isaac on 2026-12-09.
    """
    world = Pr2InApartmentWithTableware().create_world()
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    (plate,) = [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    finder = SupportEdgeFinder(world=world)
    edge_before = finder.edge_nearest(body=plate.root)
    world_P_plate_before = plate.root.global_transform.to_np()[:3, 3].copy()
    drag_distance = 0.09
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world, extensions=[RobotAccess(robot=robot)]
        ),
        collision_avoidance=True,
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                ParkArmsAction(arms=robot.all_arms),
                NavigateAction(
                    planar_goal_pose=Pose2D.from_xy_yaw(
                        x=1.75,
                        y=float(world_P_plate_before[1]),
                        yaw=0.0,
                        reference_frame=world.root,
                    )
                ),
                SlideToTheEdgeAction(
                    arm=robot.left_arm,
                    thing=plate,
                    drag_distance=drag_distance,
                    fingertip_clearance=0.013,
                    grip_offset=0.065,
                ),
            ]
        )
    )
    executor.compile(statechart=statechart)
    outcome = executor.attempt()
    return SlidPlate(
        plate=plate,
        edge_before=edge_before,
        edge_after=finder.edge_nearest(body=plate.root),
        world_P_plate_before=world_P_plate_before,
        drag_distance=drag_distance,
        outcome=outcome,
    )


def test_the_slide_succeeds(slid: SlidPlate) -> None:
    assert slid.outcome.succeeded


def test_the_thing_moves_the_drag_distance_towards_the_edge(slid: SlidPlate) -> None:
    moved = (
        slid.plate.root.global_transform.to_np()[:2, 3] - slid.world_P_plate_before[:2]
    )

    assert moved @ slid.edge_before.direction == pytest.approx(
        slid.drag_distance, abs=0.005
    )


def test_the_thing_stands_over_the_edge_as_far_as_the_drag_went_past_the_gap(
    slid: SlidPlate,
) -> None:
    assert -slid.edge_after.gap == pytest.approx(
        slid.edge_before.overhang_after_drag(drag_distance=slid.drag_distance),
        abs=0.005,
    )


def test_the_thing_is_let_go_where_it_was_dragged(slid: SlidPlate) -> None:
    world = slid.plate.root._world
    assert slid.plate.root.parent_kinematic_structure_entity is world.root


# %% the slide among the kinds the inner world tries
def test_the_slide_is_a_kind_of_action_the_inner_world_can_try() -> None:
    kinds = ActionKinds(
        belief_state=BeliefState(world=Pr2InApartmentWithTableware().create_world())
    )

    slide = kinds.by_name[SlideToTheEdgeAction.__name__]

    assert slide.is_triable
    assert [
        field.slot.attribute_name for field in slide.fields if field.is_required
    ] == [
        "arm",
        "thing",
        "drag_distance",
        "fingertip_clearance",
        "grip_offset",
    ]
