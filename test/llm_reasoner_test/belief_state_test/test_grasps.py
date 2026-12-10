"""
The grasps the graspable things of the believed world offer, kept by the belief state so
that each grasp stays one object across questions.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
from krrood.bounds import Bounds
from semantic_digital_twin.grasping.axial_grasp import AxialGrasp
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Fork,
    Milk,
    Plate,
)

from llm_reasoner.belief_state.grasp_kinds import GraspParameter
from llm_reasoner.belief_state.grasps import (
    GraspsDrawnWhereTheKindAllows,
    GraspsOfferedByTheKind,
    GraspStrategyMethod,
    PinchesAroundTheWallTop,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    DescribeGraspStrategy,
    ListGraspCandidates,
)
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithBowlAndCup,
    Pr2InApartmentWithTableware,
    WorldBodyName,
)


# %% the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with the milk.
    """
    return BeliefState(world=Pr2InApartmentWithBowlAndCup().create_world())


@pytest.fixture(scope="module")
def milk(belief_state: BeliefState) -> Milk:
    """
    :return: The milk of the believed world.
    """
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    return milk


# %% the grasps kept
def test_a_things_grasps_are_taken_once(belief_state: BeliefState, milk: Milk) -> None:
    first = belief_state.grasps.grasps_of(graspable=milk)
    second = belief_state.grasps.grasps_of(graspable=milk)
    assert all(
        first_grasp is second_grasp
        for first_grasp, second_grasp in zip(first, second, strict=True)
    )


def test_the_grasps_kept_are_those_the_thing_offers(
    belief_state: BeliefState, milk: Milk
) -> None:
    kept = belief_state.grasps.grasps_of(graspable=milk)
    offered = milk.grasp_candidates()
    assert [grasp.graspable for grasp in kept] == [grasp.graspable for grasp in offered]
    np.testing.assert_allclose(
        [grasp.grasp_pose.to_np() for grasp in kept],
        [grasp.grasp_pose.to_np() for grasp in offered],
    )


# %% a plate, which no grasp at its middle from the side takes
@pytest.fixture(scope="module")
def belief_state_with_tableware() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with its tableware.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state_with_tableware: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state_with_tableware.world.get_semantic_annotations_by_type(
            Plate
        )
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


def test_a_plate_is_pinched_at_the_top_of_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    source = belief_state_with_tableware.grasps.grasp_source(graspable=plate)
    assert isinstance(source, PinchesAroundTheWallTop)


def test_a_thing_of_another_kind_is_taken_as_its_kind_offers(
    belief_state: BeliefState, milk: Milk
) -> None:
    source = belief_state.grasps.grasp_source(graspable=milk)
    assert isinstance(source, GraspsOfferedByTheKind)


def test_a_plate_offers_as_many_pinches_as_it_counts_grasps(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    assert len(pinches) == plate.grasp_candidate_count


def test_every_pinch_of_a_plate_comes_from_straight_above(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    approaches = [pinch.grasp_pose.to_np()[:3, 0] for pinch in pinches]
    np.testing.assert_allclose(approaches, [[0.0, 0.0, -1.0]] * len(pinches), atol=1e-9)


def test_the_pinches_of_a_plate_lie_evenly_around_it(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    positions = np.array([pinch.grasp_pose.to_np()[:3, 3] for pinch in pinches])
    angles = np.unwrap(np.arctan2(positions[:, 1], positions[:, 0]))
    np.testing.assert_allclose(np.diff(angles), 2 * np.pi / len(pinches))


def test_every_pinch_of_a_plate_closes_across_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    positions = np.array([pinch.grasp_pose.to_np()[:3, 3] for pinch in pinches])
    closing = np.array([pinch.grasp_pose.to_np()[:3, 1] for pinch in pinches])
    outward = positions[:, :2] / np.linalg.norm(positions[:, :2], axis=1)[:, None]
    np.testing.assert_allclose(closing[:, :2], outward, atol=1e-9)


def test_every_pinch_of_a_plate_lies_in_the_top_of_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    pinches = grasps.grasps_of(graspable=plate)
    lowest, highest = plate.grasp_surface().bounds
    heights = np.array([pinch.grasp_pose.to_np()[2, 3] for pinch in pinches])
    radii = np.array(
        [np.linalg.norm(pinch.grasp_pose.to_np()[:2, 3]) for pinch in pinches]
    )
    rim_depth = grasps.grasp_source(graspable=plate).strategy.rim_depth
    assert np.all(heights > highest[2] - rim_depth)
    assert np.all(heights < highest[2])
    assert np.all(radii < highest[0])


def test_a_pinch_of_a_plate_is_as_wide_as_its_wall_is_thick(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    strategy = grasps.grasp_source(graspable=plate).strategy
    wall_thickness = strategy.depth_unit(graspable=plate, surface=plate.grasp_surface())

    widths = [
        pinch.width_along_closing_axis for pinch in grasps.grasps_of(graspable=plate)
    ]

    assert widths == [wall_thickness] * plate.grasp_candidate_count


def test_the_fingers_of_the_robot_open_wide_enough_for_a_pinch_of_a_plate(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    (robot,) = belief_state_with_tableware.world.get_semantic_annotations_by_type(PR2)
    (pinch, *_) = belief_state_with_tableware.grasps.grasps_of(graspable=plate)

    assert (
        pinch.width_along_closing_axis
        < robot.left_arm.end_effector.separation_when_open
    )


# %% what a model is told of how the grasps were taken
def test_the_grasps_of_a_plate_are_told_with_how_its_pinches_are_taken(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    source = belief_state_with_tableware.grasps.grasp_source(graspable=plate)
    outcome = ListGraspCandidates(belief_state=belief_state_with_tableware).run(
        arguments={
            BeliefStateInputKey.HANDLE: belief_state_with_tableware.handles.handle_of(
                individual=plate
            )
        }
    )
    told = [
        grasp[BeliefStateResultKey.GRASP_POSE]
        for grasp in outcome.content[BeliefStateResultKey.GRASPS]
    ]
    assert {each[GradedValueKey.GRADE] for each in told} == {source.grade}
    assert {each[GradedValueKey.METHOD] for each in told} == {source.method}
    assert source.method != GraspsOfferedByTheKind().method


# %% the numbers a grasp was placed by
def test_the_pose_of_a_plate_pinch_is_that_of_the_numbers_it_was_placed_by(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    np.testing.assert_allclose(
        [pinch.grasp_pose.to_np() for pinch in pinches],
        [
            pinch.object_relative_grasp.grasp_candidate(
                graspable=plate
            ).grasp_pose.to_np()
            for pinch in pinches
        ],
    )


def test_the_numbers_of_a_plate_pinch_are_named_by_parameter(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    (pinch, *_) = grasps.grasps_of(graspable=plate)
    placed = pinch.object_relative_grasp
    assert grasps.parameter_values(grasp=pinch) == {
        GraspParameter.YAW: placed.yaw,
        GraspParameter.HEIGHT: placed.height,
        GraspParameter.DEPTH: placed.depth,
        GraspParameter.PITCH: placed.pitch,
        GraspParameter.ROLL: placed.roll,
    }


def test_a_grasp_at_the_origin_of_a_thing_was_placed_by_no_numbers(
    belief_state: BeliefState, milk: Milk
) -> None:
    grasps = belief_state.grasps
    assert [
        grasps.parameter_values(grasp=grasp)
        for grasp in grasps.grasps_of(graspable=milk)
    ] == [{}] * milk.grasp_candidate_count


# %% a bowl, whose kind draws its grasps from its strategy
@pytest.fixture(scope="module")
def bowl(belief_state_with_tableware: BeliefState) -> Bowl:
    """
    :return: A bowl of the believed world.
    """
    (bowl, *_) = belief_state_with_tableware.world.get_semantic_annotations_by_type(
        Bowl
    )
    return bowl


def test_the_grasps_of_a_bowl_are_drawn_where_its_kind_allows(
    belief_state_with_tableware: BeliefState, bowl: Bowl
) -> None:
    source = belief_state_with_tableware.grasps.grasp_source(graspable=bowl)
    assert isinstance(source, GraspsDrawnWhereTheKindAllows)


def test_every_grasp_of_a_bowl_takes_hold_of_the_part_it_is_grasped_at(
    belief_state_with_tableware: BeliefState, bowl: Bowl
) -> None:
    drawn = belief_state_with_tableware.grasps.grasps_of(graspable=bowl)
    assert {grasp.graspable for grasp in drawn} == {bowl.grasped_part()}


def test_the_pose_of_a_bowl_grasp_is_that_of_the_numbers_it_was_placed_by(
    belief_state_with_tableware: BeliefState, bowl: Bowl
) -> None:
    drawn = belief_state_with_tableware.grasps.grasps_of(graspable=bowl)
    part = bowl.grasped_part()
    np.testing.assert_allclose(
        [grasp.grasp_pose.to_np() for grasp in drawn],
        [
            grasp.object_relative_grasp.grasp_candidate(
                graspable=part
            ).grasp_pose.to_np()
            for grasp in drawn
        ],
    )


def test_the_numbers_of_every_bowl_grasp_lie_in_the_ranges_of_its_strategy(
    belief_state_with_tableware: BeliefState, bowl: Bowl
) -> None:
    grasps = belief_state_with_tableware.grasps
    ranges = grasps.applied_strategy(graspable=bowl).parameter_ranges
    drawn = grasps.grasps_of(graspable=bowl)
    assert len(drawn) > 0
    assert all(
        ranges[parameter].lower <= value < ranges[parameter].upper
        for grasp in drawn
        for parameter, value in grasps.parameter_values(grasp=grasp).items()
    )


# %% the strategy a thing's grasps are taken by, applied to the thing
def test_the_strategy_of_a_plate_is_that_of_its_pinches(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    applied = grasps.applied_strategy(graspable=plate)
    assert applied.strategy is grasps.grasp_source(graspable=plate).strategy
    assert applied.grasped_part is plate
    assert applied.grasp_kind.grasp_type is SurfaceGrasp


def test_the_ranges_of_a_plate_are_those_of_its_strategy_on_its_shape(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    strategy = grasps.grasp_source(graspable=plate).strategy
    surface = plate.grasp_surface()
    wall_thickness = strategy.depth_unit(graspable=plate, surface=surface)
    assert grasps.applied_strategy(graspable=plate).parameter_ranges == {
        GraspParameter.YAW: strategy.yaw,
        GraspParameter.HEIGHT: strategy.grasped_heights(surface),
        GraspParameter.DEPTH: Bounds(
            lower=strategy.depth.lower * wall_thickness,
            upper=strategy.depth.upper * wall_thickness,
        ),
        GraspParameter.PITCH: strategy.pitch,
        GraspParameter.ROLL: strategy.roll,
    }


def test_the_strategy_of_a_thing_of_another_kind_is_that_of_its_kind(
    belief_state: BeliefState, milk: Milk
) -> None:
    applied = belief_state.grasps.applied_strategy(graspable=milk)
    assert type(applied.strategy) is type(milk.grasp_strategy)
    assert applied.grasp_kind.grasp_type is SurfaceGrasp


@pytest.fixture(scope="module")
def fork(belief_state_with_tableware: BeliefState) -> Fork:
    """
    :return: A fork of the believed world.
    """
    (fork, *_) = belief_state_with_tableware.world.get_semantic_annotations_by_type(
        Fork
    )
    return fork


def test_the_ranges_of_a_fork_are_those_of_a_grasp_across_its_axis(
    belief_state_with_tableware: BeliefState, fork: Fork
) -> None:
    applied = belief_state_with_tableware.grasps.applied_strategy(graspable=fork)
    strategy = fork.grasped_part().grasp_strategy
    assert applied.grasp_kind.grasp_type is AxialGrasp
    assert applied.parameter_ranges == {
        GraspParameter.POSITION: strategy.position,
        GraspParameter.ANGLE: strategy.angle,
    }


# %% what a model is told of the numbers and the strategy
def _asked_about(
    tool: ListGraspCandidates | DescribeGraspStrategy, graspable: Plate | Milk
) -> dict:
    """
    :return: What the tool answers when asked about the graspable thing.
    """
    handles = tool.belief_state.handles
    return tool.run(
        arguments={BeliefStateInputKey.HANDLE: handles.handle_of(individual=graspable)}
    ).content


def test_every_pinch_of_a_plate_is_told_with_the_numbers_it_was_placed_by(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    told = _asked_about(
        ListGraspCandidates(belief_state=belief_state_with_tableware), plate
    )
    assert [
        grasp[BeliefStateResultKey.PARAMETERS]
        for grasp in told[BeliefStateResultKey.GRASPS]
    ] == [
        grasps.parameter_values(grasp=pinch)
        for pinch in grasps.grasps_of(graspable=plate)
    ]


def test_a_grasp_placed_by_no_numbers_is_told_without_any(
    belief_state: BeliefState, milk: Milk
) -> None:
    told = _asked_about(ListGraspCandidates(belief_state=belief_state), milk)
    assert not any(
        BeliefStateResultKey.PARAMETERS in grasp
        for grasp in told[BeliefStateResultKey.GRASPS]
    )


def test_the_strategy_of_a_plate_is_told_with_its_kind_of_grasp_and_ranges(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    applied = belief_state_with_tableware.grasps.applied_strategy(graspable=plate)
    told = _asked_about(
        DescribeGraspStrategy(belief_state=belief_state_with_tableware), plate
    )
    assert told == {
        BeliefStateResultKey.GRASPABLE: belief_state_with_tableware.handles.handle_of(
            individual=plate
        ),
        BeliefStateResultKey.GRASP_STRATEGY: type(applied.strategy).__name__,
        BeliefStateResultKey.GRASP_KIND: SurfaceGrasp.__name__,
        BeliefStateResultKey.PARAMETER_RANGES: GradedValue(
            value={
                parameter: asdict(bounds)
                for parameter, bounds in applied.parameter_ranges.items()
            },
            grade=EvidenceGrade.CONVENTIONAL,
            setup=ValueSetup(method=GraspStrategyMethod.RANGES_ON_THE_SHAPE),
        ).to_statement(),
    }
