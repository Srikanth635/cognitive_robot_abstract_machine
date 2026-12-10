"""
What a grasp meets where it takes hold, measured on the collision shapes of the believed
world: the material between the fingers, how square each finger meets it, the room
behind it, and how thick the fingertips of a gripper are.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh
from krrood_spatial_math.spatial_types import Point3, Pose, RotationMatrix, Vector3
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from llm_reasoner.belief_state.grasp_measures import (
    CollisionPieces,
    FingerSide,
    FingertipShape,
    GraspMeasureMethod,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    MeasureGrasp,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)

from .walled_boxes import WalledBox


# %% slabs of known thickness
@pytest.fixture
def slab() -> trimesh.Trimesh:
    """
    :return: A slab 2 cm thick along z, centred at the origin.
    """
    return WalledBox.wall(extents=[0.2, 0.2, 0.02], centre=[0.0, 0.0, 0.0])


@pytest.fixture
def slab_above() -> trimesh.Trimesh:
    """
    :return: A slab 1 cm thick along z whose underside lies 3 cm above the top of
        :func:`slab`.
    """
    return WalledBox.wall(extents=[0.2, 0.2, 0.01], centre=[0.0, 0.0, 0.045])


def upward_line_through(pieces: CollisionPieces) -> list:
    """
    :return: The stretches of material along the line from 10 cm below the origin 20 cm
        straight up.
    """
    return pieces.material_stretches(
        start=np.array([0.0, 0.0, -0.1]),
        direction=np.array([0.0, 0.0, 1.0]),
        length=0.2,
    )


# %% the material along a line
def test_a_line_through_a_slab_runs_through_material_for_its_thickness(
    slab: trimesh.Trimesh,
) -> None:
    (stretch,) = upward_line_through(CollisionPieces(pieces=[slab]))
    assert stretch.entry == pytest.approx(0.09)
    assert stretch.exit == pytest.approx(0.11)
    assert stretch.thickness == pytest.approx(0.02)


def test_the_surfaces_a_line_enters_and_leaves_by_face_outward(
    slab: trimesh.Trimesh,
) -> None:
    (stretch,) = upward_line_through(CollisionPieces(pieces=[slab]))
    np.testing.assert_allclose(stretch.entry_normal, [0.0, 0.0, -1.0], atol=1e-9)
    np.testing.assert_allclose(stretch.exit_normal, [0.0, 0.0, 1.0], atol=1e-9)


def test_pieces_that_overlap_are_one_stretch_of_material(slab: trimesh.Trimesh) -> None:
    overlapping = WalledBox.wall(extents=[0.2, 0.2, 0.02], centre=[0.0, 0.0, 0.015])
    (stretch,) = upward_line_through(CollisionPieces(pieces=[slab, overlapping]))
    assert stretch.entry == pytest.approx(0.09)
    assert stretch.exit == pytest.approx(0.125)


def test_pieces_that_stand_apart_are_stretches_of_their_own(
    slab: trimesh.Trimesh, slab_above: trimesh.Trimesh
) -> None:
    lower, upper = upward_line_through(CollisionPieces(pieces=[slab_above, slab]))
    assert upper.entry - lower.exit == pytest.approx(0.03)
    assert upper.thickness == pytest.approx(0.01)


def test_a_line_past_every_piece_runs_through_no_material(
    slab: trimesh.Trimesh,
) -> None:
    stretches = CollisionPieces(pieces=[slab]).material_stretches(
        start=np.array([0.5, 0.0, -0.1]),
        direction=np.array([0.0, 0.0, 1.0]),
        length=0.2,
    )
    assert stretches == []


# %% what the fingers of a grasp close on
def test_fingers_closing_straight_across_a_slab_meet_it_square(
    slab: trimesh.Trimesh,
) -> None:
    pinched = CollisionPieces(pieces=[slab]).pinched_material(
        grasp_point=np.zeros(3), closing_axis=np.array([0.0, 0.0, 1.0]), reach=0.1
    )
    assert pinched.thickness == pytest.approx(0.02)
    assert pinched.angle_off_square(side=FingerSide.ALONG_THE_CLOSING_AXIS) == (
        pytest.approx(0.0, abs=1e-7)
    )
    assert pinched.angle_off_square(side=FingerSide.AGAINST_THE_CLOSING_AXIS) == (
        pytest.approx(0.0, abs=1e-7)
    )


def test_fingers_closing_askew_across_a_slab_meet_it_as_far_off_square(
    slab: trimesh.Trimesh,
) -> None:
    askew = 0.3
    pinched = CollisionPieces(pieces=[slab]).pinched_material(
        grasp_point=np.zeros(3),
        closing_axis=np.array([math.sin(askew), 0.0, math.cos(askew)]),
        reach=0.1,
    )
    assert pinched.thickness == pytest.approx(0.02 / math.cos(askew))
    assert pinched.angle_off_square(side=FingerSide.ALONG_THE_CLOSING_AXIS) == (
        pytest.approx(askew)
    )
    assert pinched.angle_off_square(side=FingerSide.AGAINST_THE_CLOSING_AXIS) == (
        pytest.approx(askew)
    )


def test_a_grasp_point_off_the_middle_lies_nearer_one_surface(
    slab: trimesh.Trimesh,
) -> None:
    pinched = CollisionPieces(pieces=[slab]).pinched_material(
        grasp_point=np.array([0.0, 0.0, 0.004]),
        closing_axis=np.array([0.0, 0.0, 1.0]),
        reach=0.1,
    )
    assert pinched.distance_to_surface(
        side=FingerSide.ALONG_THE_CLOSING_AXIS
    ) == pytest.approx(0.006)
    assert pinched.distance_to_surface(
        side=FingerSide.AGAINST_THE_CLOSING_AXIS
    ) == pytest.approx(0.014)


def test_the_room_behind_a_surface_ends_at_the_next_piece_of_the_thing(
    slab: trimesh.Trimesh, slab_above: trimesh.Trimesh
) -> None:
    pinched = CollisionPieces(pieces=[slab, slab_above]).pinched_material(
        grasp_point=np.zeros(3), closing_axis=np.array([0.0, 0.0, 1.0]), reach=0.1
    )
    assert pinched.room_behind_surface(side=FingerSide.ALONG_THE_CLOSING_AXIS) == (
        pytest.approx(0.03)
    )
    assert pinched.room_behind_surface(side=FingerSide.AGAINST_THE_CLOSING_AXIS) is None


def test_fingers_closing_beside_a_thing_close_on_no_material(
    slab: trimesh.Trimesh,
) -> None:
    pinched = CollisionPieces(pieces=[slab]).pinched_material(
        grasp_point=np.array([0.5, 0.0, 0.0]),
        closing_axis=np.array([0.0, 0.0, 1.0]),
        reach=0.1,
    )
    assert pinched is None


# %% the tips of a gripper's fingers
@pytest.fixture
def stepped_fingertips() -> FingertipShape:
    """
    :return: Two fingertips approaching along x and closing along y, each 1 cm thick
        over the 3 cm beyond where the fingers meet and 4 cm thick behind it.
    """

    def tip(sign: float) -> trimesh.Trimesh:
        return trimesh.util.concatenate(
            [
                WalledBox.wall(
                    extents=[0.03, 0.01, 0.02], centre=[0.015, sign * 0.03, 0.0]
                ),
                WalledBox.wall(
                    extents=[0.05, 0.04, 0.02], centre=[-0.025, sign * 0.045, 0.0]
                ),
            ]
        )

    return FingertipShape(
        tips=[tip(1.0), tip(-1.0)],
        approach_axis=np.array([1.0, 0.0, 0.0]),
        closing_axis=np.array([0.0, 1.0, 0.0]),
        meeting_point=np.zeros(3),
    )


def test_fingertips_reach_as_far_as_they_stand_beyond_where_the_fingers_meet(
    stepped_fingertips: FingertipShape,
) -> None:
    assert stepped_fingertips.reach_beyond_meeting_point == pytest.approx(0.03)


def test_fingertips_are_as_thick_as_their_part_beyond_where_the_fingers_meet(
    stepped_fingertips: FingertipShape,
) -> None:
    assert stepped_fingertips.thickness_beyond_meeting_point == pytest.approx(0.01)


def test_fingertips_of_one_thickness_are_as_thick_near_their_end(
    stepped_fingertips: FingertipShape,
) -> None:
    assert stepped_fingertips.thickness_near_end == pytest.approx(0.01)


def test_a_fingertip_that_widens_is_thinner_near_its_end_than_where_fingers_meet() -> (
    None
):
    wedge = trimesh.Trimesh(
        vertices=[
            [-0.02, 0.0, -0.01],
            [-0.02, 0.03, -0.01],
            [0.02, 0.0, -0.01],
            [-0.02, 0.0, 0.01],
            [-0.02, 0.03, 0.01],
            [0.02, 0.0, 0.01],
        ],
        faces=[
            [0, 1, 2],
            [3, 5, 4],
            [0, 3, 4],
            [0, 4, 1],
            [0, 2, 5],
            [0, 5, 3],
            [1, 4, 5],
            [1, 5, 2],
        ],
    )
    shape = FingertipShape(
        tips=[wedge],
        approach_axis=np.array([1.0, 0.0, 0.0]),
        closing_axis=np.array([0.0, 1.0, 0.0]),
        meeting_point=np.zeros(3),
    )
    assert shape.thickness_beyond_meeting_point == pytest.approx(0.015)
    assert shape.thickness_near_end == pytest.approx(0.03 * shape.end_depth / 0.04)


# %% a pinch of a plate in the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with its tableware.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


def test_the_material_a_plate_pinch_closes_on_is_that_between_its_two_surfaces(
    belief_state: BeliefState, plate: Plate
) -> None:
    (pinch, *_) = belief_state.grasps.grasps_of(graspable=plate)
    measures = belief_state.grasp_geometry.measure_grasp(grasp=pinch)
    assert len(measures.finger_surfaces) == len(FingerSide)
    assert measures.material_between_fingers == pytest.approx(
        sum(surface.distance_from_grasp_point for surface in measures.finger_surfaces)
    )


def test_the_fingers_of_a_plate_pinch_from_above_stand_level_with_each_other(
    belief_state: BeliefState, plate: Plate
) -> None:
    (pinch, *_) = belief_state.grasps.grasps_of(graspable=plate)
    measures = belief_state.grasp_geometry.measure_grasp(grasp=pinch)
    assert [surface.elevation for surface in measures.finger_surfaces] == (
        pytest.approx([0.0, 0.0], abs=1e-6)
    )


def test_a_finger_reaching_under_a_plate_has_room_down_to_what_the_plate_rests_on(
    belief_state: BeliefState, plate: Plate
) -> None:
    (pinch, *_) = belief_state.grasps.grasps_of(graspable=plate)
    from_above = pinch.grasp_pose.to_np()
    closing_downward = GraspCandidate(
        plate,
        Pose(
            position=Point3(*from_above[:3, 3], reference_frame=plate.root),
            orientation=RotationMatrix.from_vectors(
                x=Vector3(*from_above[:3, 1], reference_frame=plate.root),
                y=Vector3(*from_above[:3, 0], reference_frame=plate.root),
                reference_frame=plate.root,
            ).quaternion,
            reference_frame=plate.root,
        ),
    )

    measures = belief_state.grasp_geometry.measure_grasp(grasp=closing_downward)

    (under, _) = measures.finger_surfaces
    assert under.side is FingerSide.ALONG_THE_CLOSING_AXIS
    assert under.elevation == pytest.approx(-math.pi / 2)
    assert under.body_behind in belief_state.relations.supporting_bodies(
        body=plate.root
    )
    assert 0.0 <= under.room_behind < belief_state.grasp_geometry.room_searched


# %% what a model is told of a grasp and a gripper
def test_a_grasp_is_told_with_its_measures_and_those_of_the_arms_gripper(
    belief_state: BeliefState, plate: Plate
) -> None:
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    arm = robot.left_arm
    (pinch, *_) = belief_state.grasps.grasps_of(graspable=plate)
    handles = belief_state.handles
    measures = belief_state.grasp_geometry.measure_grasp(grasp=pinch)
    fingertips = FingertipShape.from_gripper(gripper=arm.end_effector)

    told = (
        MeasureGrasp(belief_state=belief_state)
        .run(
            arguments={
                BeliefStateInputKey.HANDLE: handles.handle_of(individual=pinch),
                BeliefStateInputKey.ARM_HANDLE: handles.handle_of(individual=arm),
            }
        )
        .content
    )

    assert told == {
        BeliefStateResultKey.GRASP: handles.handle_of(individual=pinch),
        BeliefStateResultKey.GRASP_MEASURES: GradedValue(
            value={
                BeliefStateResultKey.MATERIAL_BETWEEN_FINGERS: (
                    measures.material_between_fingers
                ),
                BeliefStateResultKey.MATERIAL_SEARCHED: (
                    belief_state.grasp_geometry.material_searched
                ),
                BeliefStateResultKey.ROOM_SEARCHED: (
                    belief_state.grasp_geometry.room_searched
                ),
                BeliefStateResultKey.FINGER_SURFACES: [
                    {
                        BeliefStateResultKey.SIDE: surface.side,
                        BeliefStateResultKey.ELEVATION: surface.elevation,
                        BeliefStateResultKey.DISTANCE_FROM_GRASP_POINT: (
                            surface.distance_from_grasp_point
                        ),
                        BeliefStateResultKey.ANGLE_OFF_SQUARE: (
                            surface.angle_off_square
                        ),
                        BeliefStateResultKey.ROOM_BEHIND: surface.room_behind,
                        BeliefStateResultKey.BODY_BEHIND: (
                            None
                            if surface.body_behind is None
                            else handles.handle_of(individual=surface.body_behind)
                        ),
                    }
                    for surface in measures.finger_surfaces
                ],
            },
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(method=GraspMeasureMethod.ON_THE_COLLISION_SHAPES),
        ).to_statement(),
        BeliefStateResultKey.GRIPPER_MEASURES: GradedValue(
            value={
                BeliefStateResultKey.OPENING: arm.end_effector.separation_when_open,
                BeliefStateResultKey.FINGERTIP_THICKNESS: (
                    fingertips.thickness_beyond_meeting_point
                ),
                BeliefStateResultKey.FINGERTIP_END_THICKNESS: (
                    fingertips.thickness_near_end
                ),
                BeliefStateResultKey.FINGERTIP_END_DEPTH: fingertips.end_depth,
                BeliefStateResultKey.FINGERTIP_REACH: (
                    fingertips.reach_beyond_meeting_point
                ),
            },
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(method=GraspMeasureMethod.ON_THE_FINGERTIPS),
        ).to_statement(),
    }


def test_the_fingertips_of_the_robot_are_thinner_than_its_gripper_opens(
    belief_state: BeliefState,
) -> None:
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    gripper = robot.left_arm.end_effector
    fingertips = FingertipShape.from_gripper(gripper=gripper)
    assert (
        0.0
        < fingertips.thickness_near_end
        <= fingertips.thickness_beyond_meeting_point
        < gripper.separation_when_open
    )
    assert fingertips.reach_beyond_meeting_point > 0.0


def test_how_far_the_measures_look_is_named_in_the_description_without_a_number(
    belief_state: BeliefState,
) -> None:
    returns = MeasureGrasp(belief_state=belief_state).definition.description.returns
    assert BeliefStateResultKey.MATERIAL_SEARCHED in returns
    assert BeliefStateResultKey.ROOM_SEARCHED in returns
    assert BeliefStateResultKey.FINGERTIP_END_DEPTH in returns
    assert not any(character.isdigit() for character in returns)
