"""
Where a thing lies relative to another as seen from a seat, as the belief state computes
it, with tableware laid at the dining table of the apartment.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body, Region

from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithTableware,
    WorldBodyName,
)
from llm_reasoner.world_source.seat import Seat


# %% a table with things laid at a seat
@pytest.fixture
def world() -> World:
    """
    :return: The apartment with tableware, which a test may change.
    """
    return ApartmentWithTableware().create_world()


def seat_named(*, world: World, name: WorldBodyName) -> Seat:
    """
    :return: The seat of the world whose region has the name.
    """
    (seat,) = [
        seat
        for seat in world.get_semantic_annotations_by_type(Seat)
        if seat.root.name.name == name
    ]
    return seat


def lay(
    *, world: World, name: WorldBodyName, seat: Seat, ahead: float, to_the_left: float
) -> Body:
    """
    Put a thing of the world that far ahead and that far to the left of a seat, in
    metres, turned as the seat faces, at the height it has.

    :return: The body of the thing.
    """
    body = world.get_body_by_name(name)
    seen_from = seat.root.global_transform.to_np()
    x, y, _ = (
        seen_from[:3, 3] + ahead * seen_from[:3, 0] + to_the_left * seen_from[:3, 1]
    )
    body.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x,
        y,
        float(body.global_transform.to_np()[2, 3]),
        yaw=float(np.arctan2(seen_from[1, 0], seen_from[0, 0])),
        reference_frame=world.root,
    )
    return body


@pytest.fixture
def seat(world: World) -> Seat:
    """
    :return: The seat the things of the tests are laid at.
    """
    return seat_named(world=world, name=WorldBodyName.SEAT_TOWARDS_THE_KITCHEN)


@pytest.fixture
def plate(world: World, seat: Seat) -> Body:
    """
    :return: A plate lying straight ahead of the seat.
    """
    return lay(
        world=world,
        name=WorldBodyName.PLATE_ON_THE_ISLAND,
        seat=seat,
        ahead=0.20,
        to_the_left=0.0,
    )


@pytest.fixture
def knife(world: World, seat: Seat) -> Body:
    """
    :return: A knife lying to the right of where the plate lies.
    """
    return lay(
        world=world,
        name=WorldBodyName.KNIFE_ON_THE_ISLAND,
        seat=seat,
        ahead=0.20,
        to_the_left=-0.20,
    )


# %% left and right
def test_a_fork_lying_wholly_to_the_left_of_the_plate_is_left_of_it_and_not_right(
    world: World, seat: Seat, plate: Body
) -> None:
    fork = lay(
        world=world,
        name=WorldBodyName.FORK_ON_THE_ISLAND,
        seat=seat,
        ahead=0.20,
        to_the_left=0.20,
    )
    positions = BeliefState(world=world).positions

    assert positions.is_left_of(located=fork, reference=plate, viewpoint=seat.root)
    assert not positions.is_right_of(located=fork, reference=plate, viewpoint=seat.root)


def test_a_knife_lying_wholly_to_the_right_of_the_plate_is_right_of_it(
    world: World, seat: Seat, plate: Body, knife: Body
) -> None:
    positions = BeliefState(world=world).positions

    assert positions.is_right_of(located=knife, reference=plate, viewpoint=seat.root)
    assert not positions.is_left_of(located=knife, reference=plate, viewpoint=seat.root)


def test_left_and_right_swap_when_seen_from_the_seat_across_the_table(
    world: World, seat: Seat, plate: Body, knife: Body
) -> None:
    across = seat_named(world=world, name=WorldBodyName.SEAT_AWAY_FROM_THE_KITCHEN)
    positions = BeliefState(world=world).positions

    assert positions.is_left_of(located=knife, reference=plate, viewpoint=across.root)


def test_a_fork_reaching_over_the_side_of_the_plate_is_neither_left_nor_right_of_it(
    world: World, seat: Seat, plate: Body
) -> None:
    fork = lay(
        world=world,
        name=WorldBodyName.FORK_ON_THE_ISLAND,
        seat=seat,
        ahead=0.20,
        to_the_left=0.10,
    )
    positions = BeliefState(world=world).positions

    assert not positions.is_left_of(located=fork, reference=plate, viewpoint=seat.root)
    assert not positions.is_right_of(located=fork, reference=plate, viewpoint=seat.root)


# %% beyond
def test_a_cup_standing_past_the_far_end_of_the_knife_is_beyond_it(
    world: World, seat: Seat, knife: Body
) -> None:
    cup = lay(
        world=world,
        name=WorldBodyName.CUP_ALONG_THE_WALL,
        seat=seat,
        ahead=0.45,
        to_the_left=-0.20,
    )
    positions = BeliefState(world=world).positions

    assert positions.is_beyond(located=cup, reference=knife, viewpoint=seat.root)
    assert not positions.is_beyond(located=knife, reference=cup, viewpoint=seat.root)


def test_a_cup_standing_beside_the_knife_is_not_beyond_it(
    world: World, seat: Seat, knife: Body
) -> None:
    cup = lay(
        world=world,
        name=WorldBodyName.CUP_ALONG_THE_WALL,
        seat=seat,
        ahead=0.20,
        to_the_left=-0.35,
    )

    assert not BeliefState(world=world).positions.is_beyond(
        located=cup, reference=knife, viewpoint=seat.root
    )


# %% in front of a seat
def test_a_plate_lying_straight_ahead_of_the_seat_is_in_front_of_it(
    world: World, seat: Seat, plate: Body
) -> None:
    assert BeliefState(world=world).positions.is_in_front_of(
        located=plate, viewpoint=seat.root
    )


@pytest.mark.parametrize(
    ("ahead", "to_the_left"),
    [
        pytest.param(0.20, 0.30, id="off to the side"),
        pytest.param(-0.30, 0.0, id="at its back"),
    ],
)
def test_a_plate_the_seat_does_not_look_straight_at_is_not_in_front_of_it(
    world: World, seat: Seat, ahead: float, to_the_left: float
) -> None:
    plate = lay(
        world=world,
        name=WorldBodyName.PLATE_ON_THE_ISLAND,
        seat=seat,
        ahead=ahead,
        to_the_left=to_the_left,
    )

    assert not BeliefState(world=world).positions.is_in_front_of(
        located=plate, viewpoint=seat.root
    )


# %% the pose of a marked place
def test_a_seat_has_the_pose_of_the_region_it_stands_on(
    world: World, seat: Seat
) -> None:
    pose = BodyFacts(world=world).pose(individual=seat)
    placed = seat.root.global_transform.to_np()[:3, 3]

    assert isinstance(seat.root, Region)
    assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx(placed)


# %% a thing supposed to lie elsewhere
def place_seen_from(
    *, seat: Seat, body: Body, ahead: float, to_the_left: float
) -> HomogeneousTransformationMatrix:
    """
    :return: Where the body would be that far ahead and that far to the left of the
        seat, in metres, turned as the seat faces, at the height it has.
    """
    seen_from = seat.root.global_transform.to_np()
    x, y, _ = (
        seen_from[:3, 3] + ahead * seen_from[:3, 0] + to_the_left * seen_from[:3, 1]
    )
    return HomogeneousTransformationMatrix.from_xyz_rpy(
        x,
        y,
        float(body.global_transform.to_np()[2, 3]),
        yaw=float(np.arctan2(seen_from[1, 0], seen_from[0, 0])),
        reference_frame=body._world.root,
    )


def test_a_plate_supposed_straight_ahead_of_the_seat_is_in_front_of_it_there(
    world: World, seat: Seat
) -> None:
    plate = world.get_body_by_name(WorldBodyName.PLATE_ON_THE_ISLAND)
    positions = BeliefState(world=world).positions

    supposed = positions.supposing(
        body=plate,
        world_T_body=place_seen_from(
            seat=seat, body=plate, ahead=0.20, to_the_left=0.0
        ),
    )

    assert supposed.is_in_front_of(located=plate, viewpoint=seat.root)
    assert not positions.is_in_front_of(located=plate, viewpoint=seat.root)


def test_supposing_a_thing_elsewhere_leaves_it_where_it_is(
    world: World, seat: Seat
) -> None:
    plate = world.get_body_by_name(WorldBodyName.PLATE_ON_THE_ISLAND)
    before = plate.global_transform.to_np().copy()

    BeliefState(world=world).positions.supposing(
        body=plate,
        world_T_body=place_seen_from(
            seat=seat, body=plate, ahead=0.20, to_the_left=0.0
        ),
    ).is_in_front_of(located=plate, viewpoint=seat.root)

    np.testing.assert_array_equal(plate.global_transform.to_np(), before)


def test_a_thing_is_located_by_where_another_is_supposed_to_lie(
    world: World, seat: Seat
) -> None:
    fork = lay(
        world=world,
        name=WorldBodyName.FORK_ON_THE_ISLAND,
        seat=seat,
        ahead=0.20,
        to_the_left=0.20,
    )
    plate = world.get_body_by_name(WorldBodyName.PLATE_ON_THE_ISLAND)
    positions = BeliefState(world=world).positions

    supposed = positions.supposing(
        body=plate,
        world_T_body=place_seen_from(
            seat=seat, body=plate, ahead=0.20, to_the_left=0.45
        ),
    )

    assert supposed.is_right_of(located=fork, reference=plate, viewpoint=seat.root)
    assert not positions.is_right_of(located=fork, reference=plate, viewpoint=seat.root)
