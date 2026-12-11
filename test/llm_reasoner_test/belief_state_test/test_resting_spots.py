"""
The spots on the dining table of the apartment where a plate would count as laid for a
seat, found by the belief state from what the activity says of the plate.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Fork,
    Plate,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.resting_spots import (
    FoundSpots,
    NoSpotReason,
    RestingSpotFinder,
    RestingSpotMethod,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    ListRestingSpots,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.frame_checks import SlotCheck
from llm_reasoner.planner.frame_laying import SlotToFill
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithTableware,
    WorldBodyName,
)
from llm_reasoner.world_source.seat import Seat

from ..planner_test.table_for_two import NeededThing
from ..planner_test.written_activity import table_for_two_in_home


# %% the apartment and the activity written for it
@pytest.fixture(scope="module")
def on_the_table() -> ActivityStereotype:
    """
    :return: Setting a table for two as one home changes it, the plate said to rest
        on the table.
    """
    profiles = ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    return table_for_two_in_home(profiles=profiles, resting_on_the_table=True)


@pytest.fixture
def belief_state() -> BeliefState:
    """
    :return: The belief state of the apartment with tableware, which a test may change.
    """
    return BeliefState(world=ApartmentWithTableware().create_world())


def thing_named(*, belief_state: BeliefState, kind: type, name: WorldBodyName) -> str:
    """
    :return: The handle of the thing of the kind whose body has the name.
    """
    (thing,) = [
        thing
        for thing in belief_state.world.get_semantic_annotations_by_type(kind)
        if thing.root.name.name == name
    ]
    return belief_state.handles.handle_of(individual=thing)


def slot_at_the_first_seat(
    *, belief_state: BeliefState, on_the_table: ActivityStereotype, key: NeededThing
) -> SlotToFill:
    """
    :return: The slot of that thing in the place setting of the seat towards the
        kitchen, as the apartment stands.
    """
    laid = GoalChecker(home=BelievedHome(belief_state=belief_state)).laid_frames(
        stereotype=on_the_table
    )
    return laid.laid_frame(set_number=0).slot_to_fill(slot_key=key)


def spots_for_the_plate(
    *,
    belief_state: BeliefState,
    on_the_table: ActivityStereotype,
    name: WorldBodyName = WorldBodyName.PLATE_ON_THE_ISLAND,
    finder: RestingSpotFinder | None = None,
) -> FoundSpots:
    """
    :return: The spots found for that plate at the seat towards the kitchen.
    """
    return (finder or RestingSpotFinder(belief_state=belief_state)).spots(
        slot=slot_at_the_first_seat(
            belief_state=belief_state, on_the_table=on_the_table, key=NeededThing.PLATE
        ),
        thing=thing_named(belief_state=belief_state, kind=Plate, name=name),
    )


def seen_from_the_first_seat(*, world: World, found: FoundSpots) -> np.ndarray:
    """
    :return: Where each spot lies as seen from the seat towards the kitchen: how far
        ahead, how far to the left and how far up, a row for each spot.
    """
    (seat,) = [
        seat
        for seat in world.get_semantic_annotations_by_type(Seat)
        if seat.root.name.name == WorldBodyName.SEAT_TOWARDS_THE_KITCHEN
    ]
    seat_T_world = np.linalg.inv(seat.root.global_transform.to_np())
    return np.array(
        [
            (seat_T_world @ spot.pose.homogeneous_matrix.to_np())[:3, 3]
            for spot in found.spots
        ]
    )


def plate_slot_checked(
    *, belief_state: BeliefState, on_the_table: ActivityStereotype
) -> SlotCheck:
    """
    :return: How the plate of the seat towards the kitchen stands in the apartment.
    """
    check = GoalChecker(home=BelievedHome(belief_state=belief_state)).check(
        stereotype=on_the_table
    )
    (plate_slot,) = [
        slot for slot in check.sets[0].slots if slot.slot_key == NeededThing.PLATE
    ]
    return plate_slot


def body_of_the_plate(*, world: World) -> Body:
    """
    :return: The body of the plate on the kitchen island.
    """
    return world.get_body_by_name(WorldBodyName.PLATE_ON_THE_ISLAND)


# %% the spots offered
def test_as_many_spots_are_offered_as_the_finder_offers(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    finder = RestingSpotFinder(belief_state=belief_state)

    found = spots_for_the_plate(
        belief_state=belief_state, on_the_table=on_the_table, finder=finder
    )

    assert len(found.spots) == finder.spots_offered
    assert found.reason_for_none is None


def test_the_first_spot_for_a_plate_lies_straight_ahead_of_its_seat(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    finder = RestingSpotFinder(belief_state=belief_state)

    found = spots_for_the_plate(
        belief_state=belief_state, on_the_table=on_the_table, finder=finder
    )

    ahead, to_the_left, _ = seen_from_the_first_seat(
        world=belief_state.world, found=found
    )[0]
    assert ahead > 0
    assert abs(to_the_left) <= finder.grid_spacing / 2


def test_spots_are_offered_nearest_to_the_seat_first(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = spots_for_the_plate(belief_state=belief_state, on_the_table=on_the_table)

    distances = np.linalg.norm(
        seen_from_the_first_seat(world=belief_state.world, found=found)[:, :2], axis=1
    )
    assert list(distances) == sorted(distances)


def test_a_spot_rests_the_thing_on_the_top_of_what_it_rests_on(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = spots_for_the_plate(belief_state=belief_state, on_the_table=on_the_table)

    plate = body_of_the_plate(world=belief_state.world)
    table = belief_state.world.get_body_by_name(WorldBodyName.DINING_TABLE)
    table_top = (
        table.collision.combined_mesh.copy()
        .apply_transform(table.global_transform.to_np())
        .bounds[1][2]
    )
    lowest_points = [
        plate.collision.combined_mesh.copy()
        .apply_transform(spot.pose.homogeneous_matrix.to_np())
        .bounds[0][2]
        for spot in found.spots
    ]
    np.testing.assert_allclose(lowest_points, table_top)


# %% a spot against the check made once the thing lies there
def test_a_plate_put_at_any_offered_spot_is_laid_for_its_seat(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = spots_for_the_plate(belief_state=belief_state, on_the_table=on_the_table)
    plate = body_of_the_plate(world=belief_state.world)
    laid_by = []
    for spot in found.spots:
        plate.parent_connection.origin = spot.pose.homogeneous_matrix
        laid_by.append(
            plate_slot_checked(
                belief_state=belief_state, on_the_table=on_the_table
            ).filled_by
        )

    assert laid_by == [
        thing_named(
            belief_state=belief_state,
            kind=Plate,
            name=WorldBodyName.PLATE_ON_THE_ISLAND,
        )
    ] * len(found.spots)


def test_no_spot_is_offered_where_something_already_rests(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    plate = body_of_the_plate(world=belief_state.world)
    first = spots_for_the_plate(
        belief_state=belief_state, on_the_table=on_the_table
    ).spots[0]
    plate.parent_connection.origin = first.pose.homogeneous_matrix

    for_another_plate = spots_for_the_plate(
        belief_state=belief_state,
        on_the_table=on_the_table,
        name=WorldBodyName.PLATE_ALONG_THE_WALL,
    )

    width = plate.collision.combined_mesh.extents[0]
    apart = [
        np.linalg.norm(
            (
                spot.pose.homogeneous_matrix.to_np()
                - first.pose.homogeneous_matrix.to_np()
            )[:2, 3]
        )
        for spot in for_another_plate.spots
    ]
    assert len(apart) > 0
    assert min(apart) >= width


# %% no spot
def test_a_thing_nothing_says_the_support_of_is_given_no_spot(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = RestingSpotFinder(belief_state=belief_state).spots(
        slot=slot_at_the_first_seat(
            belief_state=belief_state, on_the_table=on_the_table, key=NeededThing.FORK
        ),
        thing=thing_named(
            belief_state=belief_state, kind=Fork, name=WorldBodyName.FORK_ON_THE_ISLAND
        ),
    )

    assert found == FoundSpots(spots=[], reason_for_none=NoSpotReason.NO_SUPPORT_STATED)


def test_a_thing_that_lies_as_stated_nowhere_tried_is_given_no_spot(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    coarse = RestingSpotFinder(belief_state=belief_state, grid_spacing=5.0)

    found = spots_for_the_plate(
        belief_state=belief_state, on_the_table=on_the_table, finder=coarse
    )

    assert found == FoundSpots(spots=[], reason_for_none=NoSpotReason.NOWHERE_AS_STATED)


# %% the spots offered to a model
def spots_listed_for_the_plate(*, belief_state: BeliefState) -> list[dict]:
    """
    :return: The spots the tool lists for the plate on the kitchen island.
    """
    outcome = ListRestingSpots(belief_state=belief_state).run(
        arguments={
            BeliefStateInputKey.HANDLE: thing_named(
                belief_state=belief_state,
                kind=Plate,
                name=WorldBodyName.PLATE_ON_THE_ISLAND,
            )
        }
    )
    return outcome.content[BeliefStateResultKey.RESTING_SPOTS]


def plate_with_its_spots_offered(
    *, belief_state: BeliefState, on_the_table: ActivityStereotype
) -> FoundSpots:
    """
    Offer the spots found for the plate on the kitchen island at the belief state.

    :return: The spots found.
    """
    found = spots_for_the_plate(belief_state=belief_state, on_the_table=on_the_table)
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    belief_state.spots.offer(thing=plate, spots=found.spots)
    return found


def test_a_spot_offered_for_a_thing_is_listed_by_a_handle_naming_its_pose(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = plate_with_its_spots_offered(
        belief_state=belief_state, on_the_table=on_the_table
    )

    listed = spots_listed_for_the_plate(belief_state=belief_state)

    named = [
        belief_state.handles.individual_of(handle=spot[BeliefStateResultKey.HANDLE])
        for spot in listed
    ]
    assert all(pose is spot.pose for pose, spot in zip(named, found.spots, strict=True))


def test_a_listed_spot_states_its_pose_its_distance_and_how_it_was_taken(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    found = plate_with_its_spots_offered(
        belief_state=belief_state, on_the_table=on_the_table
    )

    listed = spots_listed_for_the_plate(belief_state=belief_state)

    assert [
        (
            spot[BeliefStateResultKey.POSE][GradedValueKey.VALUE],
            spot[BeliefStateResultKey.POSE][GradedValueKey.GRADE],
            spot[BeliefStateResultKey.POSE][GradedValueKey.METHOD],
            spot[BeliefStateResultKey.DISTANCE_TO_WHAT_LOCATES_IT],
        )
        for spot in listed
    ] == [
        (
            belief_state.statement_form.state_value(value=spot.pose),
            EvidenceGrade.DERIVED,
            RestingSpotMethod.TRIED_ON_A_GRID_OVER_THE_SUPPORT,
            spot.distance_to_what_locates_it,
        )
        for spot in found.spots
    ]


def test_a_spot_keeps_its_handle_across_questions(
    belief_state: BeliefState, on_the_table: ActivityStereotype
) -> None:
    plate_with_its_spots_offered(belief_state=belief_state, on_the_table=on_the_table)

    def handles() -> list[str]:
        return [
            spot[BeliefStateResultKey.HANDLE]
            for spot in spots_listed_for_the_plate(belief_state=belief_state)
        ]

    assert handles() == handles()


def test_a_thing_no_spot_was_offered_for_is_listed_none(
    belief_state: BeliefState,
) -> None:
    assert spots_listed_for_the_plate(belief_state=belief_state) == []
