"""
The belief state asked as a home whose activity is checked: the things it holds of a
kind, whether a relation holds of them, and how far a table is set in the apartment.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
    Fork,
    Plate,
)
from semantic_digital_twin.world import World

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.frame_checks import OpenReason, SlotState
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.planner.home_to_check import ConditionOutcome
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithTableware,
    WorldBodyName,
)
from llm_reasoner.world_source.seat import Seat

from ..planner_test.table_for_two import NeededThing
from ..planner_test.written_activity import table_for_two_in_home


# %% the apartment with things laid at its table
@pytest.fixture
def source() -> ApartmentWithTableware:
    """
    :return: The source of the apartment with tableware, with its defaults.
    """
    return ApartmentWithTableware()


@pytest.fixture
def world(source: ApartmentWithTableware) -> World:
    """
    :return: The apartment with tableware, which a test may change.
    """
    return source.create_world()


@pytest.fixture
def home(world: World) -> BelievedHome:
    """
    :return: The belief state of that apartment, asked as a home.
    """
    return BelievedHome(belief_state=BeliefState(world=world))


def handle_named(*, home: BelievedHome, kind: type, name: WorldBodyName) -> str:
    """
    :return: The name the home gives the thing of the kind that stands on the body or
        the region of that name.
    """
    (thing,) = [
        thing
        for thing in home.belief_state.world.get_semantic_annotations_by_type(kind)
        if thing.root.name.name == name
    ]
    return home.belief_state.handles.handle_of(individual=thing)


def lay_on_the_table(
    *, world: World, name: WorldBodyName, ahead: float, to_the_left: float
) -> None:
    """
    Put a thing of the world on the dining table, that far ahead and that far to the
    left of the seat towards the kitchen, in metres, turned as the seat faces.
    """
    (seat,) = [
        seat
        for seat in world.get_semantic_annotations_by_type(Seat)
        if seat.root.name.name == WorldBodyName.SEAT_TOWARDS_THE_KITCHEN
    ]
    body = world.get_body_by_name(name)
    seen_from = seat.root.global_transform.to_np()
    lowest = body.collision.combined_mesh.bounds[0][2]
    x, y, table_top = (
        seen_from[:3, 3] + ahead * seen_from[:3, 0] + to_the_left * seen_from[:3, 1]
    )
    body.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x, y, table_top - lowest + 0.001, reference_frame=world.root
    )


# %% things and relations
def test_the_things_of_a_kind_are_named_by_their_handles(
    home: BelievedHome, source: ApartmentWithTableware
) -> None:
    plates = home.things_of_kind(kind=Plate.__name__)

    assert len(plates) == len(source.plates)
    assert [
        type(home.belief_state.handles.individual_of(handle=plate)) for plate in plates
    ] == [Plate] * len(source.plates)


def test_the_home_holds_as_many_things_of_a_kind_as_it_names(
    home: BelievedHome, source: ApartmentWithTableware
) -> None:
    assert home.kinds().count_by_kind[Plate.__name__] == len(source.plates)


def test_a_kind_the_home_does_not_hold_has_no_things(home: BelievedHome) -> None:
    assert home.things_of_kind(kind="Napkin") == []


def test_a_fork_laid_left_of_a_plate_is_left_of_it_from_the_seat(
    world: World, home: BelievedHome
) -> None:
    lay_on_the_table(
        world=world, name=WorldBodyName.PLATE_ON_THE_ISLAND, ahead=0.2, to_the_left=0.0
    )
    lay_on_the_table(
        world=world, name=WorldBodyName.FORK_ON_THE_ISLAND, ahead=0.2, to_the_left=0.2
    )
    things = [
        handle_named(home=home, kind=Fork, name=WorldBodyName.FORK_ON_THE_ISLAND),
        handle_named(home=home, kind=Plate, name=WorldBodyName.PLATE_ON_THE_ISLAND),
        handle_named(home=home, kind=Seat, name=WorldBodyName.SEAT_TOWARDS_THE_KITCHEN),
    ]

    assert [
        home.relation_outcome(relation=relation, things=things)
        for relation in (RelationDefinition.LEFT_OF, RelationDefinition.RIGHT_OF)
    ] == [ConditionOutcome.HOLDS, ConditionOutcome.DOES_NOT_HOLD]


def test_the_table_supports_a_plate_laid_on_it_and_not_one_on_the_counter(
    world: World, home: BelievedHome
) -> None:
    lay_on_the_table(
        world=world, name=WorldBodyName.PLATE_ON_THE_ISLAND, ahead=0.2, to_the_left=0.0
    )
    table = handle_named(home=home, kind=DiningTable, name=WorldBodyName.DINING_TABLE)

    assert [
        home.relation_outcome(
            relation=RelationDefinition.SUPPORTS,
            things=[table, handle_named(home=home, kind=Plate, name=name)],
        )
        for name in (
            WorldBodyName.PLATE_ON_THE_ISLAND,
            WorldBodyName.PLATE_ALONG_THE_WALL,
        )
    ] == [ConditionOutcome.HOLDS, ConditionOutcome.DOES_NOT_HOLD]


def test_a_relation_the_belief_state_does_not_compute_cannot_be_judged(
    home: BelievedHome,
) -> None:
    plate = handle_named(home=home, kind=Plate, name=WorldBodyName.PLATE_ON_THE_ISLAND)

    assert (
        home.relation_outcome(relation=RelationDefinition.DIRTY, things=[plate])
        is ConditionOutcome.CANNOT_BE_JUDGED
    )


def test_the_position_of_a_marked_place_cannot_be_judged(home: BelievedHome) -> None:
    seat = handle_named(
        home=home, kind=Seat, name=WorldBodyName.SEAT_TOWARDS_THE_KITCHEN
    )
    across = handle_named(
        home=home, kind=Seat, name=WorldBodyName.SEAT_AWAY_FROM_THE_KITCHEN
    )

    assert (
        home.relation_outcome(
            relation=RelationDefinition.IN_FRONT_OF, things=[across, seat]
        )
        is ConditionOutcome.CANNOT_BE_JUDGED
    )


# %% how far the table is set
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


def test_in_the_apartment_as_it_stands_no_plate_and_no_fork_is_laid(
    home: BelievedHome, profiles: ActionProfiles
) -> None:
    check = GoalChecker(home=home).check(
        stereotype=table_for_two_in_home(profiles=profiles)
    )

    assert not check.is_done
    assert [
        {
            slot.slot_key: slot.state
            for slot in place_setting.slots
            if slot.slot_key in (NeededThing.PLATE, NeededThing.FORK)
        }
        for place_setting in check.sets
    ] == [{NeededThing.PLATE: SlotState.OPEN, NeededThing.FORK: SlotState.OPEN}] * 2


def test_a_plate_and_a_fork_laid_at_a_seat_make_its_place_setting_done(
    world: World, home: BelievedHome, profiles: ActionProfiles
) -> None:
    lay_on_the_table(
        world=world, name=WorldBodyName.PLATE_ON_THE_ISLAND, ahead=0.2, to_the_left=0.0
    )
    lay_on_the_table(
        world=world, name=WorldBodyName.FORK_ON_THE_ISLAND, ahead=0.2, to_the_left=0.2
    )

    check = GoalChecker(home=home).check(
        stereotype=table_for_two_in_home(profiles=profiles)
    )

    assert [place_setting.is_done for place_setting in check.sets] == [True, False]
    assert {slot.slot_key: slot.open_reason for slot in check.sets[1].slots} == {
        NeededThing.PLATE: OpenReason.NOTHING_IN_PLACE,
        NeededThing.FORK: OpenReason.LOCATED_BY_SOMETHING_NOT_LAID,
        NeededThing.SPOON: None,
        NeededThing.SEAT: None,
    }
