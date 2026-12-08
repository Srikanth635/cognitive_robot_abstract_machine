"""
The apartment given tableware on its two counters, in its drawers and in a cupboard,
and a dining table with marked seats, as
:mod:`llm_reasoner.world_source.pr2_apartment` creates it, and the objects it is made
of.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum

import numpy as np
import pytest
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import InContactWith, SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    DiningTable,
    Door,
    Drawer,
    Fork,
    Knife,
    Plate,
    PouringCup,
    Spoon,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Color
from semantic_digital_twin.world_description.world_entity import Body, Region

from llm_reasoner.belief_state.world import BeliefState

from llm_reasoner.world_source.seat import Seat
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithTableware,
    DescriptionFile,
    MeshObject,
    PlacedObject,
    Pr2InApartmentWithBowlAndCup,
    Pr2InApartmentWithTableware,
    TablewareDescription,
    URDFObject,
    WorldBodyName,
)


# %% the created world
class CounterName(StrEnum):
    """
    The bodies of the apartment tableware stands on.
    """

    ISLAND = "island_countertop"
    """
    The counter of the kitchen island.
    """

    WALL_SIDE = "countertop"
    """
    The counter along the wall, which the coffee machine stands on.
    """


@pytest.fixture(scope="module")
def source() -> ApartmentWithTableware:
    """
    :return: The source of the apartment given tableware, with its defaults.
    """
    return ApartmentWithTableware()


@pytest.fixture(scope="module")
def world(source: ApartmentWithTableware) -> World:
    """
    :return: The PR2 in the apartment given tableware, created once for the tests that
        only read it.
    """
    return Pr2InApartmentWithTableware(apartment=source).create_world()


@pytest.fixture(scope="module")
def world_without_tableware(source: ApartmentWithTableware) -> World:
    """
    :return: The PR2 in the apartment the tableware is added to.
    """
    return Pr2InApartmentWithBowlAndCup(apartment=source.apartment).create_world()


def bodies_of(*, world: World, placed: list[PlacedObject]) -> list[Body]:
    """
    :return: The bodies the world has for the objects, in their order.
    """
    return [world.get_body_by_name(each.body_name) for each in placed]


def test_the_tableware_is_all_the_world_adds(
    world: World, world_without_tableware: World, source: ApartmentWithTableware
) -> None:
    def body_names(of_world: World) -> Counter[str]:
        return Counter(body.name.name for body in of_world.bodies)

    assert body_names(world) == body_names(world_without_tableware) + Counter(
        placed.body_name for placed in source.tableware
    )


def test_every_piece_of_tableware_has_a_name_of_its_own(
    source: ApartmentWithTableware,
) -> None:
    names = [placed.body_name for placed in source.tableware]

    assert sorted(set(names)) == sorted(names)


def test_the_tableware_stands_where_its_source_states(
    world: World, source: ApartmentWithTableware
) -> None:
    assert np.array(
        [
            body.parent_connection.origin.to_np()[:3, 3]
            for body in bodies_of(world=world, placed=source.tableware)
        ]
    ) == pytest.approx(
        np.array([[placed.x, placed.y, placed.z] for placed in source.tableware])
    )


def pieces_named(
    *, source: ApartmentWithTableware, names: list[WorldBodyName]
) -> list[PlacedObject]:
    """
    :return: The pieces of tableware of the source whose bodies have the names.
    """
    return [placed for placed in source.tableware if placed.body_name in names]


def test_a_plate_and_cutlery_rest_on_the_island_counter(
    world: World, source: ApartmentWithTableware
) -> None:
    counter = world.get_body_by_name(CounterName.ISLAND)
    on_the_island = pieces_named(
        source=source,
        names=[
            WorldBodyName.PLATE_ON_THE_ISLAND,
            WorldBodyName.FORK_ON_THE_ISLAND,
            WorldBodyName.KNIFE_ON_THE_ISLAND,
            WorldBodyName.SPOON_ON_THE_ISLAND,
        ],
    )

    assert [
        SupportedBy(supported=body, supporting=counter)()
        for body in bodies_of(world=world, placed=on_the_island)
    ] == [True, True, True, True]


def test_a_plate_and_a_cup_rest_on_the_counter_along_the_wall(
    world: World, source: ApartmentWithTableware
) -> None:
    counter = world.get_body_by_name(CounterName.WALL_SIDE)
    along_the_wall = pieces_named(
        source=source,
        names=[WorldBodyName.PLATE_ALONG_THE_WALL, WorldBodyName.CUP_ALONG_THE_WALL],
    )

    assert [
        SupportedBy(supported=body, supporting=counter)()
        for body in bodies_of(world=world, placed=along_the_wall)
    ] == [True, True]


def in_the_cupboard(*, source: ApartmentWithTableware) -> list[PlacedObject]:
    """
    :return: The cup and the bowl the source stands in the cupboard.
    """
    return pieces_named(
        source=source,
        names=[WorldBodyName.CUP_IN_THE_CUPBOARD, WorldBodyName.BOWL_IN_THE_CUPBOARD],
    )


def test_a_cup_and_a_bowl_rest_in_the_cupboard(
    world: World, source: ApartmentWithTableware
) -> None:
    cupboard = world.get_body_by_name(WorldBodyName.CUPBOARD)

    assert [
        SupportedBy(supported=body, supporting=cupboard)()
        for body in bodies_of(world=world, placed=in_the_cupboard(source=source))
    ] == [True, True]


def test_what_stands_in_the_cupboard_stands_behind_its_closed_door(
    world: World, source: ApartmentWithTableware
) -> None:
    def extent(body: Body) -> np.ndarray:
        mesh = body.collision.combined_mesh.copy()
        return mesh.apply_transform(body.global_transform.to_np()).bounds

    door_lowest, door_highest = extent(
        world.get_body_by_name(WorldBodyName.CUPBOARD_DOOR)
    )

    for body in bodies_of(world=world, placed=in_the_cupboard(source=source)):
        lowest, highest = extent(body)
        assert highest[0] < door_lowest[0]
        assert (lowest[1:] > door_lowest[1:]).all()
        assert (highest[1:] < door_highest[1:]).all()


def in_drawers(*, source: ApartmentWithTableware) -> list[PlacedObject]:
    """
    :return: The pieces of tableware the source places in a body, which are those in
        drawers.
    """
    return [placed for placed in source.tableware if placed.placed_in is not None]


def test_tableware_lies_in_each_drawer_of_the_source(
    source: ApartmentWithTableware,
) -> None:
    assert {placed.placed_in for placed in in_drawers(source=source)} == {
        each.part for each in source.parts_with_handles if each.kind is Drawer
    } | {WorldBodyName.SPOON_DRAWER}


def test_the_tableware_in_drawers_rests_on_its_drawer(
    world: World, source: ApartmentWithTableware
) -> None:
    lying = in_drawers(source=source)

    assert [
        SupportedBy(
            supported=body, supporting=world.get_body_by_name(placed.placed_in)
        )()
        for placed, body in zip(lying, bodies_of(world=world, placed=lying))
    ] == [True] * len(lying)


def test_the_tableware_in_drawers_hangs_free_below_its_drawer(
    world: World, source: ApartmentWithTableware
) -> None:
    lying = in_drawers(source=source)

    assert [
        body.parent_connection.parent.name.name
        for body in bodies_of(world=world, placed=lying)
    ] == [placed.placed_in for placed in lying]


def test_tableware_in_a_drawer_moves_with_the_drawer(
    source: ApartmentWithTableware,
) -> None:
    opened_by = 0.3
    world = source.create_world()
    lying = in_drawers(source=source)

    def places() -> np.ndarray:
        return np.array(
            [
                body.global_transform.to_np()[:3, 3]
                for body in bodies_of(world=world, placed=lying)
            ]
        )

    def drawer_places() -> np.ndarray:
        return np.array(
            [
                world.get_body_by_name(placed.placed_in).global_transform.to_np()[:3, 3]
                for placed in lying
            ]
        )

    places_closed, drawers_closed = places(), drawer_places()
    for name in {placed.placed_in for placed in lying}:
        world.get_body_by_name(name).parent_connection.position = opened_by

    assert np.linalg.norm(drawer_places() - drawers_closed, axis=1) == pytest.approx(
        [opened_by] * len(lying)
    )
    assert places() - places_closed == pytest.approx(drawer_places() - drawers_closed)


@pytest.mark.parametrize("kind", [Drawer, Door])
def test_every_drawer_and_door_of_the_source_is_annotated_with_its_handle(
    world: World, source: ApartmentWithTableware, kind: type[Drawer] | type[Door]
) -> None:
    older = (
        {WorldBodyName.SPOON_DRAWER: WorldBodyName.SPOON_DRAWER_HANDLE}
        if kind is Drawer
        else {}
    )

    assert {
        annotation.root.name.name: annotation.handle.root.name.name
        for annotation in world.get_semantic_annotations_by_type(kind)
    } == older | {
        each.part: each.handle
        for each in source.parts_with_handles
        if each.kind is kind
    }


def test_a_piece_of_tableware_touches_nothing_but_what_it_stands_on(
    world: World, source: ApartmentWithTableware
) -> None:
    stood_on = [
        world.get_body_by_name(name)
        for name in [
            *CounterName,
            WorldBodyName.CUPBOARD,
            *{placed.placed_in for placed in in_drawers(source=source)},
        ]
    ]
    others = [
        body for body in world.bodies if body.has_collision() and body not in stood_on
    ]

    assert [
        [
            other.name.name
            for other in others
            if other is not body and InContactWith(body1=body, body2=other)()
        ]
        for body in bodies_of(world=world, placed=source.tableware)
    ] == [[]] * len(source.tableware)


def test_the_tableware_is_free_to_move(
    world: World, source: ApartmentWithTableware
) -> None:
    assert [
        type(body.parent_connection)
        for body in bodies_of(world=world, placed=source.tableware)
    ] == [Connection6DoF] * len(source.tableware)


def test_each_kind_of_tableware_is_annotated(
    world: World, source: ApartmentWithTableware
) -> None:
    furnished = source.apartment.apartment
    expected = {
        Plate: source.plates,
        Fork: source.forks,
        Knife: source.knives,
        Spoon: [furnished.spoon, *source.spoons],
        Bowl: [source.apartment.bowl, *source.bowls],
        PouringCup: [source.apartment.cup, *source.cups],
    }

    assert {
        kind: [
            annotation.root
            for annotation in world.get_semantic_annotations_by_type(kind)
        ]
        for kind in expected
    } == {
        kind: bodies_of(world=world, placed=placed) for kind, placed in expected.items()
    }


def test_a_piece_of_tableware_weighs_what_its_source_states(
    world: World, source: ApartmentWithTableware
) -> None:
    assert [
        body.inertial.mass for body in bodies_of(world=world, placed=source.tableware)
    ] == pytest.approx(
        [placed.read_alone().root.inertial.mass for placed in source.tableware]
    )


# %% the dining table and its seats
def seats_by_name(*, world: World) -> dict[str, Seat]:
    """
    :return: The seats the world marks, by the name of the region each stands on.
    """
    return {
        seat.root.name.name: seat
        for seat in world.get_semantic_annotations_by_type(Seat)
    }


def table_extent(*, world: World) -> np.ndarray:
    """
    :return: The lowest and the highest corner of the dining table in the world.
    """
    table = world.get_body_by_name(WorldBodyName.DINING_TABLE)
    mesh = table.collision.combined_mesh.copy()
    return mesh.apply_transform(table.global_transform.to_np()).bounds


def test_the_dining_table_is_annotated_as_one(world: World) -> None:
    assert [
        table.root.name.name
        for table in world.get_semantic_annotations_by_type(DiningTable)
    ] == [WorldBodyName.DINING_TABLE]


def test_the_world_marks_every_seat_of_its_source_without_a_body(
    world: World, world_without_tableware: World, source: ApartmentWithTableware
) -> None:
    seats = seats_by_name(world=world)

    assert sorted(seats) == sorted(marked.name for marked in source.seats)
    assert [type(seat.root) for seat in seats.values()] == [Region] * len(source.seats)
    assert len(world.bodies) - len(world_without_tableware.bodies) == len(
        source.tableware
    )


def test_a_seat_is_where_its_source_states_facing_the_way_it_states(
    world: World, source: ApartmentWithTableware
) -> None:
    seats = seats_by_name(world=world)

    for marked in source.seats:
        placed = seats[marked.name].root.global_transform.to_np()
        assert placed[:3, 3] == pytest.approx([marked.x, marked.y, marked.z])
        assert placed[:3, 0] == pytest.approx(
            [np.cos(marked.facing_yaw), np.sin(marked.facing_yaw), 0.0], abs=1e-9
        )


def test_a_seat_lies_at_the_edge_of_the_table_top_and_faces_the_table(
    world: World,
) -> None:
    lowest, highest = table_extent(world=world)

    for seat in seats_by_name(world=world).values():
        placed = seat.root.global_transform.to_np()
        a_step_ahead = placed[:2, 3] + 0.1 * placed[:2, 0]
        a_step_back = placed[:2, 3] - 0.1 * placed[:2, 0]
        assert placed[2, 3] == pytest.approx(highest[2], abs=0.002)
        assert (lowest[:2] < a_step_ahead).all() and (a_step_ahead < highest[:2]).all()
        assert not (
            (lowest[:2] < a_step_back).all() and (a_step_back < highest[:2]).all()
        )


def test_the_seats_face_each_other_across_the_table(world: World) -> None:
    first, second = (
        seat.root.global_transform.to_np()
        for seat in seats_by_name(world=world).values()
    )

    assert first[:3, 0] == pytest.approx(-second[:3, 0], abs=1e-9)


def test_the_belief_state_lists_the_table_and_the_seats(
    world: World, source: ApartmentWithTableware
) -> None:
    believed = BeliefState(world=world)

    assert len(believed.handles_of(kind=DiningTable)) == 1
    assert len(believed.handles_of(kind=Seat)) == len(source.seats)


def test_the_names_the_world_keeps_are_plain_text(
    world: World, source: ApartmentWithTableware
) -> None:
    kept = [
        *(body.name.name for body in bodies_of(world=world, placed=source.tableware)),
        *(seat.root.name.name for seat in seats_by_name(world=world).values()),
    ]

    assert [type(name) for name in kept] == [str] * len(kept)


# %% the objects a world is given
def test_an_object_given_a_name_carries_it() -> None:
    cup = MeshObject(
        mesh_file=DescriptionFile.CUP, given_name="cup_of_the_test", x=0.0, y=0.0, z=0.0
    )

    assert cup.read_alone().root.name == PrefixedName(cup.given_name)


def test_an_object_read_from_a_description_is_named_after_it_when_given_no_name() -> (
    None
):
    plate = URDFObject(description=TablewareDescription.PLATE, x=0.0, y=0.0, z=0.0)

    assert plate.read_alone().root.name == PrefixedName(TablewareDescription.PLATE.stem)


def test_an_object_read_from_a_description_has_the_shapes_it_states() -> None:
    plate = URDFObject(description=TablewareDescription.PLATE, x=0.0, y=0.0, z=0.0)
    stated_collisions = TablewareDescription.PLATE.read_text().count("<collision")

    assert len(plate.read_alone().root.collision.shapes) == stated_collisions


def test_an_object_read_from_a_description_is_drawn_in_the_colour_it_is_given() -> None:
    steel = Color.from_rgba(red=0.75, green=0.75, blue=0.78)
    fork = URDFObject(
        description=TablewareDescription.FORK, color=steel, x=0.0, y=0.0, z=0.0
    )

    assert [shape.color for shape in fork.read_alone().root.visual] == [steel]
