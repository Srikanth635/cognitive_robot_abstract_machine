"""
The PR2 in the apartment as :mod:`llm_reasoner.world_source.pr2_apartment` creates it,
against the world of that name the repository's tests share, and the apartment given a
bowl, a cup and colours.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum

import numpy as np
import pytest
from semantic_digital_twin.reasoning.predicates import InContactWith, SupportedBy
from semantic_digital_twin.datastructures.definitions import (
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Floor,
    PouringCup,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Color

from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    FurniturePart,
    MeshObject,
    Pr2InApartment,
    Pr2InApartmentWithBowlAndCup,
    ThinWallPanelName,
)


# %% the created world
@pytest.fixture(scope="module")
def created_world() -> World:
    """
    :return: The PR2 in the apartment, created once for the tests that only read it.
    """
    return Pr2InApartment().create_world()


def test_the_world_holds_the_bodies_of_the_shared_world(
    created_world: World, pr2_apartment_world: World
) -> None:
    assert [str(body.name) for body in created_world.bodies] == [
        str(body.name) for body in pr2_apartment_world.bodies
    ]


def test_the_bodies_are_connected_as_in_the_shared_world(
    created_world: World, pr2_apartment_world: World
) -> None:
    def connections(world: World) -> list[tuple[str, str, str]]:
        return [
            (
                type(connection).__name__,
                str(connection.parent.name),
                str(connection.child.name),
            )
            for connection in world.connections
        ]

    assert connections(created_world) == connections(pr2_apartment_world)


def test_the_world_is_annotated_as_the_shared_world(
    created_world: World, pr2_apartment_world: World
) -> None:
    def annotation_kinds(world: World) -> Counter[str]:
        return Counter(
            type(annotation).__name__ for annotation in world.semantic_annotations
        )

    assert annotation_kinds(created_world) == annotation_kinds(pr2_apartment_world)


def test_every_body_stands_where_it_stands_in_the_shared_world(
    created_world: World, pr2_apartment_world: World
) -> None:
    def poses(world: World) -> np.ndarray:
        return np.array([body.global_transform.to_np() for body in world.bodies])

    assert poses(created_world) == pytest.approx(poses(pr2_apartment_world))


# %% creating it anew
def test_each_created_world_has_entities_of_its_own(created_world: World) -> None:
    created_again = Pr2InApartment().create_world()

    assert {body.id for body in created_again.bodies}.isdisjoint(
        body.id for body in created_world.bodies
    )


# %% the apartment given a bowl
class ApartmentBodyName(StrEnum):
    """
    The bodies of the apartment the tests refer to by name.
    """

    COUNTER = "island_countertop"
    """
    The counter the apartment's objects stand on.
    """

    CABINET = "cabinet10"
    """
    A cabinet of the kitchen, without its drawers.
    """

    DRAWER = "cabinet10_drawer_top"
    """
    A drawer of that cabinet.
    """

    DRAWER_HANDLE = "handle_cab10_t"
    """
    The handle of that drawer.
    """

    CABINET_DOOR = "cabinet7_door_bottom_left"
    """
    A door of a cabinet of the kitchen.
    """

    SHELF = "cabinet1_coloksu_level4"
    """
    A shelf inside a cabinet.
    """

    TAP_HANDLE = "tap_handle"
    """
    The handle of the tap, which is part of the tap and no handle of a drawer.
    """

    SINK = "sink"
    """
    The sink.
    """

    COOKTOP = "cooktop"
    """
    The cooktop.
    """

    WARDROBE_DOOR = "wardrobe_door_left"
    """
    A door whose mesh states what it looks like.
    """


@pytest.fixture(scope="module")
def apartment_with_bowl_and_cup() -> ApartmentWithBowlAndCup:
    """
    :return: The source of the apartment given a bowl, with its defaults.
    """
    return ApartmentWithBowlAndCup()


@pytest.fixture(scope="module")
def world_with_bowl_and_cup(
    apartment_with_bowl_and_cup: ApartmentWithBowlAndCup,
) -> World:
    """
    :return: The PR2 in the apartment given a bowl, created once for the tests that only
        read it.
    """
    return Pr2InApartmentWithBowlAndCup(
        apartment=apartment_with_bowl_and_cup
    ).create_world()


def added_objects(*, source: ApartmentWithBowlAndCup) -> list[MeshObject]:
    """
    :return: The bowl and the cup the source adds to the furnished apartment.
    """
    return [source.bowl, source.cup]


def test_the_bowl_and_the_cup_are_the_only_bodies_added(
    world_with_bowl_and_cup: World,
    created_world: World,
    apartment_with_bowl_and_cup: ApartmentWithBowlAndCup,
) -> None:
    def body_names(world: World) -> Counter[str]:
        return Counter(body.name.name for body in world.bodies)

    assert body_names(world_with_bowl_and_cup) == body_names(created_world) + Counter(
        added.body_name for added in added_objects(source=apartment_with_bowl_and_cup)
    )


def test_the_bowl_and_the_cup_stand_where_their_source_states(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    added = added_objects(source=apartment_with_bowl_and_cup)

    assert np.array(
        [
            world_with_bowl_and_cup.get_body_by_name(
                placed.body_name
            ).global_transform.to_np()[:3, 3]
            for placed in added
        ]
    ) == pytest.approx(np.array([[placed.x, placed.y, placed.z] for placed in added]))


def test_the_bowl_and_the_cup_rest_on_the_counter(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    counter = world_with_bowl_and_cup.get_body_by_name(ApartmentBodyName.COUNTER)

    assert [
        SupportedBy(
            supported=world_with_bowl_and_cup.get_body_by_name(placed.body_name),
            supporting=counter,
        )()
        for placed in added_objects(source=apartment_with_bowl_and_cup)
    ] == [True, True]


def test_the_cup_stands_clear_of_the_cooktop(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    assert not InContactWith(
        body1=world_with_bowl_and_cup.get_body_by_name(
            apartment_with_bowl_and_cup.cup.body_name
        ),
        body2=world_with_bowl_and_cup.get_body_by_name(ApartmentBodyName.COOKTOP),
    )()


def test_the_bowl_stands_clear_of_the_cooktop(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    assert not InContactWith(
        body1=world_with_bowl_and_cup.get_body_by_name(
            apartment_with_bowl_and_cup.bowl.body_name
        ),
        body2=world_with_bowl_and_cup.get_body_by_name(ApartmentBodyName.COOKTOP),
    )()


def test_the_milk_and_the_cereal_box_rest_on_the_counter(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    counter = world_with_bowl_and_cup.get_body_by_name(ApartmentBodyName.COUNTER)
    apartment = apartment_with_bowl_and_cup.apartment

    assert [
        SupportedBy(
            supported=world_with_bowl_and_cup.get_body_by_name(placed.body_name),
            supporting=counter,
        )()
        for placed in (apartment.milk, apartment.cereal)
    ] == [True, True]


def test_the_bowl_and_the_cup_are_free_to_move(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    assert [
        type(
            world_with_bowl_and_cup.get_body_by_name(placed.body_name).parent_connection
        )
        for placed in added_objects(source=apartment_with_bowl_and_cup)
    ] == [Connection6DoF, Connection6DoF]


def test_the_cereal_box_the_bowl_and_the_cup_are_annotated(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    source = apartment_with_bowl_and_cup
    cereal, bowl, cup = (
        world_with_bowl_and_cup.get_body_by_name(placed.body_name)
        for placed in (source.apartment.cereal, source.bowl, source.cup)
    )

    assert [
        [
            annotation.root
            for annotation in world_with_bowl_and_cup.get_semantic_annotations_by_type(
                kind
            )
        ]
        for kind in (Cereal, Bowl, PouringCup)
    ] == [[cereal], [bowl], [cup]]


def test_every_object_is_drawn_in_the_colour_its_source_states(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    coloured: list[MeshObject] = [
        apartment_with_bowl_and_cup.apartment.milk,
        apartment_with_bowl_and_cup.apartment.cereal,
        *added_objects(source=apartment_with_bowl_and_cup),
    ]

    assert [
        [
            shape.color
            for shape in world_with_bowl_and_cup.get_body_by_name(
                placed.body_name
            ).visual
        ]
        for placed in coloured
    ] == [[placed.color] for placed in coloured]


# %% what the objects weigh
def weighed_objects(*, source: ApartmentWithBowlAndCup) -> list[MeshObject]:
    """
    :return: The milk carton, the cereal box, the bowl and the cup.
    """
    return [source.apartment.milk, source.apartment.cereal, source.bowl, source.cup]


def test_every_object_on_the_counter_states_a_mass(
    apartment_with_bowl_and_cup: ApartmentWithBowlAndCup,
) -> None:
    assert all(
        placed.mass is not None
        for placed in weighed_objects(source=apartment_with_bowl_and_cup)
    )


def test_an_object_weighs_what_its_source_states(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    weighed = weighed_objects(source=apartment_with_bowl_and_cup)

    assert [
        world_with_bowl_and_cup.get_body_by_name(placed.body_name).inertial.mass
        for placed in weighed
    ] == pytest.approx([placed.mass for placed in weighed])


def test_the_mass_an_object_states_fills_its_shape_evenly(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    milk = apartment_with_bowl_and_cup.apartment.milk
    body = world_with_bowl_and_cup.get_body_by_name(milk.body_name)
    solid = body.collision.combined_mesh
    inertia = solid.moment_inertia * milk.mass / solid.volume

    assert body.inertial.center_of_mass.to_np()[:3] == pytest.approx(solid.center_mass)
    assert body.inertial.inertia.to_values() == pytest.approx(
        (
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
            inertia[0, 1],
            inertia[0, 2],
            inertia[1, 2],
        )
    )


def test_an_object_stating_no_mass_states_no_inertial(
    world_with_bowl_and_cup: World, apartment_with_bowl_and_cup: ApartmentWithBowlAndCup
) -> None:
    spoon = apartment_with_bowl_and_cup.apartment.spoon

    assert spoon.mass is None
    assert world_with_bowl_and_cup.get_body_by_name(spoon.body_name).inertial is None


# %% the colours of the furniture
@pytest.mark.parametrize(
    ("body_name", "part"),
    [
        (ApartmentBodyName.COUNTER, FurniturePart.COUNTERTOP),
        (ApartmentBodyName.CABINET, FurniturePart.CABINET),
        (ApartmentBodyName.DRAWER, FurniturePart.DRAWER),
        (ApartmentBodyName.DRAWER_HANDLE, FurniturePart.HANDLE),
        (ApartmentBodyName.CABINET_DOOR, FurniturePart.DOOR),
        (ApartmentBodyName.SHELF, FurniturePart.SHELF),
        (ApartmentBodyName.TAP_HANDLE, FurniturePart.TAP),
        (ApartmentBodyName.SINK, FurniturePart.SINK),
        (ApartmentBodyName.COOKTOP, FurniturePart.COOKTOP),
    ],
)
def test_a_part_of_the_furniture_stating_no_colour_is_drawn_in_its_parts_colour(
    world_with_bowl_and_cup: World,
    apartment_with_bowl_and_cup: ApartmentWithBowlAndCup,
    body_name: ApartmentBodyName,
    part: FurniturePart,
) -> None:
    (stated,) = [
        part_color.color
        for part_color in apartment_with_bowl_and_cup.furniture_colors.part_colors
        if part_color.part is part
    ]

    assert [
        shape.color
        for shape in world_with_bowl_and_cup.get_body_by_name(body_name).visual
    ] == [stated]


def test_a_part_whose_mesh_states_what_it_looks_like_is_given_no_colour(
    world_with_bowl_and_cup: World,
) -> None:
    wardrobe_door = world_with_bowl_and_cup.get_body_by_name(
        ApartmentBodyName.WARDROBE_DOOR
    )

    assert [shape.color for shape in wardrobe_door.visual] == [Color()]


# %% the thin wall panels
def test_the_thin_wall_panels_collide_with_nothing(
    world_with_bowl_and_cup: World, created_world: World
) -> None:
    def collision_shapes(world: World) -> list[int]:
        return [
            len(world.get_body_by_name(name).collision.shapes)
            for name in ThinWallPanelName
        ]

    assert (
        collision_shapes(created_world),
        collision_shapes(world_with_bowl_and_cup),
    ) == (
        [1, 1],
        [0, 0],
    )


# %% where the robot stands
def test_the_robot_stands_clear_of_the_drawer_handle_where_its_source_states(
    world_with_bowl_and_cup: World, created_world: World
) -> None:
    def robot_place(world: World) -> list[float]:
        (robot,) = world.get_semantic_annotations_by_type(PR2)
        return robot.root.global_pose.to_np()[:2, 3].tolist()

    stated = Pr2InApartmentWithBowlAndCup()
    assert robot_place(world_with_bowl_and_cup) == pytest.approx(
        [stated.robot_x, stated.robot_y]
    )
    assert stated.robot_x < Pr2InApartment().robot_x
    assert robot_place(created_world) == pytest.approx(
        [Pr2InApartment().robot_x, Pr2InApartment().robot_y]
    )


def test_the_robot_may_touch_the_floor_it_stands_on(created_world: World) -> None:
    manager = created_world.collision_manager
    manager.update_collision_matrix()
    floors = {
        floor.root for floor in created_world.get_semantic_annotations_by_type(Floor)
    }
    assert [
        check.bodies()
        for check in manager.collision_matrix.collision_checks
        if floors & set(check.bodies())
    ] == []


# %% how the robot starts
def joint_positions_of(*, state: JointState) -> list[float]:
    """
    :return: Where each joint of the state is in its world now.
    """
    return [connection.position for connection in state.connections]


def test_the_robot_starts_with_its_torso_up(world_with_bowl_and_cup: World) -> None:
    (robot,) = world_with_bowl_and_cup.get_semantic_annotations_by_type(PR2)
    raised = robot.get_torso().get_joint_state_by_type(
        Pr2InApartmentWithBowlAndCup().torso_state
    )
    assert joint_positions_of(state=raised) == pytest.approx(raised.target_values)


def test_the_robot_starts_with_its_arms_parked(world_with_bowl_and_cup: World) -> None:
    (robot,) = world_with_bowl_and_cup.get_semantic_annotations_by_type(PR2)
    parked = [
        arm.get_joint_state_by_type(StaticJointState.PARK) for arm in robot.all_arms
    ]
    assert [joint_positions_of(state=state) for state in parked] == [
        pytest.approx(list(state.target_values)) for state in parked
    ]


def test_the_torso_is_raised_high(world_with_bowl_and_cup: World) -> None:
    assert Pr2InApartmentWithBowlAndCup().torso_state is TorsoState.HIGH
