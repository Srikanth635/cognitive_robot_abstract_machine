"""
The pouring scene, with the cup in the gripper, written out as data and rebuilt as it
would be in another process.
"""

from __future__ import annotations

import pickle
from uuid import UUID

import pytest
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale

from llm_reasoner.inner_world.serialized_world import SerializedWorld

from ..development_world.pouring_scene import PouringScene
from .box_worlds import BoxOnATable


# %% reading the worlds
def connected_body_ids(*, world: World) -> set[tuple[UUID, UUID]]:
    """
    :return: The ids of the parent and the child of every connection in the world.
    """
    return {
        (connection.parent.id, connection.child.id) for connection in world.connections
    }


def positions_by_degree_of_freedom(*, world: World) -> dict[UUID, float]:
    """
    :return: The position of every degree of freedom of the world, by its id.
    """
    return {
        degree_of_freedom.id: float(world.state[degree_of_freedom.id].position)
        for degree_of_freedom in world.degrees_of_freedom
    }


def semantic_annotations_by_id(*, world: World) -> dict[UUID, type]:
    """
    :return: The kind of every semantic annotation of the world, by its id.
    """
    return {
        annotation.id: type(annotation) for annotation in world.semantic_annotations
    }


# %% rebuilding the sent world
@pytest.fixture
def rebuilt_world(pouring_scene_with_held_cup: PouringScene) -> World:
    """
    :return: The scene's world, rebuilt from the data a pipe to another process carries.
    """
    sent = SerializedWorld.from_world(world=pouring_scene_with_held_cup.world)
    received: SerializedWorld = pickle.loads(pickle.dumps(sent))
    return received.to_world()


def test_the_rebuilt_world_has_the_same_bodies(
    rebuilt_world: World, pouring_scene_with_held_cup: PouringScene
) -> None:
    assert {body.id for body in rebuilt_world.bodies} == {
        body.id for body in pouring_scene_with_held_cup.world.bodies
    }


def test_the_rebuilt_world_connects_the_same_bodies(
    rebuilt_world: World, pouring_scene_with_held_cup: PouringScene
) -> None:
    assert connected_body_ids(world=rebuilt_world) == connected_body_ids(
        world=pouring_scene_with_held_cup.world
    )


def test_the_rebuilt_world_has_the_same_positions(
    rebuilt_world: World, pouring_scene_with_held_cup: PouringScene
) -> None:
    assert positions_by_degree_of_freedom(
        world=rebuilt_world
    ) == positions_by_degree_of_freedom(world=pouring_scene_with_held_cup.world)


def test_the_rebuilt_world_has_the_same_semantic_annotations(
    rebuilt_world: World, pouring_scene_with_held_cup: PouringScene
) -> None:
    assert semantic_annotations_by_id(
        world=rebuilt_world
    ) == semantic_annotations_by_id(world=pouring_scene_with_held_cup.world)


def test_the_cup_stays_where_the_gripper_holds_it(
    rebuilt_world: World, pouring_scene_with_held_cup: PouringScene
) -> None:
    cup = pouring_scene_with_held_cup.cup.root
    rebuilt_cup = rebuilt_world.get_kinematic_structure_entity_by_id(cup.id)
    assert rebuilt_cup.global_pose.to_np() == pytest.approx(
        cup.global_pose.to_np(), abs=1e-9
    )


# %% the structure of a world
def test_a_world_keeps_its_structure_whatever_its_state(pr2_world_copy: World) -> None:
    before = SerializedWorld.from_world(world=pr2_world_copy)
    moved = pr2_world_copy.degrees_of_freedom[0]
    pr2_world_copy.state[moved.id].position += 0.1
    pr2_world_copy.notify_state_change()

    assert SerializedWorld.from_world(world=pr2_world_copy).shares_structure_with(
        other=before
    )


def test_a_world_given_a_body_has_another_structure(pr2_world_copy: World) -> None:
    before = SerializedWorld.from_world(world=pr2_world_copy)
    with pr2_world_copy.modify_world():
        pr2_world_copy.add_connection(
            FixedConnection(
                parent=pr2_world_copy.root,
                child=BoxOnATable.body_of(
                    name="slab", shapes=[Box(scale=Scale(x=1.0, y=1.0, z=0.05))]
                ),
            )
        )

    assert not SerializedWorld.from_world(world=pr2_world_copy).shares_structure_with(
        other=before
    )
