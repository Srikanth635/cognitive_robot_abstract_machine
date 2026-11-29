"""
A copy of the pouring scene made ready to be simulated under physics: what hangs loose
from its root is fixed where it is, its free objects hang at the root, and the base of
its robot is driven.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness

from ..development_world.pouring_scene import ApartmentBodyName, PouringScene
from .scene_names import LooseStructureName


# %% the worlds
@pytest.fixture
def world(pouring_scene: PouringScene) -> World:
    """
    :return: A copy of the pouring scene's world, which a test may change.
    """
    return deepcopy(pouring_scene.world)


@pytest.fixture
def ready(world: World) -> World:
    """
    :return: The copy, made ready for physics.
    """
    PhysicsReadiness(world=world).make_ready()
    return world


def driven_degrees_of_freedom(*, world: World) -> set:
    """
    :return: The ids of the degrees of freedom a servo of the world drives.
    """
    return {
        degree_of_freedom.id
        for servo in world.actuators
        for degree_of_freedom in servo.dofs
    }


def robot_drive_degrees_of_freedom(*, world: World) -> set:
    """
    :return: The ids of the degrees of freedom of the drive of the world's one robot.
    """
    (robot,) = world.get_semantic_annotations_by_type(AbstractRobot)
    return {degree_of_freedom.id for degree_of_freedom in robot.drive.active_dofs}


# %% loose structures
def test_the_apartment_and_the_odometry_hang_loose(world):
    """
    The pouring scene attaches the apartment and the robot's odometry to its root by
    connections free to move.
    """
    loose = PhysicsReadiness(world=world).loose_structures()

    assert {connection.child.name.name for connection in loose} == set(
        LooseStructureName
    )


def test_a_ready_world_has_no_loose_structure(ready):
    assert PhysicsReadiness(world=ready).loose_structures() == []


def test_a_loose_structure_is_fixed_where_it_was(world):
    before = {
        name: world.get_body_by_name(name).global_pose.to_np()
        for name in LooseStructureName
    }

    PhysicsReadiness(world=world).make_ready()

    for name, pose in before.items():
        body = world.get_body_by_name(name)
        assert isinstance(body.parent_connection, FixedConnection)
        assert body.global_pose.to_np() == pytest.approx(pose, abs=1e-9)


def test_an_object_standing_alone_stays_free(ready, pouring_scene):
    """
    The cup and the bowl are single bodies, free to move as before.
    """
    for standing in (pouring_scene.cup, pouring_scene.bowl):
        copied = ready.get_kinematic_structure_entity_by_id(standing.root.id)
        assert isinstance(copied.parent_connection, Connection6DoF)


# %% objects lying free
def test_objects_lying_free_hang_at_the_root_where_they_were(world):
    """
    The milk and the cereal hang free below the apartment, where no simulation lets a
    body move freely.
    """
    free = [
        world.get_body_by_name(ApartmentBodyName.MILK),
        world.get_body_by_name(ApartmentBodyName.CEREAL),
    ]
    before = {body.id: body.global_pose.to_np() for body in free}
    assert {body.parent_connection.parent.name.name for body in free} == {
        LooseStructureName.APARTMENT
    }

    PhysicsReadiness(world=world).make_ready()

    for body in free:
        assert isinstance(body.parent_connection, Connection6DoF)
        assert body.parent_connection.parent is world.root
        assert body.global_pose.to_np() == pytest.approx(before[body.id], abs=1e-9)


# %% the servos
def test_every_servo_of_a_ready_world_drives_one_degree_of_freedom_of_its_own(ready):
    driven = [
        [degree_of_freedom.id for degree_of_freedom in servo.dofs]
        for servo in ready.actuators
    ]

    assert all(len(degrees_of_freedom) == 1 for degrees_of_freedom in driven)
    assert len({degrees_of_freedom[0] for degrees_of_freedom in driven}) == len(driven)


# %% the base's servos
def test_no_servo_drives_the_base_of_the_copied_robot(world):
    assert not driven_degrees_of_freedom(world=world) & robot_drive_degrees_of_freedom(
        world=world
    )


def test_a_ready_world_drives_the_base_of_its_robot(ready):
    assert robot_drive_degrees_of_freedom(world=ready) <= driven_degrees_of_freedom(
        world=ready
    )


def test_making_a_ready_world_ready_changes_nothing(ready):
    servos = len(ready.actuators)
    connections = len(ready.connections)

    PhysicsReadiness(world=ready).make_ready()

    assert (len(ready.actuators), len(ready.connections)) == (servos, connections)


# %% what the robot holds
def test_the_held_cup_stays_fixed_to_the_hand(pouring_scene_with_held_cup):
    """
    What the robot holds is no object lying free.
    """
    world = deepcopy(pouring_scene_with_held_cup.world)
    cup = world.get_kinematic_structure_entity_by_id(
        pouring_scene_with_held_cup.cup.root.id
    )
    hand = cup.parent_connection.parent

    PhysicsReadiness(world=world).make_ready()

    assert isinstance(cup.parent_connection, FixedConnection)
    assert cup.parent_connection.parent is hand
