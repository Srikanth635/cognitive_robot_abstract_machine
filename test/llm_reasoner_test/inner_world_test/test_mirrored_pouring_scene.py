"""
The mirror of the pouring scene: what moves the robot and its surroundings in the
believed world moves them in the mirror, and its containers stay open to what is poured.
"""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.mirror import PhysicsMirror

from ..development_world.pouring_scene import (
    ApartmentBodyName,
    PouringSceneSetup,
)
from .scene_names import JointName, LooseStructureName, StructurePartName


# %% where the bodies are
def positions_in_world(*, world: World) -> dict[UUID, np.ndarray]:
    """
    :return: Where every body is in the world, by its id.
    """
    return {body.id: body.global_transform.to_np()[:3, 3] for body in world.bodies}


def positions_in_model(
    *, world: World, simulation: MujocoSim
) -> dict[UUID, np.ndarray]:
    """
    :return: Where every body is in the MuJoCo model of the world, by its id.
    """
    return {
        body.id: simulation.simulator.get_body_position(
            simulation.synchronizer.element_names.of(body)
        ).result
        for body in world.bodies
    }


def assert_is_as_believed(
    *, believed: World, copied: World, simulation: MujocoSim
) -> None:
    """
    Asserts that every body of a copy is where the believed world has it, in its world
    and in its model, and that it has no other body than the root MuJoCo adds.
    """
    expected = positions_in_world(world=believed)
    for told in (
        positions_in_world(world=copied),
        positions_in_model(world=copied, simulation=simulation),
    ):
        assert told.keys() == expected.keys() | {copied.root.id}
        assert np.array([told[key] for key in expected]) == pytest.approx(
            np.array(list(expected.values())), abs=1e-5
        )


def assert_mirrors(*, mirror: PhysicsMirror) -> None:
    """
    Asserts that the mirror is as the believed world is.
    """
    assert_is_as_believed(
        believed=mirror.believed_world,
        copied=mirror.world,
        simulation=mirror.simulation,
    )


# %% a change of state
def test_every_body_is_where_the_believed_world_has_it(scene_mirror):
    """
    Making the mirror ready for physics moves nothing.
    """
    assert_mirrors(mirror=scene_mirror)


def test_a_joint_with_a_servo_is_moved_in_the_mirror(scene_mirror, pouring_scene):
    """
    The torso raised in the believed world is raised in the mirror's model, where a
    servo drives it and no time passes in which it could.
    """
    pouring_scene.world.get_connection_by_name(JointName.TORSO).position = 0.2

    assert_mirrors(mirror=scene_mirror)


def test_a_driven_base_is_moved_in_the_mirror(scene_mirror, pouring_scene):
    """
    The robot turned and moved on the floor in the believed world is so in the mirror.
    """
    drive = pouring_scene.robot.drive
    moved = (
        drive.origin.to_np()
        @ HomogeneousTransformationMatrix.from_xyz_rpy(x=0.3, y=-0.1, yaw=0.5).to_np()
    )

    drive.origin = HomogeneousTransformationMatrix(
        data=moved, reference_frame=drive.parent
    )

    assert_mirrors(mirror=scene_mirror)


def test_an_object_free_below_another_body_is_moved_in_the_mirror(
    scene_mirror, pouring_scene
):
    """
    The milk, which hangs free below the apartment in the believed world and at the root
    in the mirror.
    """
    milk = pouring_scene.world.get_body_by_name(ApartmentBodyName.MILK)
    parent_T_milk = milk.parent_connection.origin.to_np().copy()
    parent_T_milk[2, 3] += 0.1

    milk.parent_connection.origin = HomogeneousTransformationMatrix(
        data=parent_T_milk, reference_frame=milk.parent_connection.parent
    )

    assert_mirrors(mirror=scene_mirror)


def test_a_room_that_was_moved_is_moved_in_the_mirror(scene_mirror, pouring_scene):
    """
    The apartment, which hangs free in the believed world and is fixed in the mirror.
    """
    apartment = pouring_scene.world.get_body_by_name(LooseStructureName.APARTMENT)
    root_T_apartment = apartment.global_transform.to_np().copy()
    root_T_apartment[0, 3] += 0.1

    apartment.parent_connection.origin = HomogeneousTransformationMatrix(
        data=root_T_apartment, reference_frame=apartment.parent_connection.parent
    )

    assert_mirrors(mirror=scene_mirror)


# %% a change of the model
def test_a_cup_taken_into_the_gripper_is_in_the_mirrors_gripper(
    scene_mirror, pouring_scene
):
    """
    The cup is fixed to the tool frame of the mirror's own gripper, where it is in the
    believed world.
    """
    PouringSceneSetup().take_cup_into_right_gripper(scene=pouring_scene)

    mirrored = scene_mirror.world.get_kinematic_structure_entity_by_id(
        pouring_scene.cup.root.id
    )
    tool_frame = pouring_scene.robot.right_arm.end_effector.tool_frame
    assert isinstance(mirrored.parent_connection, FixedConnection)
    assert mirrored.parent_connection.parent.id == tool_frame.id
    assert mirrored.parent_connection.parent is not tool_frame
    assert_mirrors(mirror=scene_mirror)


# %% hypothetical worlds
def test_a_hypothetical_world_is_as_believed_each_time(scene_mirror, pouring_scene):
    """
    Also after one ran forward and the torso was moved in the believed world.
    """
    with scene_mirror.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(timedelta(seconds=0.5))
    pouring_scene.world.get_connection_by_name(JointName.TORSO).position = 0.2

    with scene_mirror.hypothetical_world() as hypothetical:
        assert_is_as_believed(
            believed=pouring_scene.world,
            copied=hypothetical.world,
            simulation=hypothetical.simulation,
        )


def test_a_hypothetical_world_runs_forward_as_a_fresh_copy_does(
    scene_mirror, pouring_scene
):
    """
    A world used before, put into the mirror's state after the torso was moved in the
    believed world, moves its bodies as one of a mirror made there and then.
    """
    duration = timedelta(seconds=0.5)
    with scene_mirror.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(duration)
    pouring_scene.world.get_connection_by_name(JointName.TORSO).position = 0.2
    fresh = PhysicsMirror(believed_world=pouring_scene.world)
    with fresh.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(duration)
        moved_fresh = positions_in_world(world=hypothetical.world)
    fresh.stop()

    with scene_mirror.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(duration)
        moved = positions_in_world(world=hypothetical.world)

    believed = positions_in_world(world=pouring_scene.world).keys()
    assert np.array([moved[key] for key in believed]) == pytest.approx(
        np.array([moved_fresh[key] for key in believed]), abs=1e-3
    )


# %% the openings of containers
def is_closed(*, container: Body) -> bool:
    """
    :return: Whether a collision shape, taken as its convex hull as MuJoCo takes it,
        fills the middle of the container's opening.
    """
    (shape,) = container.visual
    lowest, highest = shape.mesh.bounds
    middle = [*(lowest + highest)[:2] / 2, highest[2]]
    below_the_rim = np.array([middle]) - [0.0, 0.0, 0.005]
    return any(
        collision.mesh.convex_hull.contains(below_the_rim).any()
        for collision in container.collision
    )


def test_the_opening_of_a_container_is_open_in_the_mirror(scene_mirror, pouring_scene):
    """
    What the bowl collides with in the mirror leaves its opening free, and the believed
    bowl, whose one collision shape does not, stays as it is.
    """
    believed = pouring_scene.bowl.root
    mirrored = scene_mirror.world.get_kinematic_structure_entity_by_id(believed.id)

    assert is_closed(container=believed)
    assert not is_closed(container=mirrored)
    assert len(believed.collision) == 1


def test_a_hypothetical_world_collides_as_the_mirror_does(scene_mirror, pouring_scene):
    """
    A hypothetical world takes over the collision shapes of the mirror's containers.
    """
    bowl_id = pouring_scene.bowl.root.id
    with scene_mirror.hypothetical_world() as hypothetical:
        assert len(
            hypothetical.world.get_kinematic_structure_entity_by_id(bowl_id).collision
        ) == len(
            scene_mirror.world.get_kinematic_structure_entity_by_id(bowl_id).collision
        )


# %% the drawers
def test_a_drawer_stays_shut_in_its_cabinet_when_left_alone(
    scene_mirror, pouring_scene
):
    """
    Nothing pushes a drawer out of the cabinet it slides in, whose mesh MuJoCo fills,
    when a hypothetical world is left to itself for a second.
    """
    drawer_id = pouring_scene.world.get_body_by_name(
        StructurePartName.CABINET_DRAWER
    ).id
    with scene_mirror.hypothetical_world() as hypothetical:
        hypothetical.simulation.step_simulation(timedelta(seconds=1))
        drawer = hypothetical.world.get_kinematic_structure_entity_by_id(drawer_id)

        assert drawer.parent_connection.position == pytest.approx(0.0, abs=0.005)
