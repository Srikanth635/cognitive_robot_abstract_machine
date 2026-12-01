"""
A copy of the PR2 in the apartment made ready to be simulated under physics: what hangs
loose from its root is fixed where it is, its free objects hang at the root and are
weighed, the base of its robot is driven and its containers are open.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from semantic_digital_twin.adapters.multi_sim import ContactCategories, MujocoGeom
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Shape
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    MeshObject,
    Pr2InApartmentWithBowlAndCup,
)

from .container_openings import is_closed
from .scene_names import (
    JointName,
    LooseStructureName,
    RobotBodyName,
    StructureJointName,
    StructurePartName,
    UnservoedJointName,
)


# %% the worlds
@pytest.fixture(scope="module")
def apartment() -> ApartmentWithBowlAndCup:
    """
    :return: The source of the apartment with its objects, with its defaults.
    """
    return ApartmentWithBowlAndCup()


@pytest.fixture(scope="module")
def believed_world(apartment: ApartmentWithBowlAndCup) -> World:
    """
    :return: The PR2 in the apartment, created once and changed by no test.
    """
    return Pr2InApartmentWithBowlAndCup(apartment=apartment).create_world()


@pytest.fixture
def world(believed_world: World) -> World:
    """
    :return: A copy of the world, which a test may change.
    """
    return deepcopy(believed_world)


@pytest.fixture
def ready(world: World) -> World:
    """
    :return: The copy, made ready for physics.
    """
    PhysicsReadiness(world=world).make_ready()
    return world


def objects_on_the_counter(*, apartment: ApartmentWithBowlAndCup) -> list[MeshObject]:
    """
    :return: The milk carton, the cereal box, the bowl and the cup.
    """
    return [
        apartment.apartment.milk,
        apartment.apartment.cereal,
        apartment.bowl,
        apartment.cup,
    ]


def bodies_on_the_counter(
    *, world: World, apartment: ApartmentWithBowlAndCup
) -> list[Body]:
    """
    :return: The bodies of :func:`objects_on_the_counter` in the world.
    """
    return [
        world.get_body_by_name(placed.body_name)
        for placed in objects_on_the_counter(apartment=apartment)
    ]


def hold_in_the_right_gripper(*, world: World, held: Body) -> Body:
    """
    Fix a body lying free to the right gripper of the world's robot.

    :return: The frame of the gripper the body is fixed to.
    """
    hand = world.get_body_by_name(RobotBodyName.RIGHT_TOOL_FRAME)
    with world.modify_world():
        world.remove_connection(held.parent_connection)
        world.add_connection(FixedConnection(parent=hand, child=held))
    return hand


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


# %% objects lying free
def test_objects_lying_free_hang_at_the_root_where_they_were(world, apartment):
    free = bodies_on_the_counter(world=world, apartment=apartment)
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
def test_what_the_robot_holds_stays_fixed_to_its_hand(world, apartment):
    cup = world.get_body_by_name(apartment.cup.body_name)
    hand = hold_in_the_right_gripper(world=world, held=cup)

    PhysicsReadiness(world=world).make_ready()

    assert isinstance(cup.parent_connection, FixedConnection)
    assert cup.parent_connection.parent is hand


# %% what collides
def contact_categories(*, shape: Shape) -> tuple[ContactCategories, ContactCategories]:
    """
    :return: The categories a shape offers and accepts a contact in, the defaults
        where the shape declares none.
    """
    geom = shape.get_simulator_property_of_type(MujocoGeom)
    if geom is None:
        return ContactCategories.DEFAULT, ContactCategories.DEFAULT
    return geom.contact_type, geom.contact_affinity


def are_able_to_collide(*, first: Body, second: Body) -> bool:
    """
    :return: Whether a simulator checks a shape of one body for contact with a shape of
        the other: where one offers a category the other accepts.
    """
    return any(
        (offered & accepted) or (other_offered & other_accepted)
        for first_shape in first.collision
        for second_shape in second.collision
        for (offered, other_accepted), (other_offered, accepted) in [
            (
                contact_categories(shape=first_shape),
                contact_categories(shape=second_shape),
            )
        ]
    )


def test_the_parts_of_a_structure_do_not_collide_with_one_another(ready):
    assert not are_able_to_collide(
        first=ready.get_body_by_name(StructurePartName.CABINET),
        second=ready.get_body_by_name(StructurePartName.CABINET_DRAWER),
    )


def test_a_structure_collides_with_an_object_lying_free(ready, apartment):
    assert are_able_to_collide(
        first=ready.get_body_by_name(StructurePartName.COUNTERTOP),
        second=ready.get_body_by_name(apartment.cup.body_name),
    )


def test_a_structure_collides_with_the_robot(ready):
    assert are_able_to_collide(
        first=ready.get_body_by_name(StructurePartName.CABINET_DRAWER),
        second=ready.get_body_by_name(RobotBodyName.RIGHT_PALM),
    )


def test_a_structure_collides_with_what_the_robot_holds(world, apartment):
    cup = world.get_body_by_name(apartment.cup.body_name)
    hold_in_the_right_gripper(world=world, held=cup)

    PhysicsReadiness(world=world).make_ready()

    assert are_able_to_collide(
        first=world.get_body_by_name(StructurePartName.COUNTERTOP), second=cup
    )


# %% the joints of structures
def test_a_structure_joint_declaring_no_dynamics_gets_the_readiness_dynamics(world):
    readiness = PhysicsReadiness(world=world)
    assert world.get_connection_by_name(StructureJointName.CABINET_DOOR).dynamics == (
        JointDynamics()
    )

    readiness.make_ready()

    for name in StructureJointName:
        assert (
            world.get_connection_by_name(name).dynamics
            == readiness.structure_joint_dynamics
        )


def test_a_structure_joint_keeps_the_dynamics_its_world_declares(world):
    declared = JointDynamics(dry_friction=0.3, damping=0.7)
    door = world.get_connection_by_name(StructureJointName.CABINET_DOOR)
    door.dynamics = declared

    PhysicsReadiness(world=world).make_ready()

    assert door.dynamics == declared


def test_a_robot_joint_keeps_its_dynamics(world):
    torso = world.get_connection_by_name(JointName.TORSO)
    before = replace(torso.dynamics)

    PhysicsReadiness(world=world).make_ready()

    assert torso.dynamics == before


# %% the robot's joints no servo drives
def test_a_robot_joint_no_servo_drives_gets_the_readiness_dry_friction(world):
    readiness = PhysicsReadiness(world=world)
    declared = {
        name: replace(world.get_connection_by_name(name).dynamics)
        for name in UnservoedJointName
    }

    readiness.make_ready()

    assert {
        name: world.get_connection_by_name(name).dynamics for name in UnservoedJointName
    } == {
        name: replace(
            dynamics, dry_friction=readiness.unservoed_robot_joint_dry_friction
        )
        for name, dynamics in declared.items()
    }


def test_a_robot_joint_no_servo_drives_keeps_the_dry_friction_it_declares(world):
    declared = JointDynamics(dry_friction=0.3)
    slider = world.get_connection_by_name(UnservoedJointName.GRIPPER_MOTOR_SLIDER)
    slider.dynamics = declared

    PhysicsReadiness(world=world).make_ready()

    assert slider.dynamics == declared


def test_a_robot_joint_moving_with_a_servoed_one_keeps_its_dynamics(world):
    finger_tip = world.get_connection_by_name(JointName.FINGER_TIP)
    before = replace(finger_tip.dynamics)

    PhysicsReadiness(world=world).make_ready()

    assert finger_tip.dynamics == before


# %% the openings of containers
@pytest.mark.parametrize("container_name", ["bowl", "cup"])
def test_the_opening_of_a_container_is_open_in_a_ready_world(
    believed_world, ready, apartment, container_name
):
    body_name = vars(apartment)[container_name].body_name

    assert is_closed(container=believed_world.get_body_by_name(body_name))
    assert not is_closed(container=ready.get_body_by_name(body_name))


def test_a_container_of_a_world_made_ready_again_collides_as_before(ready, apartment):
    bowl = ready.get_body_by_name(apartment.bowl.body_name)
    parts = [part.mesh.vertices.tolist() for part in bowl.collision]

    PhysicsReadiness(world=ready).make_ready()

    assert [part.mesh.vertices.tolist() for part in bowl.collision] == parts


# %% the weight of objects lying free
def test_no_object_on_the_counter_states_an_inertial(believed_world, apartment):
    assert [
        body.inertial
        for body in bodies_on_the_counter(world=believed_world, apartment=apartment)
    ] == [None, None, None, None]


def test_an_object_lying_free_that_states_no_inertial_weighs_as_a_solid_of_the_readiness_density(
    ready, apartment
):
    density = PhysicsReadiness(world=ready).free_object_density
    weighed = bodies_on_the_counter(world=ready, apartment=apartment)
    solids = [body.collision.combined_mesh for body in weighed]

    assert [body.inertial.mass for body in weighed] == pytest.approx(
        [density * solid.volume for solid in solids]
    )
    assert np.array(
        [body.inertial.center_of_mass.to_np()[:3] for body in weighed]
    ) == pytest.approx(np.array([solid.center_mass for solid in solids]))


def test_an_object_lying_free_turns_as_a_solid_of_the_readiness_density(
    ready, apartment
):
    milk = ready.get_body_by_name(apartment.apartment.milk.body_name)
    inertia = milk.collision.combined_mesh.moment_inertia * (
        PhysicsReadiness(world=ready).free_object_density
    )

    assert milk.inertial.inertia.to_values() == pytest.approx(
        (
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
            inertia[0, 1],
            inertia[0, 2],
            inertia[1, 2],
        )
    )


def test_an_object_lying_free_keeps_the_inertial_it_states(world, apartment):
    cup = world.get_body_by_name(apartment.cup.body_name)
    stated = Inertial(mass=0.25)
    cup.inertial = stated

    PhysicsReadiness(world=world).make_ready()

    assert cup.inertial is stated


def test_an_object_lying_free_that_collides_with_nothing_is_given_no_inertial(
    world, apartment
):
    milk = world.get_body_by_name(apartment.apartment.milk.body_name)
    with world.modify_world():
        milk.collision = ShapeCollection([], reference_frame=milk)

    PhysicsReadiness(world=world).make_ready()

    assert milk.inertial is None


def test_a_part_of_a_structure_is_given_no_inertial(ready):
    assert ready.get_body_by_name(StructurePartName.COUNTERTOP).inertial is None
