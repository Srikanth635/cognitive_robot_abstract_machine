"""
A copy of the pouring scene made ready to be simulated under physics: what hangs loose
from its root is fixed where it is, its free objects hang at the root, and the base of
its robot is driven.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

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
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.inner_world.physics_settings import MujocoPhysicsSettings

from ..development_world.pouring_scene import ApartmentBodyName, PouringScene
from .container_openings import is_closed
from .scene_names import (
    BesideTheHeldCupName,
    LooseStructureName,
    JointName,
    RobotBodyName,
    StructureJointName,
    StructurePartName,
    UnservoedJointName,
)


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


# %% what collides
def contact_categories(*, shape: Shape) -> tuple[ContactCategories, ContactCategories]:
    """
    :return: The categories a shape offers and accepts a contact in, MuJoCo's defaults
        where the shape declares none.
    """
    geom = shape.get_simulator_property_of_type(MujocoGeom)
    if geom is None:
        return ContactCategories.DEFAULT, ContactCategories.DEFAULT
    return geom.contact_type, geom.contact_affinity


def are_able_to_collide(*, first: Body, second: Body) -> bool:
    """
    :return: Whether MuJoCo checks a shape of one body for contact with a shape of the
        other: where one offers a category the other accepts.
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
    """
    A drawer slides in its cabinet, whose mesh MuJoCo would fill.
    """
    assert not are_able_to_collide(
        first=ready.get_body_by_name(StructurePartName.CABINET),
        second=ready.get_body_by_name(StructurePartName.CABINET_DRAWER),
    )


def test_a_structure_collides_with_an_object_lying_free(ready, pouring_scene):
    assert are_able_to_collide(
        first=ready.get_body_by_name(BesideTheHeldCupName.COUNTERTOP),
        second=ready.get_kinematic_structure_entity_by_id(pouring_scene.cup.root.id),
    )


def test_a_structure_collides_with_the_robot(ready):
    assert are_able_to_collide(
        first=ready.get_body_by_name(StructurePartName.CABINET_DRAWER),
        second=ready.get_body_by_name(RobotBodyName.RIGHT_PALM),
    )


def test_a_structure_collides_with_what_the_robot_holds(pouring_scene_with_held_cup):
    world = deepcopy(pouring_scene_with_held_cup.world)

    PhysicsReadiness(world=world).make_ready()

    assert are_able_to_collide(
        first=world.get_body_by_name(BesideTheHeldCupName.COUNTERTOP),
        second=world.get_kinematic_structure_entity_by_id(
            pouring_scene_with_held_cup.cup.root.id
        ),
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


def test_the_joints_of_structures_stay_where_they_are_under_physics(ready):
    """
    Nothing is commanded for two seconds: a door and a tap handle are held by their
    joints' resistance alone.
    """
    # MuJoCo's dry friction is a soft constraint, which yields a little
    position_tolerance = 0.01
    joints = [ready.get_connection_by_name(name) for name in StructureJointName]
    before = [joint.position for joint in joints]
    simulation = MujocoPhysicsSettings().create_simulation(world=ready)
    simulation.start_stepped_simulation()

    simulation.step_simulation(timedelta(seconds=2))
    simulation.stop_simulation()

    assert [joint.position for joint in joints] == pytest.approx(
        before, abs=position_tolerance
    )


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
def test_the_opening_of_a_container_is_open_in_a_ready_world(ready, pouring_scene):
    believed = pouring_scene.bowl.root
    made_ready = ready.get_kinematic_structure_entity_by_id(believed.id)

    assert is_closed(container=believed)
    assert not is_closed(container=made_ready)


def test_a_container_of_a_world_made_ready_again_collides_as_before(
    ready, pouring_scene
):
    bowl = ready.get_kinematic_structure_entity_by_id(pouring_scene.bowl.root.id)
    parts = [part.mesh.vertices.tolist() for part in bowl.collision]

    PhysicsReadiness(world=ready).make_ready()

    assert [part.mesh.vertices.tolist() for part in bowl.collision] == parts


# %% the weight of objects lying free
@pytest.mark.parametrize("object_name", ["milk", "cereal", "bowl"])
def test_an_object_lying_free_that_states_no_inertial_weighs_as_a_solid_of_the_readiness_density(
    ready, pouring_scene, object_name
):
    believed = vars(pouring_scene)[object_name].root
    weighed = ready.get_kinematic_structure_entity_by_id(believed.id)
    solid = weighed.collision.combined_mesh
    density = PhysicsReadiness(world=ready).free_object_density

    assert believed.inertial is None
    assert (
        weighed.inertial.mass,
        list(weighed.inertial.center_of_mass.to_np()[:3]),
    ) == pytest.approx((density * solid.volume, list(solid.center_mass)))


def test_an_object_lying_free_turns_as_a_solid_of_the_readiness_density(
    ready, pouring_scene
):
    milk = ready.get_kinematic_structure_entity_by_id(pouring_scene.milk.root.id)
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


def test_an_object_lying_free_keeps_the_inertial_it_states(ready, pouring_scene):
    believed = pouring_scene.cup.root
    made_ready = ready.get_kinematic_structure_entity_by_id(believed.id)

    assert made_ready.inertial.mass == believed.inertial.mass


def test_a_part_of_a_structure_is_given_no_inertial(ready, pouring_scene):
    counter = ready.get_kinematic_structure_entity_by_id(pouring_scene.counter.id)

    assert counter.inertial is None
