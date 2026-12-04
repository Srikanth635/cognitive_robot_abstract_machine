"""
Tests for simulating a world under Isaac Sim's PhysX, stepped in lockstep the way a
controller steps it.

They need Isaac Sim, which starts once, headless, before its modules can be imported,
and are skipped where it is not installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("isaacsim")

from physics_simulators.isaac_application import IsaacApplication

IsaacApplication(headless=True).start()

import omni.usd
from isaacsim.core.experimental.prims import Articulation
from physics_simulators.isaac_simulator import PhysicsDevice, WrittenToStage
from pxr import Usd, UsdGeom, UsdPhysics

from semantic_digital_twin.adapters.isaac.simulation import IsaacSim
from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.adapters.usd.stage import UsdCustomDataKey, UsdMeshCollision
from semantic_digital_twin.adapters.isaac.exceptions import (
    DurationNotWholeStepsError,
    WorldStructureChangedUnderIsaacError,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point3,
    Vector3,
)
from semantic_digital_twin.exceptions import (
    WorldEntityNotFoundError,
    WorldEntityWithIDNotFoundError,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactParameters,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.inertial_properties import (
    Inertial,
    InertiaTensor,
)
from semantic_digital_twin.world_description.geometry import Mesh, Scale, Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    GravityCompensation,
    PositionServo,
)

from .test_usd_builder import (
    DrivenBaseWorld,
    _box,
    _driven_base_world,
    _hinge_world,
    _inset_door_world,
)

# %% time


def test_a_controller_tick_advances_the_physics_by_exactly_its_duration():
    simulation = started(_hinge_world().world)
    try:
        simulation.step_simulation(timedelta(milliseconds=10))
        advanced = simulation.simulator.current_simulation_time
    finally:
        simulation.stop_simulation()
    assert advanced == pytest.approx(0.01)


def test_advancing_by_part_of_a_physics_step_is_refused():
    simulation = started(_hinge_world().world)
    try:
        with pytest.raises(DurationNotWholeStepsError):
            simulation.step_simulation(
                timedelta(seconds=simulation.simulator.step_size * 1.5)
            )
    finally:
        simulation.stop_simulation()


def test_every_physics_step_goes_through_the_simulators_step(monkeypatch):
    simulation = started(_hinge_world().world)
    pre_step_calls = []
    monkeypatch.setattr(
        simulation.simulator,
        "pre_step_callback",
        lambda: pre_step_calls.append(simulation.simulator.current_number_of_steps),
    )
    try:
        simulation.step_simulation(
            timedelta(seconds=simulation.simulator.step_size * 3)
        )
    finally:
        simulation.stop_simulation()
    assert len(pre_step_calls) == 3


def test_stepping_the_simulation_draws_it_once(monkeypatch):
    simulation = started(_hinge_world().world)
    draws = []
    monkeypatch.setattr(simulation.simulator, "render", lambda: draws.append(True))
    try:
        simulation.step_simulation(
            timedelta(seconds=simulation.simulator.step_size * 3)
        )
    finally:
        simulation.stop_simulation()
    assert len(draws) == 1


# %% articulations


def test_an_articulation_moves_only_through_its_joints():
    simulation = started(_hinge_world().world)
    try:
        articulations = [
            Articulation(str(prim.GetPath()))
            for prim in omni.usd.get_context().get_stage().Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        shapes = [articulation.mass_matrix_shape for articulation in articulations]
        joints = [articulation.num_dofs for articulation in articulations]
    finally:
        simulation.stop_simulation()
    assert shapes == [(count, count) for count in joints]


# %% servos


def _arm_resting_on_its_mount() -> World:
    """
    :return: A world with an arm on a servoed hinge on top of the static block it is
        mounted on, sunk a little into it.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        mount = Body(name=PrefixedName("mount"))
        mount.collision = _box(mount, Scale(0.4, 0.4, 0.1))
        world.add_connection(FixedConnection(parent=root, child=mount))
        arm = Body(name=PrefixedName("arm"))
        arm.collision = _box(arm, Scale(0.3, 0.04, 0.04))
        dof = DegreeOfFreedom(
            name=PrefixedName("hinge"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-1.0, upper_position=1.0
            ),
        )
        world.add_degree_of_freedom(dof)
        world.add_connection(
            ScrewAxisConnection(
                name=PrefixedName("hinge"),
                parent=mount,
                child=arm,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.05, reference_frame=mount
                ),
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3.Z(reference_frame=arm)
                ),
                raw_dof=dof,
            )
        )
        servo = PositionServo(
            name=PrefixedName("hinge_servo"),
            gains=ServoGains(stiffness=50.0, damping=5.0, torque_limit=2.0),
        )
        servo.add_dof(dof)
        world.add_actuator(servo)
    return world


def test_an_arm_resting_on_its_mount_turns_to_its_set_point():
    world = _arm_resting_on_its_mount()
    [servo] = world.actuators
    [dof] = servo.dofs
    set_point = 0.8
    simulation = started(world)
    try:
        world.state[dof.id].position = set_point
        world.notify_state_change()
        simulation.step_simulation(timedelta(seconds=2))
        reached = simulation.servo_positions(servo_names=[servo.name.name])[
            servo.name.name
        ]
    finally:
        simulation.stop_simulation()
    assert reached == pytest.approx(set_point, abs=0.02)


def started(world) -> IsaacSim:
    """
    :return: The world's simulation, started stepped.
    """
    simulation = IsaacSim(world=world)
    simulation.start_stepped_simulation()
    return simulation


def test_a_servoed_hinge_holds_where_the_world_has_it():
    hinge_world = _hinge_world(hinge_position=0.3)
    simulation = started(hinge_world.world)
    try:
        simulation.step_simulation(timedelta(seconds=1))
        positions = simulation.servo_positions(servo_names=["hinge_servo"])
    finally:
        simulation.stop_simulation()
    assert positions["hinge_servo"] == pytest.approx(0.3, abs=0.02)


def test_the_position_of_a_servo_the_world_does_not_have_is_refused() -> None:
    simulation = started(_hinge_world().world)
    try:
        with pytest.raises(WorldEntityNotFoundError):
            simulation.servo_positions(servo_names=["no_such_servo"])
    finally:
        simulation.stop_simulation()


def test_a_new_set_point_drives_the_hinge_there_through_the_physics():
    hinge_world = _hinge_world()
    world = hinge_world.world
    simulation = started(world)
    try:
        world.state[hinge_world.hinge.raw_dof.id].position = 0.6
        world.notify_state_change()
        simulation.step_simulation(timedelta(milliseconds=50))
        on_the_way = simulation.servo_positions(servo_names=["hinge_servo"])[
            "hinge_servo"
        ]
        simulation.step_simulation(timedelta(seconds=2))
        arrived = simulation.servo_positions(servo_names=["hinge_servo"])["hinge_servo"]
    finally:
        simulation.stop_simulation()
    assert 0.0 < on_the_way < 0.6
    assert arrived == pytest.approx(0.6, abs=0.02)
    assert world.state[hinge_world.hinge.raw_dof.id].position == 0.6


def test_the_simulation_starts_where_the_world_has_its_joints():
    driven = _driven_base_world()
    world = driven.world
    drive = driven.drive
    axes = (drive.x, drive.y, drive.yaw)
    before = [world.state[dof.id].position for dof in axes]
    simulation = started(world)
    try:
        simulation.step_simulation(timedelta(milliseconds=100))
    finally:
        simulation.stop_simulation()
    assert [world.state[dof.id].position for dof in axes] == pytest.approx(
        before, abs=0.005
    )


def test_a_simulation_puts_no_joint_its_stage_states_where_the_world_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hinge_world = _hinge_world(hinge_position=0.3)
    simulation = IsaacSim(world=hinge_world.world)
    put = []
    put_joints = simulation.simulator.set_joint_positions
    monkeypatch.setattr(
        simulation.simulator,
        "set_joint_positions",
        lambda positions: (put.append(positions), put_joints(positions=positions)),
    )
    simulation.start_stepped_simulation()
    simulation.stop_simulation()

    assert put == [{}]


def test_a_joint_the_world_moved_since_its_stage_was_written_is_put_there_at_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hinge_world = _hinge_world(hinge_position=0.3)
    world = hinge_world.world
    simulation = IsaacSim(world=world)
    world.state[hinge_world.hinge.raw_dof.id].position = 0.5
    world.notify_state_change()
    put = []
    put_joints = simulation.simulator.set_joint_positions
    monkeypatch.setattr(
        simulation.simulator,
        "set_joint_positions",
        lambda positions: (
            put.append(list(positions.values())),
            put_joints(positions=positions),
        ),
    )
    simulation.start_stepped_simulation()
    simulation.stop_simulation()

    assert put == [[0.5]]


# %% free bodies


def test_a_free_box_falls_onto_the_base_and_the_world_follows_it():
    hinge_world = _hinge_world()
    world = hinge_world.world
    simulation = started(world)
    try:
        simulation.step_simulation(timedelta(seconds=2))
    finally:
        simulation.stop_simulation()
    [base_shape] = hinge_world.base.collision.shapes
    [box_shape] = hinge_world.free_box.collision.shapes
    resting_height = base_shape.scale.z / 2 + box_shape.scale.z / 2
    assert float(hinge_world.free_box.global_pose.z) == pytest.approx(
        resting_height, abs=0.01
    )


def test_a_free_box_whose_weight_is_carried_stays_where_it_is():
    hinge_world = _hinge_world()
    world = hinge_world.world
    hinge_world.free_box.add_simulator_property(GravityCompensation(fraction=1.0))
    height = float(hinge_world.free_box.global_pose.z)
    simulation = started(world)
    try:
        simulation.step_simulation(timedelta(seconds=1))
    finally:
        simulation.stop_simulation()
    assert float(hinge_world.free_box.global_pose.z) == pytest.approx(height, abs=0.001)


def test_a_tilted_free_box_whose_weight_is_carried_is_read_back_as_it_was_turned():
    hinge_world = _hinge_world()
    box = hinge_world.free_box
    box.add_simulator_property(GravityCompensation(fraction=1.0))
    standing = box.parent_connection.origin.to_np()
    box.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=standing[0, 3],
        y=standing[1, 3],
        z=standing[2, 3],
        roll=0.2,
        pitch=0.1,
        yaw=0.7,
        reference_frame=box.parent_connection.parent,
    )
    turned = box.global_pose.to_np()
    simulation = started(hinge_world.world)
    try:
        simulation.step_simulation(timedelta(seconds=1))
    finally:
        simulation.stop_simulation()

    assert box.global_pose.to_np() == pytest.approx(turned, abs=0.001)


# %% pictures
class PicturePrim(StrEnum):
    """
    The prims the tests add to the stage to take pictures.
    """

    CAMERA = "/World/Camera"
    """
    The camera pictures are taken with.
    """


def stage_height_of(*, body: Body) -> float:
    """
    :return: How high the stage has the prim standing for the body.
    """
    [prim] = [
        prim
        for prim in omni.usd.get_context().get_stage().Traverse()
        if prim.GetCustomDataByKey(UsdCustomDataKey.ID.value) == str(body.id)
    ]
    return float(
        UsdGeom.Xformable(prim)
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .ExtractTranslation()[2]
    )


def test_a_picture_brings_a_stage_nothing_is_written_to_up_to_date() -> None:
    hinge_world = _hinge_world()
    simulation = IsaacSim(
        world=hinge_world.world, written_to_stage=WrittenToStage.NOTHING
    )
    simulation.start_stepped_simulation()
    UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), PicturePrim.CAMERA.value)
    try:
        simulation.step_simulation(timedelta(seconds=2))
        simulation.simulator.capture_rgb(
            camera_path=PicturePrim.CAMERA, height=120, width=160
        )
        drawn_height = stage_height_of(body=hinge_world.free_box)
    finally:
        simulation.stop_simulation()

    assert drawn_height == pytest.approx(
        float(hinge_world.free_box.global_pose.z), abs=0.001
    )


# %% joint friction


@dataclass
class FlapWorld:
    """
    A world with a flap of 1 kg held level on a horizontal hinge, its weight turning it
    down.
    """

    world: World
    """
    The world itself.
    """

    hinge: ScrewAxisConnection
    """
    The hinge the flap turns on.
    """


def _flap_world(dry_friction_per_weight_torque: float) -> FlapWorld:
    """
    :param dry_friction_per_weight_torque: How many times the torque of the flap's
        weight its hinge's dry friction holds.
    """
    world = World()
    lever = 0.1
    weight_torque = Inertial().mass * UsdBuilder().gravity * lever
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        flap = Body(name=PrefixedName("flap"))
        flap.inertial = Inertial(
            center_of_mass=Point3(lever, 0.0, 0.0),
            inertia=InertiaTensor.from_values(0.01, 0.01, 0.01, 0.0, 0.0, 0.0),
        )
        dof = DegreeOfFreedom(
            name=PrefixedName("flap_hinge"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-math.pi, upper_position=math.pi
            ),
        )
        world.add_degree_of_freedom(dof)
        hinge = ScrewAxisConnection(
            name=PrefixedName("flap_hinge"),
            parent=root,
            child=flap,
            parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                z=1.0, reference_frame=root
            ),
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3.Y(reference_frame=flap)
            ),
            raw_dof=dof,
            dynamics=JointDynamics(
                dry_friction=dry_friction_per_weight_torque * weight_torque
            ),
        )
        world.add_connection(hinge)
    return FlapWorld(world=world, hinge=hinge)


def test_a_hinges_friction_holds_a_flap_whose_weight_turns_it_less():
    flap = _flap_world(dry_friction_per_weight_torque=2.0)
    simulation = started(flap.world)
    try:
        simulation.step_simulation(timedelta(seconds=1))
    finally:
        simulation.stop_simulation()
    assert flap.hinge.position == pytest.approx(0.0, abs=0.01)


def test_a_flap_whose_weight_turns_it_more_than_its_hinges_friction_falls():
    flap = _flap_world(dry_friction_per_weight_torque=0.5)
    simulation = started(flap.world)
    try:
        simulation.step_simulation(timedelta(seconds=1))
    finally:
        simulation.stop_simulation()
    assert abs(flap.hinge.position) > 0.3


# %% friction between surfaces


@dataclass
class SlopeWorld:
    """
    A world with a plate fixed at a slope and a box lying free on it.
    """

    world: World
    """
    The world itself.
    """

    box: Body
    """
    The box on the slope.
    """

    friction_needed_to_stay: float
    """
    The friction between box and slope below which the box slides down.
    """

    def distance_the_box_slides(self, *, duration: timedelta) -> float:
        """
        :param duration: How long the world is simulated.
        :return: How far the box is from where it started once that time has passed.
        """
        start = self.box.global_pose.to_np()[:3, 3].copy()
        simulation = started(self.world)
        try:
            simulation.step_simulation(duration)
        finally:
            simulation.stop_simulation()
        return float(np.linalg.norm(self.box.global_pose.to_np()[:3, 3] - start))


def _slope_world(
    *, box_friction: float | None, slope_friction: float | None
) -> SlopeWorld:
    """
    :param box_friction: The sliding friction the box states, or ``None`` to state none.
    :param slope_friction: The sliding friction the slope states, or ``None`` to state
        none.
    :return: A box on a slope it stays on with a friction of 0.7 or more.
    """
    friction_needed_to_stay = 0.7
    steepness = math.atan(friction_needed_to_stay)
    slope_scale = Scale(1.0, 0.5, 0.02)
    box_scale = Scale(0.1, 0.1, 0.1)
    box_above_slope_centre = slope_scale.z / 2 + box_scale.z / 2
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        slope = Body(name=PrefixedName("slope"))
        slope.collision = _box(slope, slope_scale)
        world.add_connection(
            FixedConnection(
                parent=root,
                child=slope,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=1.0, pitch=steepness, reference_frame=root
                ),
            )
        )
        box = Body(name=PrefixedName("box"))
        box.collision = _box(box, box_scale)
        box.inertial = Inertial(mass=0.5)
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=box_above_slope_centre * math.sin(steepness),
                    z=1.0 + box_above_slope_centre * math.cos(steepness),
                    pitch=steepness,
                    reference_frame=root,
                ),
            )
        )
    for body, friction in ((box, box_friction), (slope, slope_friction)):
        if friction is not None:
            ContactParameters.create_for_surface(sliding_friction=friction).apply_to(
                [body]
            )
    return SlopeWorld(
        world=world, box=box, friction_needed_to_stay=friction_needed_to_stay
    )


def test_a_box_stating_no_friction_slides_down_a_slope_the_default_does_not_hold():
    slope = _slope_world(box_friction=None, slope_friction=None)
    assert slope.distance_the_box_slides(duration=timedelta(seconds=1)) > 0.2


def test_a_box_stating_more_friction_than_its_slope_needs_stays_on_it():
    slope = _slope_world(box_friction=0.8, slope_friction=None)
    assert slope.friction_needed_to_stay < 0.8
    assert slope.distance_the_box_slides(
        duration=timedelta(seconds=1)
    ) == pytest.approx(0.0, abs=0.01)


def test_a_slope_stating_more_friction_than_needed_holds_a_box_stating_none():
    slope = _slope_world(box_friction=None, slope_friction=0.8)
    assert slope.friction_needed_to_stay < 0.8
    assert slope.distance_the_box_slides(
        duration=timedelta(seconds=1)
    ) == pytest.approx(0.0, abs=0.01)


def test_a_box_slides_when_neither_it_nor_its_slope_states_the_friction_needed():
    slope = _slope_world(box_friction=0.6, slope_friction=0.6)
    assert slope.friction_needed_to_stay > 0.6
    assert slope.distance_the_box_slides(duration=timedelta(seconds=1)) > 0.2


# %% friction against turning


@dataclass
class TurntableWorld:
    """
    A world with a plate turned by a servo about its upright axis and a ball resting on
    the axis, touching the plate at a single point.
    """

    world: World
    """
    The world itself.
    """

    ball: Body
    """
    The ball on the plate.
    """

    turn: DegreeOfFreedom
    """
    How far the plate is turned about its upright axis.
    """

    def ball_heading_after_turning(self, *, angle: float) -> float:
        """
        :param angle: How far the plate is turned, in radians.
        :return: How far the ball has turned about the upright axis two seconds after
            the plate was set to turn.
        """
        simulation = started(self.world)
        try:
            self.world.state[self.turn.id].position = angle
            self.world.notify_state_change()
            simulation.step_simulation(timedelta(seconds=2))
        finally:
            simulation.stop_simulation()
        rotation = self.ball.global_pose.to_np()[:3, :3]
        return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def _turntable_world(*, ball_friction: ContactFriction) -> TurntableWorld:
    """
    :param ball_friction: The friction the ball states.
    :return: A ball resting on the axis of a plate a servo turns.
    """
    plate_scale = Scale(0.4, 0.4, 0.02)
    radius = 0.05
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        plate = Body(name=PrefixedName("plate"))
        plate.collision = _box(plate, plate_scale)
        plate.inertial = Inertial(mass=1.0)
        turn = DegreeOfFreedom(
            name=PrefixedName("turn"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-2.0, upper_position=2.0
            ),
        )
        world.add_degree_of_freedom(turn)
        world.add_connection(
            ScrewAxisConnection(
                name=PrefixedName("turn"),
                parent=root,
                child=plate,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.5, reference_frame=root
                ),
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3.Z(reference_frame=plate)
                ),
                raw_dof=turn,
            )
        )
        servo = PositionServo(
            name=PrefixedName("turn_servo"),
            gains=ServoGains(stiffness=50.0, damping=5.0, torque_limit=20.0),
        )
        servo.add_dof(turn)
        world.add_actuator(servo)
        ball = Body(name=PrefixedName("ball"))
        ball.collision = ShapeCollection(
            [
                Sphere(
                    origin=HomogeneousTransformationMatrix(reference_frame=ball),
                    radius=radius,
                )
            ],
            reference_frame=ball,
        )
        ball.inertial = Inertial(
            mass=0.5,
            inertia=InertiaTensor.from_values(
                *([2.0 / 5.0 * 0.5 * radius**2] * 3), 0.0, 0.0, 0.0
            ),
        )
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=ball,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.5 + plate_scale.z / 2 + radius, reference_frame=root
                ),
            )
        )
    ContactParameters(friction=ball_friction).apply_to([ball])
    return TurntableWorld(world=world, ball=ball, turn=turn)


def test_a_ball_stating_no_torsional_friction_stays_while_the_plate_turns_under_it():
    turntable = _turntable_world(
        ball_friction=ContactFriction(sliding=1.0, torsional=0.0, rolling=0.0)
    )
    assert turntable.ball_heading_after_turning(angle=0.8) == pytest.approx(
        0.0, abs=0.05
    )


def test_a_ball_stating_torsional_friction_turns_with_the_plate_under_it():
    turntable = _turntable_world(
        ball_friction=ContactFriction(sliding=1.0, torsional=0.05, rolling=0.0)
    )
    assert turntable.ball_heading_after_turning(angle=0.8) == pytest.approx(
        0.8, abs=0.05
    )


# %% a hollow mesh
@dataclass
class CupWorld:
    """
    A world with a cup standing free on a table and a ball above the cup's opening.
    """

    world: World
    """
    The world itself.
    """

    ball: Body
    """
    The ball.
    """

    ball_radius: float
    """
    The radius of the ball, in metres.
    """

    rim_height: float
    """
    How high the rim of the cup is, in metres.
    """


def _cup_world() -> CupWorld:
    """
    :return: A ball held 5 cm above the opening of a cup that stands free on a table.
    """
    table_scale = Scale(0.4, 0.4, 0.02)
    table_top = 0.5 + table_scale.z / 2
    ball_radius = 0.012
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        table = Body(name=PrefixedName("table"))
        table.collision = _box(table, table_scale)
        world.add_connection(
            FixedConnection(
                parent=root,
                child=table,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.5, reference_frame=root
                ),
            )
        )
        cup = Body(name=PrefixedName("cup"))
        cup_mesh = Mesh(
            filename=PackageUriResolver().resolve(
                "package://iai_objects/objects/jeroen_cup.stl"
            ),
            origin=HomogeneousTransformationMatrix(reference_frame=cup),
        )
        cup.collision = ShapeCollection([cup_mesh], reference_frame=cup)
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=cup,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=table_top, reference_frame=root
                ),
            )
        )
        rim_height = table_top + float(cup_mesh.mesh.bounds[1][2])
        ball = Body(name=PrefixedName("ball"))
        ball.collision = ShapeCollection(
            [
                Sphere(
                    origin=HomogeneousTransformationMatrix(reference_frame=ball),
                    radius=ball_radius,
                )
            ],
            reference_frame=ball,
        )
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=ball,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=rim_height + 0.05, reference_frame=root
                ),
            )
        )
    return CupWorld(
        world=world, ball=ball, ball_radius=ball_radius, rim_height=rim_height
    )


def ball_height_after_a_second(
    *, cup_world: CupWorld, builder: UsdBuilder, tmp_path: Path
) -> float:
    """
    :return: How high the ball is a second after it was let go above the cup, in a
        simulation of the stage the builder writes of the world.
    """
    stage_file = tmp_path / "scene.usdc"
    builder.build_world(world=cup_world.world, file_path=str(stage_file))
    simulation = IsaacSim(world=cup_world.world, written_stage=stage_file)
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(timedelta(seconds=1))
    finally:
        simulation.stop_simulation()
    return float(cup_world.ball.global_pose.z)


def test_a_ball_rests_on_top_of_a_cup_that_collides_as_its_convex_hull(
    tmp_path: Path,
) -> None:
    cup_world = _cup_world()
    ball_height = ball_height_after_a_second(
        cup_world=cup_world, builder=UsdBuilder(), tmp_path=tmp_path
    )
    assert ball_height == pytest.approx(
        cup_world.rim_height + cup_world.ball_radius, abs=0.005
    )


def test_a_ball_falls_into_a_cup_that_collides_as_convex_parts(tmp_path: Path) -> None:
    cup_world = _cup_world()
    ball_height = ball_height_after_a_second(
        cup_world=cup_world,
        builder=UsdBuilder(moving_mesh_collision=UsdMeshCollision.CONVEX_DECOMPOSITION),
        tmp_path=tmp_path,
    )
    assert ball_height < cup_world.rim_height - cup_world.ball_radius


# %% a door that comes out of its cabinet as it opens


def test_an_inset_door_on_two_joints_stays_shut_when_nothing_pushes_it():
    inset_door = _inset_door_world()
    simulation = started(inset_door.world)
    try:
        simulation.step_simulation(timedelta(seconds=2))
    finally:
        simulation.stop_simulation()
    assert inset_door.hinge.position == pytest.approx(0.0, abs=0.01)


def test_an_inset_doors_frame_slides_out_by_its_multiplier_per_radian_the_door_turns():
    inset_door = _inset_door_world()
    world = inset_door.world
    simulation = started(world)
    try:
        world.state[inset_door.hinge.raw_dof.id].position = 0.5
        world.notify_state_change()
        simulation.step_simulation(timedelta(seconds=0.5))
        [frame_joint_path] = [
            path
            for path in simulation.simulator.joint_paths
            if path.endswith(inset_door.frame_joint.name.name)
        ]
        slid = simulation.simulator.joint_positions(paths=[frame_joint_path])[
            frame_joint_path
        ]
    finally:
        simulation.stop_simulation()
    assert inset_door.hinge.position > 0.4
    assert slid == pytest.approx(
        inset_door.frame_joint.multiplier * inset_door.hinge.position, abs=1e-5
    )


# %% a wheeled drive


def test_a_drive_commanded_forward_moves_its_base_along_its_heading_at_that_speed():
    driven = _driven_base_world()
    world = driven.world
    drive = driven.drive
    speed = 0.2
    simulation = started(world)
    try:
        world.state[drive.x_velocity.id].velocity = speed
        world.notify_state_change()
        simulation.step_simulation(timedelta(seconds=1.5))
        before = [world.state[dof.id].position for dof in (drive.x, drive.y)]
        simulation.step_simulation(timedelta(seconds=0.5))
        after = [world.state[dof.id].position for dof in (drive.x, drive.y)]
    finally:
        simulation.stop_simulation()
    yaw = world.state[drive.yaw.id].position
    velocity = [(end - begin) / 0.5 for begin, end in zip(before, after)]
    assert velocity == pytest.approx(
        [speed * math.cos(yaw), speed * math.sin(yaw)], abs=0.01
    )


def _driven_base_as_heavy_as_a_full_size_robot() -> DrivenBaseWorld:
    """
    :return: The driven base, weighing as much as a full-size mobile robot and driven as
        stiffly as one.
    """
    driven = _driven_base_world()
    driven.drive.child.inertial = Inertial(
        mass=270.0, inertia=InertiaTensor.from_values(20.0, 20.0, 20.0, 0.0, 0.0, 0.0)
    )
    for servo in driven.world.actuators:
        [degree_of_freedom] = servo.dofs
        servo.gains = (
            VelocityServoGains(damping=5000.0, torque_limit=5000.0)
            if degree_of_freedom == driven.drive.yaw
            else VelocityServoGains(damping=20000.0, torque_limit=10000.0)
        )
    return driven


def test_a_base_as_heavy_as_a_full_size_robot_turns_at_the_commanded_rate():
    driven = _driven_base_as_heavy_as_a_full_size_robot()
    world = driven.world
    yaw = driven.drive.yaw
    rate = 0.3
    simulation = started(world)
    try:
        world.state[yaw.id].velocity = rate
        world.notify_state_change()
        simulation.step_simulation(timedelta(seconds=0.5))
        before = world.state[yaw.id].position
        simulation.step_simulation(timedelta(seconds=0.5))
        after = world.state[yaw.id].position
    finally:
        simulation.stop_simulation()
    assert (after - before) / 0.5 == pytest.approx(rate, abs=0.01)


def test_the_world_moving_a_drives_odometry_leaves_the_base_where_it_is():
    driven = _driven_base_world()
    world = driven.world
    x = driven.drive.x
    simulation = started(world)
    try:
        measured = world.state[x.id].position
        world.state[x.id].position = measured + 1.0
        world.notify_state_change()
        simulation.step_simulation(timedelta(milliseconds=100))
    finally:
        simulation.stop_simulation()
    assert world.state[x.id].position == pytest.approx(measured, abs=0.005)


# %% the world's structure


def test_adding_a_body_while_isaac_simulates_the_world_is_refused():
    hinge_world = _hinge_world()
    world = hinge_world.world
    simulation = started(world)
    try:
        with pytest.raises(WorldStructureChangedUnderIsaacError):
            with world.modify_world():
                world.add_connection(
                    FixedConnection(
                        parent=hinge_world.base, child=Body(name=PrefixedName("late"))
                    )
                )
    finally:
        simulation.stop_simulation()


def test_removing_a_body_while_isaac_simulates_the_world_is_refused() -> None:
    hinge_world = _hinge_world()
    world = hinge_world.world
    simulation = started(world)
    try:
        with pytest.raises(WorldStructureChangedUnderIsaacError):
            with world.modify_world():
                world.remove_connection(hinge_world.free_box.parent_connection)
                world.remove_kinematic_structure_entity(hinge_world.free_box)
    finally:
        simulation.stop_simulation()


def test_removing_a_servo_while_isaac_simulates_the_world_is_refused() -> None:
    hinge_world = _hinge_world()
    world = hinge_world.world
    [hinge_servo] = [
        servo for servo in world.actuators if servo.name.name == "hinge_servo"
    ]
    simulation = started(world)
    try:
        with pytest.raises(WorldStructureChangedUnderIsaacError):
            with world.modify_world():
                world.remove_actuator(hinge_servo)
    finally:
        simulation.stop_simulation()


# %% a stage already written
def test_a_simulation_loads_a_stage_already_written_for_its_world(
    tmp_path, monkeypatch
):
    driven = _driven_base_world()
    world = driven.world
    drive = driven.drive
    axes = (drive.x, drive.y, drive.yaw)
    before = [world.state[dof.id].position for dof in axes]
    stage_file = tmp_path / "scene.usdc"
    UsdBuilder().build_world(world=world, file_path=str(stage_file))
    written_again = []
    monkeypatch.setattr(
        UsdBuilder,
        "build_world",
        lambda builder, world, file_path: written_again.append(file_path),
    )

    simulation = IsaacSim(world=world, written_stage=stage_file)
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(timedelta(milliseconds=100))
    finally:
        simulation.stop_simulation()

    assert written_again == []
    assert [world.state[dof.id].position for dof in axes] == pytest.approx(
        before, abs=0.005
    )


def test_a_stage_written_for_another_world_is_refused(tmp_path: Path) -> None:
    stage_file = tmp_path / "scene.usdc"
    UsdBuilder().build_world(world=_hinge_world().world, file_path=str(stage_file))
    simulation = IsaacSim(world=_hinge_world().world, written_stage=stage_file)
    try:
        with pytest.raises(WorldEntityWithIDNotFoundError):
            simulation.start_stepped_simulation()
    finally:
        simulation.simulator.stop()


# %% the device physics runs on
def test_a_simulation_runs_physics_on_the_device_asked_for() -> None:
    simulation = IsaacSim(world=_driven_base_world().world, device=PhysicsDevice.CUDA)

    assert simulation.simulator.device is PhysicsDevice.CUDA


def test_a_simulation_of_a_stage_already_written_runs_physics_on_the_device_asked_for(
    tmp_path,
) -> None:
    world = _driven_base_world().world
    stage_file = tmp_path / "scene.usdc"
    UsdBuilder().build_world(world=world, file_path=str(stage_file))

    simulation = IsaacSim(
        world=world, written_stage=stage_file, device=PhysicsDevice.CUDA
    )

    assert simulation.simulator.device is PhysicsDevice.CUDA


# %% what physics writes to the stage
def test_a_simulation_has_physics_write_to_the_stage_what_is_asked_for() -> None:
    simulation = IsaacSim(
        world=_driven_base_world().world, written_to_stage=WrittenToStage.NOTHING
    )

    assert simulation.simulator.written_to_stage is WrittenToStage.NOTHING


def test_a_simulation_of_a_stage_already_written_has_physics_write_to_it_what_is_asked_for(
    tmp_path,
) -> None:
    world = _driven_base_world().world
    stage_file = tmp_path / "scene.usdc"
    UsdBuilder().build_world(world=world, file_path=str(stage_file))

    simulation = IsaacSim(
        world=world, written_stage=stage_file, written_to_stage=WrittenToStage.PARTICLES
    )

    assert simulation.simulator.written_to_stage is WrittenToStage.PARTICLES
