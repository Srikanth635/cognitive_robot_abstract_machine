"""
Tests for writing a world as a USD stage, the scene a PhysX simulator such as Isaac Sim
loads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual import ColorVisuals, TextureVisuals
from trimesh.visual.material import PBRMaterial, SimpleMaterial

from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    MujocoCamera,
    MujocoGeom,
    MujocoLight,
)
from semantic_digital_twin.adapters.usd.exceptions import (
    HelicalConnectionUnsupportedByUsdError,
    UnsupportedFollowingModeError,
)
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.adapters.usd.builder import UsdBuilder
from semantic_digital_twin.adapters.usd.stage import (
    UsdCustomDataKey,
    UsdJointAxisProperty,
    UsdJointStateProperty,
    UsdMaterialPurpose,
    UsdMeshCollision,
    UsdMimicJointProperty,
    UsdPhysxAttribute,
    UsdPhysxForceMode,
    UsdPhysxFrictionCombineMode,
    UsdPhysxSchema,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Vector3,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactParameters,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    OmniDrive,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Box, Color, Mesh, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    GravityCompensation,
    PositionServo,
    VelocityServo,
)

from .usd_stages import PXR_AVAILABLE

if PXR_AVAILABLE:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

pytestmark = pytest.mark.skipif(
    not PXR_AVAILABLE, reason="usd-core (pxr) not installed"
)

# %% worlds to build


def _box(body: Body, scale: Scale) -> ShapeCollection:
    return ShapeCollection(
        [
            Box(
                origin=HomogeneousTransformationMatrix(reference_frame=body),
                scale=scale,
            )
        ],
        reference_frame=body,
    )


@dataclass
class HingeWorld:
    """
    A world with a static base, an arm on a servoed hinge, a carriage on a servoed slide
    and a free box, and the handles a test needs.
    """

    world: World
    """
    The world itself.
    """

    base: Body
    """
    The base, fixed to the world's root.
    """

    hinge: ScrewAxisConnection
    """
    The hinge the arm turns on.
    """

    slide: ScrewAxisConnection
    """
    The slide the carriage moves along.
    """

    free_box: Body
    """
    A box free to move, one metre above the root.
    """

    hinge_gains: ServoGains
    """
    The gains of the hinge's servo.
    """

    slide_gains: ServoGains
    """
    The gains of the slide's servo.
    """


def _hinge_world(hinge_position: float = 0.0) -> HingeWorld:
    world = World()
    hinge_gains = ServoGains(stiffness=50.0, damping=5.0, torque_limit=2.0)
    slide_gains = ServoGains(stiffness=400.0, damping=40.0, torque_limit=100.0)
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        base = Body(name=PrefixedName("base"))
        base.collision = _box(base, Scale(0.4, 0.4, 0.1))
        world.add_connection(FixedConnection(parent=root, child=base))

        arm = Body(name=PrefixedName("arm"))
        arm.collision = _box(arm, Scale(0.2, 0.02, 0.02))
        hinge_dof = DegreeOfFreedom(
            name=PrefixedName("hinge"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-1.0, upper_position=1.0
            ),
        )
        world.add_degree_of_freedom(hinge_dof)
        hinge = ScrewAxisConnection(
            name=PrefixedName("hinge"),
            parent=base,
            child=arm,
            parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=0.1, z=0.2, reference_frame=base
            ),
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3.Y(reference_frame=arm)
            ),
            raw_dof=hinge_dof,
        )
        world.add_connection(hinge)

        carriage = Body(name=PrefixedName("carriage"))
        carriage.collision = _box(carriage, Scale(0.05, 0.05, 0.05))
        slide_dof = DegreeOfFreedom(
            name=PrefixedName("slide"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0, upper_position=0.3
            ),
        )
        world.add_degree_of_freedom(slide_dof)
        slide = ScrewAxisConnection(
            name=PrefixedName("slide"),
            parent=base,
            child=carriage,
            parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                y=0.3, reference_frame=base
            ),
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3.X(reference_frame=carriage)
            ),
            raw_dof=slide_dof,
        )
        world.add_connection(slide)

        free_box = Body(name=PrefixedName("free.box"))
        free_box.collision = _box(free_box, Scale(0.1, 0.2, 0.3))
        free_box.inertial = Inertial(mass=0.5)
        world.add_connection(
            Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=free_box,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=1.0, reference_frame=root
                ),
            )
        )

        for name, dof, gains in (
            ("hinge_servo", hinge_dof, hinge_gains),
            ("slide_servo", slide_dof, slide_gains),
        ):
            servo = PositionServo(name=PrefixedName(name), gains=gains)
            servo.add_dof(dof)
            world.add_actuator(servo)
    with world.modify_world():
        world.state[hinge_dof.id].position = hinge_position
    world.notify_state_change()
    return HingeWorld(
        world=world,
        base=base,
        hinge=hinge,
        slide=slide,
        free_box=free_box,
        hinge_gains=hinge_gains,
        slide_gains=slide_gains,
    )


def built(world: World, tmp_path: Path) -> Usd.Stage:
    """
    :return: The stage the builder wrote for the world, opened from its file.
    """
    file_path = tmp_path / "scene.usda"
    UsdBuilder().build_world(world=world, file_path=str(file_path))
    return Usd.Stage.Open(str(file_path))


def prim_of(stage: Usd.Stage, body: Body) -> Usd.Prim:
    """
    :return: The prim the builder made of the body.
    """
    [prim] = [
        prim
        for prim in stage.Traverse()
        if prim.GetCustomDataByKey(UsdCustomDataKey.NAME) == body.name.name
    ]
    return prim


def joint_of(stage: Usd.Stage, connection) -> UsdPhysics.Joint:
    """
    :return: The joint the builder made of the connection.
    """
    [prim] = [
        prim
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint)
        and prim.GetCustomDataByKey(UsdCustomDataKey.NAME) == connection.name.name
    ]
    return UsdPhysics.Joint(prim)


def world_transform(prim: Usd.Prim) -> Gf.Matrix4d:
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def joint_frame_in_world(stage: Usd.Stage, joint: UsdPhysics.Joint, side: int):
    """
    :return: The rotation matrix and position of the joint's frame in the world, as
        seen from body0 (side 0) or body1 (side 1).
    """
    body_relationship = joint.GetBody0Rel() if side == 0 else joint.GetBody1Rel()
    local_position = (
        joint.GetLocalPos0Attr() if side == 0 else joint.GetLocalPos1Attr()
    ).Get()
    local_rotation = (
        joint.GetLocalRot0Attr() if side == 0 else joint.GetLocalRot1Attr()
    ).Get()
    body = stage.GetPrimAtPath(body_relationship.GetTargets()[0])
    body_to_world = Gf.Transform(world_transform(body))
    body_rotation = np.array(Gf.Matrix3d(body_to_world.GetRotation())).T
    local = np.array(Gf.Matrix3d(Gf.Rotation(Gf.Quatd(local_rotation)))).T
    position = np.array(body_to_world.GetTranslation()) + body_rotation @ np.array(
        local_position
    )
    return body_rotation @ local, position


# %% the stage


def test_the_stage_simulates_gravity_pulling_down(tmp_path):
    stage = built(_hinge_world().world, tmp_path)
    [scene] = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    physics_scene = UsdPhysics.Scene(scene)
    assert tuple(physics_scene.GetGravityDirectionAttr().Get()) == (0.0, 0.0, -1.0)
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0


def test_every_body_keeps_its_name_on_its_prim(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    for body in (hinge_world.base, hinge_world.free_box):
        assert prim_of(stage, body).IsValid()


# %% bodies


def test_a_body_is_placed_where_the_world_has_it(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    translation = world_transform(
        prim_of(stage, hinge_world.free_box)
    ).ExtractTranslation()
    expected = hinge_world.free_box.global_pose.to_np()[:3, 3]
    assert list(translation) == pytest.approx(list(expected))


def test_a_free_body_is_a_rigid_body_without_a_joint(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    box = prim_of(stage, hinge_world.free_box)
    assert box.HasAPI(UsdPhysics.RigidBodyAPI)
    joined = [
        prim
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint)
        and box.GetPath() in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
    ]
    assert joined == []


def test_a_body_fixed_to_the_root_does_not_move(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    assert not prim_of(stage, hinge_world.base).HasAPI(UsdPhysics.RigidBodyAPI)


def test_a_body_on_a_joint_moves(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    assert prim_of(stage, hinge_world.hinge.child).HasAPI(UsdPhysics.RigidBodyAPI)


def test_a_body_with_an_inertial_has_its_mass(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    mass = UsdPhysics.MassAPI(prim_of(stage, hinge_world.free_box)).GetMassAttr().Get()
    assert mass == pytest.approx(hinge_world.free_box.inertial.mass)


# %% shapes


def test_a_box_is_a_unit_cube_scaled_to_the_boxs_size(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    [cube] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, hinge_world.free_box))
        if prim.IsA(UsdGeom.Cube)
    ]
    scale = Gf.Transform(
        world_transform(cube) * world_transform(cube.GetParent()).GetInverse()
    ).GetScale()
    size = UsdGeom.Cube(cube).GetSizeAttr().Get()
    [box] = hinge_world.free_box.collision.shapes
    assert [size * factor for factor in scale] == pytest.approx(
        list(box.scale.to_np()[:3])
    )


def test_a_collision_shape_collides(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    [cube] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, hinge_world.free_box))
        if prim.IsA(UsdGeom.Cube)
    ]
    assert cube.HasAPI(UsdPhysics.CollisionAPI)


def test_a_mesh_of_a_moving_body_collides_as_its_convex_hull(tmp_path):
    hinge_world = _hinge_world()
    world = hinge_world.world
    mesh = Mesh(
        filename=PackageUriResolver().resolve("package://iai_objects/objects/milk.stl"),
        origin=HomogeneousTransformationMatrix(reference_frame=hinge_world.free_box),
    )
    with world.modify_world():
        hinge_world.free_box.collision = ShapeCollection(
            [mesh], reference_frame=hinge_world.free_box
        )
    stage = built(world, tmp_path)
    [mesh_prim] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, hinge_world.free_box))
        if prim.IsA(UsdGeom.Mesh)
    ]
    assert len(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get()) == len(mesh.mesh.vertices)
    approximation = UsdPhysics.MeshCollisionAPI(mesh_prim).GetApproximationAttr().Get()
    assert approximation == UsdPhysics.Tokens.convexHull


@pytest.mark.parametrize("collision", list(UsdMeshCollision))
def test_a_mesh_of_a_moving_body_collides_as_the_builder_is_set(
    tmp_path: Path, collision: UsdMeshCollision
) -> None:
    hinge_world = _hinge_world()
    world = hinge_world.world
    mesh = Mesh(
        filename=PackageUriResolver().resolve("package://iai_objects/objects/milk.stl"),
        origin=HomogeneousTransformationMatrix(reference_frame=hinge_world.free_box),
    )
    with world.modify_world():
        hinge_world.free_box.collision = ShapeCollection(
            [mesh], reference_frame=hinge_world.free_box
        )
    file_path = tmp_path / "scene.usda"
    UsdBuilder(moving_mesh_collision=collision).build_world(
        world=world, file_path=str(file_path)
    )
    stage = Usd.Stage.Open(str(file_path))
    [mesh_prim] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, hinge_world.free_box))
        if prim.IsA(UsdGeom.Mesh)
    ]
    approximation = UsdPhysics.MeshCollisionAPI(mesh_prim).GetApproximationAttr().Get()
    assert approximation == collision


# %% joints


def test_a_hinge_becomes_a_revolute_joint_between_its_bodies(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    assert joint.GetPrim().IsA(UsdPhysics.RevoluteJoint)
    [anchor] = joint.GetBody0Rel().GetTargets()
    [anchoring] = [
        UsdPhysics.Joint(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.FixedJoint)
        and anchor in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
    ]
    assert anchoring.GetBody0Rel().GetTargets() == [
        prim_of(stage, hinge_world.hinge.parent).GetPath()
    ]
    assert joint.GetBody1Rel().GetTargets() == [
        prim_of(stage, hinge_world.hinge.child).GetPath()
    ]


def test_a_revolute_joints_limits_are_in_degrees(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    joint = UsdPhysics.RevoluteJoint(joint_of(stage, hinge_world.hinge).GetPrim())
    limits = hinge_world.hinge.dof.limits
    assert joint.GetLowerLimitAttr().Get() == pytest.approx(
        math.degrees(limits.lower.position)
    )
    assert joint.GetUpperLimitAttr().Get() == pytest.approx(
        math.degrees(limits.upper.position)
    )


def test_a_prismatic_joints_limits_are_in_metres(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    joint = UsdPhysics.PrismaticJoint(joint_of(stage, hinge_world.slide).GetPrim())
    limits = hinge_world.slide.dof.limits
    assert joint.GetLowerLimitAttr().Get() == pytest.approx(limits.lower.position)
    assert joint.GetUpperLimitAttr().Get() == pytest.approx(limits.upper.position)


def test_a_joint_turns_about_the_connections_axis(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    rotation, _ = joint_frame_in_world(stage, joint, side=1)
    child_rotation = hinge_world.hinge.child.global_pose.to_np()[:3, :3]
    axis_in_world = (
        child_rotation @ hinge_world.hinge.screw_axis.unit_direction.to_np()[:3]
    )
    assert list(rotation[:, 0]) == pytest.approx(list(axis_in_world), abs=1e-6)


def test_a_connection_that_turns_and_slides_at_once_is_refused(tmp_path):
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        nut = Body(name=PrefixedName("nut"))
        nut.collision = _box(nut, Scale(0.05, 0.05, 0.05))
        thread_dof = DegreeOfFreedom(name=PrefixedName("thread"))
        world.add_degree_of_freedom(thread_dof)
        world.add_connection(
            ScrewAxisConnection(
                name=PrefixedName("thread"),
                parent=root,
                child=nut,
                screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                    axis=Vector3.Z(reference_frame=nut), pitch=0.01
                ),
                raw_dof=thread_dof,
            )
        )
    with pytest.raises(HelicalConnectionUnsupportedByUsdError):
        built(world, tmp_path)


@pytest.mark.parametrize("hinge_position", [0.0, 0.3])
def test_the_joint_holds_the_position_the_world_has(tmp_path, hinge_position):
    hinge_world = _hinge_world(hinge_position)
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    parent_rotation, parent_position = joint_frame_in_world(stage, joint, side=0)
    child_rotation, child_position = joint_frame_in_world(stage, joint, side=1)
    relative = parent_rotation.T @ child_rotation
    angle_about_x = math.atan2(relative[2, 1], relative[1, 1])
    assert list(child_position) == pytest.approx(list(parent_position), abs=1e-6)
    assert list(relative[:, 0]) == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert angle_about_x == pytest.approx(hinge_position, abs=1e-6)


def stated_position(joint: UsdPhysics.Joint, instance: str) -> float:
    """
    :return: Where the joint is stated to be when a simulation of the stage starts.
    """
    return (
        joint.GetPrim()
        .GetAttribute(UsdJointStateProperty.POSITION.on(instance=instance))
        .Get()
    )


@pytest.mark.parametrize("hinge_position", [0.0, 0.3])
def test_a_hinge_states_the_position_the_world_has_in_degrees(
    tmp_path: Path, hinge_position: float
) -> None:
    hinge_world = _hinge_world(hinge_position)
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    assert stated_position(joint, UsdPhysics.Tokens.angular) == pytest.approx(
        math.degrees(hinge_position), abs=1e-5
    )


def test_a_slide_states_the_position_the_world_has_in_metres(tmp_path: Path) -> None:
    hinge_world = _hinge_world()
    with hinge_world.world.modify_world():
        hinge_world.world.state[hinge_world.slide.raw_dof.id].position = 0.05
    hinge_world.world.notify_state_change()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.slide)
    assert stated_position(joint, UsdPhysics.Tokens.linear) == pytest.approx(
        0.05, abs=1e-6
    )


def test_a_body_fixed_to_a_moving_body_is_held_by_a_fixed_joint(tmp_path):
    hinge_world = _hinge_world()
    world = hinge_world.world
    with world.modify_world():
        tip = Body(name=PrefixedName("tip"))
        tip.collision = _box(tip, Scale(0.02, 0.02, 0.02))
        world.add_connection(
            FixedConnection(
                parent=hinge_world.hinge.child,
                child=tip,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=0.1, reference_frame=hinge_world.hinge.child
                ),
            )
        )
    stage = built(world, tmp_path)
    joined = [
        UsdPhysics.Joint(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.FixedJoint)
        and prim_of(stage, tip).GetPath()
        in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
    ]
    assert len(joined) == 1
    assert prim_of(stage, tip).HasAPI(UsdPhysics.RigidBodyAPI)


# %% servos


def test_a_hinges_servo_drives_it_with_its_gains_per_degree(tmp_path):
    hinge_world = _hinge_world(hinge_position=0.3)
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge).GetPrim()
    drive = UsdPhysics.DriveAPI(joint, UsdPhysics.Tokens.angular)
    gains = hinge_world.hinge_gains
    assert drive.GetStiffnessAttr().Get() == pytest.approx(
        gains.stiffness * math.pi / 180
    )
    assert drive.GetDampingAttr().Get() == pytest.approx(gains.damping * math.pi / 180)
    assert drive.GetMaxForceAttr().Get() == pytest.approx(gains.torque_limit)
    assert drive.GetTargetPositionAttr().Get() == pytest.approx(math.degrees(0.3))


def test_a_slides_servo_drives_it_with_its_gains_per_metre(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.slide).GetPrim()
    drive = UsdPhysics.DriveAPI(joint, UsdPhysics.Tokens.linear)
    gains = hinge_world.slide_gains
    assert drive.GetStiffnessAttr().Get() == pytest.approx(gains.stiffness)
    assert drive.GetDampingAttr().Get() == pytest.approx(gains.damping)
    assert drive.GetMaxForceAttr().Get() == pytest.approx(gains.torque_limit)


# %% a base on an omnidirectional drive


@dataclass
class DrivenBaseWorld:
    """
    A world with a base on a servoed omnidirectional drive, standing away from where the
    drive starts.
    """

    world: World
    """
    The world itself.
    """

    drive: OmniDrive
    """
    The drive the base moves across the floor with.
    """

    translation_gains: VelocityServoGains
    """
    The gains of the servos driving the base along its x and y.
    """


def _driven_base_world() -> DrivenBaseWorld:
    world = World()
    translation_gains = VelocityServoGains(damping=200.0, torque_limit=1000.0)
    rotation_gains = VelocityServoGains(damping=50.0, torque_limit=500.0)
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        base = Body(name=PrefixedName("base"))
        base.collision = _box(base, Scale(0.5, 0.5, 0.2))
        drive = OmniDrive.create_with_dofs(
            world=world, parent=root, child=base, name=PrefixedName("odom_T_base")
        )
        world.add_connection(drive)
        for dof, gains in (
            (drive.x_velocity, translation_gains),
            (drive.y_velocity, translation_gains),
            (drive.yaw, rotation_gains),
        ):
            servo = VelocityServo(
                name=PrefixedName(f"{dof.name.name}_servo"), gains=gains
            )
            servo.add_dof(dof)
            world.add_actuator(servo)
    with world.modify_world():
        world.state[drive.x.id].position = 0.5
        world.state[drive.y.id].position = -0.2
        world.state[drive.yaw.id].position = 0.3
    world.notify_state_change()
    return DrivenBaseWorld(
        world=world, drive=drive, translation_gains=translation_gains
    )


def drive_joint_of(stage: Usd.Stage, degree_of_freedom: DegreeOfFreedom):
    """
    :return: The joint the builder made for a degree of freedom of a drive.
    """
    [prim] = [
        prim
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Joint)
        and prim.GetCustomDataByKey(UsdCustomDataKey.NAME)
        == degree_of_freedom.name.name
    ]
    return UsdPhysics.Joint(prim)


def test_a_servoed_drive_moves_its_base_through_a_slide_a_slide_and_a_hinge(tmp_path):
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    drive = driven.drive
    kinds = [
        drive_joint_of(stage, dof).GetPrim().GetTypeName()
        for dof in (drive.x, drive.y, drive.yaw)
    ]
    assert kinds == [
        "PhysicsPrismaticJoint",
        "PhysicsPrismaticJoint",
        "PhysicsRevoluteJoint",
    ]
    assert drive_joint_of(stage, drive.yaw).GetBody1Rel().GetTargets() == [
        prim_of(stage, drive.child).GetPath()
    ]


def test_the_drives_joints_hold_where_the_world_has_the_base(tmp_path):
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    drive = driven.drive
    readings = []
    for dof in (drive.x, drive.y):
        joint = drive_joint_of(stage, dof)
        parent_rotation, parent_position = joint_frame_in_world(stage, joint, side=0)
        _, child_position = joint_frame_in_world(stage, joint, side=1)
        readings.append(
            float(parent_rotation[:, 0] @ (child_position - parent_position))
        )
    joint = drive_joint_of(stage, drive.yaw)
    parent_rotation, _ = joint_frame_in_world(stage, joint, side=0)
    child_rotation, _ = joint_frame_in_world(stage, joint, side=1)
    relative = parent_rotation.T @ child_rotation
    readings.append(math.atan2(relative[2, 1], relative[1, 1]))
    state = driven.world.state
    assert readings == pytest.approx(
        [
            state[drive.x.id].position,
            state[drive.y.id].position,
            state[drive.yaw.id].position,
        ],
        abs=1e-6,
    )


def test_the_drives_joints_state_where_the_world_has_the_base(tmp_path: Path) -> None:
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    drive = driven.drive
    stated = [
        stated_position(drive_joint_of(stage, drive.x), UsdPhysics.Tokens.linear),
        stated_position(drive_joint_of(stage, drive.y), UsdPhysics.Tokens.linear),
        math.radians(
            stated_position(drive_joint_of(stage, drive.yaw), UsdPhysics.Tokens.angular)
        ),
    ]
    state = driven.world.state
    assert stated == pytest.approx(
        [
            state[drive.x.id].position,
            state[drive.y.id].position,
            state[drive.yaw.id].position,
        ],
        abs=1e-6,
    )


def test_a_drives_velocity_servo_drives_its_joint_by_velocity(tmp_path):
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    joint = drive_joint_of(stage, driven.drive.x).GetPrim()
    drive_api = UsdPhysics.DriveAPI(joint, UsdPhysics.Tokens.linear)
    assert drive_api.GetStiffnessAttr().Get() == 0.0
    assert drive_api.GetDampingAttr().Get() == pytest.approx(
        driven.translation_gains.damping
    )
    assert drive_api.GetTargetVelocityAttr().Get() == 0.0


# %% articulations


def _arm_chain_world() -> World:
    """
    :return: A world with a static base and an arm of two links on two hinges.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        base = Body(name=PrefixedName("base"))
        base.collision = _box(base, Scale(0.4, 0.4, 0.1))
        world.add_connection(FixedConnection(parent=root, child=base))
        parent = base
        for name in ("upper_arm", "forearm"):
            link = Body(name=PrefixedName(name))
            link.collision = _box(link, Scale(0.2, 0.02, 0.02))
            dof = DegreeOfFreedom(
                name=PrefixedName(f"{name}_joint"),
                limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=-1.0, upper_position=1.0
                ),
            )
            world.add_degree_of_freedom(dof)
            world.add_connection(
                ScrewAxisConnection(
                    name=PrefixedName(f"{name}_joint"),
                    parent=parent,
                    child=link,
                    parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=0.2, reference_frame=parent
                    ),
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3.Z(reference_frame=link)
                    ),
                    raw_dof=dof,
                )
            )
            parent = link
    return world


def articulation_roots(stage: Usd.Stage) -> list:
    return [
        prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]


def articulation_anchors(stage: Usd.Stage) -> list:
    """
    :return: The paths of the bodies the articulations' roots hold.
    """
    return [
        target
        for root in articulation_roots(stage)
        for target in UsdPhysics.Joint(root).GetBody1Rel().GetTargets()
    ]


def test_bodies_joined_by_several_joints_are_one_articulation(tmp_path):
    world = _arm_chain_world()
    stage = built(world, tmp_path)
    [root] = articulation_roots(stage)
    base = world.get_body_by_name("base")
    assert UsdPhysics.Joint(root).GetBody0Rel().GetTargets() == [
        prim_of(stage, base).GetPath()
    ]


def test_an_articulation_is_rooted_in_a_fixed_joint_so_its_base_is_fixed(tmp_path):
    stage = built(_arm_chain_world(), tmp_path)
    [root] = articulation_roots(stage)
    assert root.IsA(UsdPhysics.FixedJoint)


def test_the_first_joint_of_an_articulation_hangs_from_its_anchor(tmp_path):
    world = _arm_chain_world()
    stage = built(world, tmp_path)
    [anchor] = articulation_anchors(stage)
    first_joint = joint_of(stage, world.get_connection_by_name("upper_arm_joint"))
    assert first_joint.GetBody0Rel().GetTargets() == [anchor]


def test_an_articulations_anchor_stands_where_its_static_parent_is(tmp_path):
    world = _arm_chain_world()
    stage = built(world, tmp_path)
    [anchor] = articulation_anchors(stage)
    base = prim_of(stage, world.get_body_by_name("base"))
    assert world_transform(stage.GetPrimAtPath(anchor)) == world_transform(base)


def test_an_articulation_does_not_collide_with_itself(tmp_path):
    stage = built(_arm_chain_world(), tmp_path)
    [root] = articulation_roots(stage)
    assert root.GetAttribute(UsdPhysxAttribute.SELF_COLLISIONS).Get() is False


def test_an_articulation_collides_with_itself_when_the_builder_is_set_so(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "scene.usda"
    UsdBuilder(articulations_collide_with_themselves=True).build_world(
        world=_arm_chain_world(), file_path=str(file_path)
    )
    stage = Usd.Stage.Open(str(file_path))
    [root] = articulation_roots(stage)
    assert root.GetAttribute(UsdPhysxAttribute.SELF_COLLISIONS).Get() is True


def test_a_body_on_a_single_joint_is_an_articulation_of_its_own(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    anchors = articulation_anchors(stage)
    for connection in (hinge_world.hinge, hinge_world.slide):
        [body0] = joint_of(stage, connection).GetBody0Rel().GetTargets()
        assert body0 in anchors
    assert len(anchors) == 2


def test_an_articulations_top_body_does_not_collide_with_the_body_it_stands_on(
    tmp_path,
):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    arm = prim_of(stage, hinge_world.hinge.child)
    base = prim_of(stage, hinge_world.hinge.parent)
    filtered = UsdPhysics.FilteredPairsAPI(arm).GetFilteredPairsRel().GetTargets()
    assert filtered == [base.GetPath()]


def test_a_servoed_drive_with_its_base_is_one_articulation(tmp_path):
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    [anchor] = articulation_anchors(stage)
    first_joint = drive_joint_of(stage, driven.drive.x)
    assert first_joint.GetBody0Rel().GetTargets() == [anchor]


# %% joints that follow another


@dataclass
class FollowingHingesWorld:
    """
    A world with a hinge and two hinges following it through the one degree of freedom
    they share.
    """

    world: World
    """
    The world itself.
    """

    hinge: ScrewAxisConnection
    """
    The hinge named after the shared degree of freedom.
    """

    mirrored: ScrewAxisConnection
    """
    A hinge turning the other way.
    """

    geared: ScrewAxisConnection
    """
    A hinge turning half as far, and offset.
    """


def _following_hinges_world() -> FollowingHingesWorld:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        base = Body(name=PrefixedName("base"))
        base.collision = _box(base, Scale(0.4, 0.4, 0.1))
        world.add_connection(FixedConnection(parent=root, child=base))
        dof = DegreeOfFreedom(
            name=PrefixedName("hinge"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-1.0, upper_position=1.0
            ),
        )
        world.add_degree_of_freedom(dof)
        hinges = {}
        for index, (name, multiplier, offset) in enumerate(
            (("hinge", 1.0, 0.0), ("mirrored", -1.0, 0.0), ("geared", 0.5, 0.1))
        ):
            arm = Body(name=PrefixedName(f"{name}_arm"))
            arm.collision = _box(arm, Scale(0.2, 0.02, 0.02))
            hinges[name] = ScrewAxisConnection(
                name=PrefixedName(name),
                parent=base,
                child=arm,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.1 * (index + 1), reference_frame=base
                ),
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3.Z(reference_frame=arm)
                ),
                raw_dof=dof,
                multiplier=multiplier,
                offset=offset,
            )
            world.add_connection(hinges[name])
    return FollowingHingesWorld(
        world=world,
        hinge=hinges["hinge"],
        mirrored=hinges["mirrored"],
        geared=hinges["geared"],
    )


@dataclass
class InsetDoorWorld:
    """
    A world with a door inset in a cabinet: as the door turns open on the hinge at its
    edge, the shapeless frame the hinge is on slides out of the cabinet with it.
    """

    world: World
    """
    The world itself.
    """

    hinge: ScrewAxisConnection
    """
    The joint the door turns on, named after the degree of freedom it shares with the
    frame's joint.
    """

    frame_joint: ScrewAxisConnection
    """
    The joint the frame slides out of the cabinet along, by a fraction of the door's
    turn.
    """


def _inset_door_world() -> InsetDoorWorld:
    world = World()
    dynamics = JointDynamics(armature=0.0, dry_friction=1.0, damping=0.5)
    with world.modify_world():
        root = Body(name=PrefixedName("world"))
        world.add_body(root)
        cabinet = Body(name=PrefixedName("cabinet"))
        cabinet.collision = _box(cabinet, Scale(0.5, 0.5, 0.8))
        world.add_connection(
            FixedConnection(
                parent=root,
                child=cabinet,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=0.4, reference_frame=root
                ),
            )
        )
        opening = DegreeOfFreedom(
            name=PrefixedName("door_joint"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0, upper_position=math.pi / 2
            ),
        )
        world.add_degree_of_freedom(opening)
        frame = Body(name=PrefixedName("door_frame"))
        frame_joint = ScrewAxisConnection(
            name=PrefixedName("door_frame_joint"),
            parent=cabinet,
            child=frame,
            parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=0.262, y=-0.2, reference_frame=cabinet
            ),
            screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                axis=Vector3.X(reference_frame=frame)
            ),
            raw_dof=opening,
            multiplier=0.01,
            dynamics=dynamics,
        )
        world.add_connection(frame_joint)
        door = Body(name=PrefixedName("door"))
        door.collision = ShapeCollection(
            [
                Box(
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(
                        y=0.2, reference_frame=door
                    ),
                    scale=Scale(0.02, 0.4, 0.6),
                )
            ],
            reference_frame=door,
        )
        hinge = ScrewAxisConnection(
            name=PrefixedName("door_joint"),
            parent=frame,
            child=door,
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=-Vector3.Z(reference_frame=door)
            ),
            raw_dof=opening,
            dynamics=dynamics,
        )
        world.add_connection(hinge)
    return InsetDoorWorld(world=world, hinge=hinge, frame_joint=frame_joint)


def authored_api_schemas(prim: Usd.Prim) -> list[str]:
    """
    :return: The API schemas authored on the prim, including those of plugins usd-core
        does not have, such as PhysX's.
    """
    list_op = prim.GetMetadata("apiSchemas")
    return [] if list_op is None else list(list_op.GetAddedOrExplicitItems())


def mimicking(joint: UsdPhysics.Joint):
    """
    :return: The PhysX mimic relationship authored on the joint's turning degree of
        freedom.
    """
    prim = joint.GetPrim()
    axis = UsdPhysics.Tokens.rotX
    return (
        prim.GetRelationship(
            UsdMimicJointProperty.REFERENCE_JOINT.on(axis=axis)
        ).GetTargets(),
        prim.GetAttribute(UsdMimicJointProperty.GEARING.on(axis=axis)).Get(),
        prim.GetAttribute(UsdMimicJointProperty.OFFSET.on(axis=axis)).Get(),
    )


def test_a_joint_following_another_mimics_it(tmp_path):
    following = _following_hinges_world()
    stage = built(following.world, tmp_path)
    joint = joint_of(stage, following.mirrored)
    assert f"{UsdPhysxSchema.MIMIC_JOINT}:{UsdPhysics.Tokens.rotX}" in (
        authored_api_schemas(joint.GetPrim())
    )
    references, _, _ = mimicking(joint)
    assert references == [joint_of(stage, following.hinge).GetPath()]


def test_the_joint_named_after_the_shared_degree_of_freedom_mimics_nothing(tmp_path):
    following = _following_hinges_world()
    stage = built(following.world, tmp_path)
    assert f"{UsdPhysxSchema.MIMIC_JOINT}:{UsdPhysics.Tokens.rotX}" not in (
        authored_api_schemas(joint_of(stage, following.hinge).GetPrim())
    )


@pytest.mark.parametrize("name", ["mirrored", "geared"])
def test_a_mimicking_joint_turns_by_its_multiplier_and_offset(tmp_path, name):
    following = _following_hinges_world()
    stage = built(following.world, tmp_path)
    follower = getattr(following, name)
    _, gearing, offset = mimicking(joint_of(stage, follower))
    reference = 0.4
    position = -gearing * reference - math.radians(offset)
    assert position == pytest.approx(
        follower.multiplier * reference + follower.offset, abs=1e-6
    )


@pytest.mark.parametrize("name", ["mirrored", "geared"])
def test_a_mimicking_joint_states_the_position_its_own_connection_has(
    tmp_path: Path, name: str
) -> None:
    following = _following_hinges_world()
    with following.world.modify_world():
        following.world.state[following.hinge.raw_dof.id].position = 0.4
    following.world.notify_state_change()
    stage = built(following.world, tmp_path)
    follower = getattr(following, name)
    stated = stated_position(joint_of(stage, follower), UsdPhysics.Tokens.angular)
    assert math.radians(stated) == pytest.approx(float(follower.position), abs=1e-6)


def test_a_sliding_joint_following_a_turning_one_slides_by_its_multiplier_per_radian(
    tmp_path,
):
    inset_door = _inset_door_world()
    stage = built(inset_door.world, tmp_path)
    frame_joint = inset_door.frame_joint
    _, gearing, offset = mimicking(joint_of(stage, frame_joint))
    reference = 0.4
    position = -gearing * math.degrees(reference) - offset
    assert position == pytest.approx(
        frame_joint.multiplier * reference + frame_joint.offset, abs=1e-6
    )


# %% joint friction


def _hinge_world_with_dynamics() -> HingeWorld:
    hinge_world = _hinge_world()
    with hinge_world.world.modify_world():
        hinge_world.hinge.dynamics = JointDynamics(
            armature=0.05, dry_friction=1.0, damping=0.5
        )
    return hinge_world


def joint_axis_value(joint: UsdPhysics.Joint, instance: str, prop) -> float:
    return joint.GetPrim().GetAttribute(prop.on(instance=instance)).Get()


def test_a_joints_dry_friction_resists_it_as_physx_friction_effort(tmp_path):
    hinge_world = _hinge_world_with_dynamics()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    dry_friction = hinge_world.hinge.dynamics.dry_friction
    for prop in (
        UsdJointAxisProperty.STATIC_FRICTION_EFFORT,
        UsdJointAxisProperty.DYNAMIC_FRICTION_EFFORT,
    ):
        assert joint_axis_value(
            joint, UsdPhysics.Tokens.angular, prop
        ) == pytest.approx(dry_friction)


def test_a_turning_joints_damping_is_viscous_friction_per_degree(tmp_path):
    hinge_world = _hinge_world_with_dynamics()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    viscous = joint_axis_value(
        joint,
        UsdPhysics.Tokens.angular,
        UsdJointAxisProperty.VISCOUS_FRICTION_COEFFICIENT,
    )
    assert viscous == pytest.approx(hinge_world.hinge.dynamics.damping * math.pi / 180)


def test_a_joints_armature_carries_over(tmp_path):
    hinge_world = _hinge_world_with_dynamics()
    stage = built(hinge_world.world, tmp_path)
    joint = joint_of(stage, hinge_world.hinge)
    armature = joint_axis_value(
        joint, UsdPhysics.Tokens.angular, UsdJointAxisProperty.ARMATURE
    )
    assert armature == pytest.approx(hinge_world.hinge.dynamics.armature)


def test_a_joint_without_dynamics_gets_no_physx_joint_axis(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    schemas = authored_api_schemas(joint_of(stage, hinge_world.hinge).GetPrim())
    assert not any(schema.startswith(UsdPhysxSchema.JOINT_AXIS) for schema in schemas)


def test_a_single_joint_with_friction_is_an_articulation(tmp_path):
    hinge_world = _hinge_world_with_dynamics()
    stage = built(hinge_world.world, tmp_path)
    [body0] = joint_of(stage, hinge_world.hinge).GetBody0Rel().GetTargets()
    assert body0 in articulation_anchors(stage)


# %% contact categories


def _furniture_world() -> World:
    """
    :return: A world whose two cabinets are in a contact category of their own that does
        not collide with itself, next to a free box in the default category.
    """
    hinge_world = _hinge_world()
    world = hinge_world.world
    with world.modify_world():
        for name in ("cabinet", "drawer"):
            body = Body(name=PrefixedName(name))
            body.collision = _box(body, Scale(0.3, 0.3, 0.3))
            for shape in body.collision:
                shape.add_simulator_property(
                    MujocoGeom(
                        contact_type=ContactCategories(2),
                        contact_affinity=ContactCategories.DEFAULT,
                    )
                )
            world.add_connection(FixedConnection(parent=world.root, child=body))
    return world


def collision_groups(stage: Usd.Stage) -> list:
    return [
        UsdPhysics.CollisionGroup(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.CollisionGroup)
    ]


def group_of(stage: Usd.Stage, body: Body) -> UsdPhysics.CollisionGroup:
    [shape] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, body))
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    [group] = [
        group
        for group in collision_groups(stage)
        if shape.GetPath()
        in group.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
    ]
    return group


def test_shapes_of_a_category_that_does_not_accept_itself_do_not_collide(tmp_path):
    world = _furniture_world()
    stage = built(world, tmp_path)
    cabinet = group_of(stage, world.get_body_by_name("cabinet"))
    drawer = group_of(stage, world.get_body_by_name("drawer"))
    assert cabinet.GetPath() == drawer.GetPath()
    assert cabinet.GetPath() in cabinet.GetFilteredGroupsRel().GetTargets()


def test_shapes_of_their_own_category_still_collide_with_default_shapes(tmp_path):
    world = _furniture_world()
    stage = built(world, tmp_path)
    cabinet = group_of(stage, world.get_body_by_name("cabinet"))
    free_box = group_of(stage, world.get_body_by_name("free.box"))
    assert free_box.GetPath() not in cabinet.GetFilteredGroupsRel().GetTargets()
    assert cabinet.GetPath() not in free_box.GetFilteredGroupsRel().GetTargets()


def test_a_world_of_default_shapes_needs_no_collision_groups(tmp_path):
    stage = built(_hinge_world().world, tmp_path)
    assert collision_groups(stage) == []


# %% friction


def state_friction(body: Body, sliding_friction: float) -> None:
    """
    Have every collision shape of the body state the sliding friction of its surface.
    """
    ContactParameters.create_for_surface(sliding_friction=sliding_friction).apply_to(
        [body]
    )


def friction_material_of(stage: Usd.Stage, body: Body) -> UsdShade.Material:
    """
    :return: The material stating the friction of the body's one collision shape,
        invalid when the shape is bound to none.
    """
    [shape] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, body))
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    return UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
        UsdMaterialPurpose.PHYSICS
    )[0]


def test_a_shape_stating_its_friction_rests_and_slides_with_that_friction(tmp_path):
    hinge_world = _hinge_world()
    state_friction(hinge_world.free_box, 0.8)
    stage = built(hinge_world.world, tmp_path)
    material = UsdPhysics.MaterialAPI(
        friction_material_of(stage, hinge_world.free_box).GetPrim()
    )
    assert material.GetStaticFrictionAttr().Get() == pytest.approx(0.8)
    assert material.GetDynamicFrictionAttr().Get() == pytest.approx(0.8)


def test_of_two_touching_shapes_the_larger_friction_counts(tmp_path):
    hinge_world = _hinge_world()
    state_friction(hinge_world.free_box, 0.8)
    stage = built(hinge_world.world, tmp_path)
    material = friction_material_of(stage, hinge_world.free_box).GetPrim()
    assert UsdPhysxSchema.MATERIAL in authored_api_schemas(material)
    assert (
        material.GetAttribute(UsdPhysxAttribute.FRICTION_COMBINE_MODE).Get()
        == UsdPhysxFrictionCombineMode.LARGER_OF_THE_TWO
    )


def test_shapes_stating_the_same_friction_share_one_material(tmp_path):
    hinge_world = _hinge_world()
    state_friction(hinge_world.free_box, 0.8)
    state_friction(hinge_world.base, 0.8)
    stage = built(hinge_world.world, tmp_path)
    friction_materials = [
        prim.GetPath()
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.MaterialAPI)
    ]
    assert friction_materials == [
        friction_material_of(stage, hinge_world.base).GetPath()
    ]
    assert friction_materials == [
        friction_material_of(stage, hinge_world.free_box).GetPath()
    ]


def test_shapes_stating_different_frictions_have_a_material_each(tmp_path):
    hinge_world = _hinge_world()
    state_friction(hinge_world.free_box, 0.8)
    state_friction(hinge_world.base, 0.3)
    stage = built(hinge_world.world, tmp_path)
    base = UsdPhysics.MaterialAPI(
        friction_material_of(stage, hinge_world.base).GetPrim()
    )
    free_box = UsdPhysics.MaterialAPI(
        friction_material_of(stage, hinge_world.free_box).GetPrim()
    )
    assert base.GetStaticFrictionAttr().Get() == pytest.approx(0.3)
    assert free_box.GetStaticFrictionAttr().Get() == pytest.approx(0.8)


def test_a_shape_stating_no_friction_is_left_to_the_simulators_default(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    material = friction_material_of(stage, hinge_world.free_box)
    assert material.GetPrim().IsValid() is False


def collision_prim_of(stage: Usd.Stage, body: Body) -> Usd.Prim:
    """
    :return: The prim of the body's one collision shape.
    """
    [shape] = [
        prim
        for prim in Usd.PrimRange(prim_of(stage, body))
        if prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    return shape


def test_a_shape_resists_turning_on_a_patch_of_its_torsional_per_sliding_friction(
    tmp_path,
):
    hinge_world = _hinge_world()
    friction = ContactFriction(sliding=0.8, torsional=0.04)
    ContactParameters(friction=friction).apply_to([hinge_world.free_box])
    stage = built(hinge_world.world, tmp_path)
    shape = collision_prim_of(stage, hinge_world.free_box)
    assert UsdPhysxSchema.COLLISION in authored_api_schemas(shape)
    assert shape.GetAttribute(
        UsdPhysxAttribute.MINIMUM_TORSIONAL_PATCH_RADIUS
    ).Get() == pytest.approx(friction.torsional / friction.sliding)


def test_a_shape_stating_no_torsional_friction_gets_no_torsional_patch(tmp_path):
    hinge_world = _hinge_world()
    ContactParameters(friction=ContactFriction(sliding=0.8, torsional=0.0)).apply_to(
        [hinge_world.free_box]
    )
    stage = built(hinge_world.world, tmp_path)
    shape = collision_prim_of(stage, hinge_world.free_box)
    assert (
        shape.GetAttribute(UsdPhysxAttribute.MINIMUM_TORSIONAL_PATCH_RADIUS).IsValid()
        is False
    )


def test_a_shape_stating_no_friction_gets_no_torsional_patch(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    shape = collision_prim_of(stage, hinge_world.free_box)
    assert (
        shape.GetAttribute(UsdPhysxAttribute.MINIMUM_TORSIONAL_PATCH_RADIUS).IsValid()
        is False
    )


# %% bodies with nothing to weigh


def test_a_moving_body_without_shapes_or_inertial_gets_the_minimum_mass(tmp_path):
    hinge_world = _hinge_world()
    world = hinge_world.world
    with world.modify_world():
        frame = Body(name=PrefixedName("camera_frame"))
        world.add_connection(
            FixedConnection(parent=hinge_world.hinge.child, child=frame)
        )
    stage = built(world, tmp_path)
    mass = UsdPhysics.MassAPI(prim_of(stage, frame))
    builder = UsdBuilder()
    assert mass.GetMassAttr().Get() == pytest.approx(builder.minimum_mass)
    assert list(mass.GetDiagonalInertiaAttr().Get()) == pytest.approx(
        [builder.minimum_inertia] * 3
    )


def test_a_moving_body_with_shapes_keeps_the_mass_physx_derives_from_them(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    assert not prim_of(stage, hinge_world.hinge.child).HasAPI(UsdPhysics.MassAPI)


# %% weight the simulation carries


def test_a_body_whose_weight_is_carried_accelerates_up_by_that_part_of_gravity(
    tmp_path,
):
    hinge_world = _hinge_world()
    compensation = GravityCompensation(fraction=0.5)
    hinge_world.hinge.child.add_simulator_property(compensation)
    stage = built(hinge_world.world, tmp_path)
    prim = prim_of(stage, hinge_world.hinge.child)
    assert UsdPhysxSchema.FORCE.value in authored_api_schemas(prim)
    assert tuple(prim.GetAttribute(UsdPhysxAttribute.FORCE).Get()) == pytest.approx(
        (0.0, 0.0, compensation.fraction * UsdBuilder().gravity)
    )
    assert (
        prim.GetAttribute(UsdPhysxAttribute.FORCE_MODE).Get()
        == UsdPhysxForceMode.ACCELERATION
    )
    assert prim.GetAttribute(UsdPhysxAttribute.FORCE_IN_WORLD_FRAME).Get()


def test_a_body_carrying_its_own_weight_gets_no_force(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    prim = prim_of(stage, hinge_world.hinge.child)
    assert UsdPhysxSchema.FORCE.value not in authored_api_schemas(prim)


# %% what each prim stands for in the world


def test_every_body_prim_carries_its_bodys_id(tmp_path):
    hinge_world = _hinge_world()
    stage = built(hinge_world.world, tmp_path)
    prim = prim_of(stage, hinge_world.free_box)
    assert prim.GetCustomDataByKey(UsdCustomDataKey.ID) == str(hinge_world.free_box.id)


def test_a_joint_named_after_its_degree_of_freedom_measures_it(tmp_path):
    following = _following_hinges_world()
    stage = built(following.world, tmp_path)
    prim = joint_of(stage, following.hinge).GetPrim()
    dof_id = str(following.hinge.raw_dof.id)
    assert (
        prim.GetCustomDataByKey(UsdCustomDataKey.MEASURED_DEGREE_OF_FREEDOM) == dof_id
    )
    assert (
        prim.GetCustomDataByKey(UsdCustomDataKey.COMMANDED_DEGREE_OF_FREEDOM) == dof_id
    )


def test_a_joint_following_another_measures_nothing(tmp_path):
    following = _following_hinges_world()
    stage = built(following.world, tmp_path)
    prim = joint_of(stage, following.mirrored).GetPrim()
    assert prim.GetCustomDataByKey(UsdCustomDataKey.MEASURED_DEGREE_OF_FREEDOM) is None


def test_a_drives_joint_measures_its_axis_and_is_commanded_through_its_velocity(
    tmp_path,
):
    driven = _driven_base_world()
    stage = built(driven.world, tmp_path)
    prim = drive_joint_of(stage, driven.drive.x).GetPrim()
    assert prim.GetCustomDataByKey(UsdCustomDataKey.MEASURED_DEGREE_OF_FREEDOM) == str(
        driven.drive.x.id
    )
    assert prim.GetCustomDataByKey(UsdCustomDataKey.COMMANDED_DEGREE_OF_FREEDOM) == str(
        driven.drive.x_velocity.id
    )


# %% the world's lights and cameras


def children_of_type(stage: Usd.Stage, body: Body, schema: type) -> list:
    """
    :return: The prims under the body's prim that are of the schema's type.
    """
    return [
        schema(child)
        for child in prim_of(stage, body).GetChildren()
        if child.IsA(schema)
    ]


def test_a_directional_light_shines_along_its_direction_as_a_distant_light(tmp_path):
    hinge_world = _hinge_world()
    root = hinge_world.world.root
    light = MujocoLight(
        name="sun",
        body=root,
        directional=True,
        direction=[0.0, 0.6, -0.8],
        diffuse=[0.8, 0.8, 0.8],
    )
    root.add_simulator_property(light)
    stage = built(hinge_world.world, tmp_path)
    [sun] = children_of_type(stage, root, UsdLux.DistantLight)
    shining = world_transform(sun.GetPrim()).TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
    assert list(shining.GetNormalized()) == pytest.approx(light.direction, abs=1e-6)
    assert sun.GetIntensityAttr().Get() == pytest.approx(
        UsdBuilder().directional_light_intensity * max(light.diffuse)
    )


def test_a_light_that_is_not_directional_is_a_spot_light_at_its_position(tmp_path):
    hinge_world = _hinge_world()
    root = hinge_world.world.root
    light = MujocoLight(
        name="lamp",
        body=root,
        directional=False,
        position=[0.2, 0.0, 2.0],
        direction=[0.0, 0.0, -1.0],
        diffuse=[0.4, 0.4, 0.4],
        cutoff=30.0,
    )
    root.add_simulator_property(light)
    stage = built(hinge_world.world, tmp_path)
    [lamp] = children_of_type(stage, root, UsdLux.SphereLight)
    assert list(world_transform(lamp.GetPrim()).ExtractTranslation()) == pytest.approx(
        light.position
    )
    assert UsdLux.ShapingAPI(lamp.GetPrim()).GetShapingConeAngleAttr().Get() == (
        pytest.approx(light.cutoff)
    )
    assert lamp.GetIntensityAttr().Get() == pytest.approx(
        UsdBuilder().spot_light_intensity * max(light.diffuse)
    )


@pytest.mark.parametrize("cast_shadow", [True, False])
def test_a_light_casts_shadows_as_the_world_says(tmp_path, cast_shadow):
    hinge_world = _hinge_world()
    root = hinge_world.world.root
    root.add_simulator_property(
        MujocoLight(name="sun", body=root, directional=True, cast_shadow=cast_shadow)
    )
    stage = built(hinge_world.world, tmp_path)
    [sun] = children_of_type(stage, root, UsdLux.DistantLight)
    assert UsdLux.ShadowAPI(sun.GetPrim()).GetShadowEnableAttr().Get() is cast_shadow


def test_a_camera_looks_from_its_place_on_its_body_with_its_field_of_view(tmp_path):
    hinge_world = _hinge_world()
    arm = hinge_world.hinge.child
    camera = MujocoCamera(name="eye", body=arm, position=[0.1, 0.0, 0.2], fovy=60.0)
    arm.add_simulator_property(camera)
    stage = built(hinge_world.world, tmp_path)
    [eye] = children_of_type(stage, arm, UsdGeom.Camera)
    local = UsdGeom.Xformable(eye).GetLocalTransformation()
    vertical_field_of_view = 2 * math.degrees(
        math.atan(
            eye.GetVerticalApertureAttr().Get() / (2 * eye.GetFocalLengthAttr().Get())
        )
    )
    assert list(local.ExtractTranslation()) == pytest.approx(camera.position)
    assert vertical_field_of_view == pytest.approx(camera.fovy)
    assert eye.GetClippingRangeAttr().Get()[0] == pytest.approx(
        UsdBuilder().camera_near_clip
    )


def test_a_light_that_follows_its_body_other_than_fixed_to_it_is_refused(tmp_path):
    hinge_world = _hinge_world()
    root = hinge_world.world.root
    root.add_simulator_property(
        MujocoLight(
            name="tracking", body=root, mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK
        )
    )
    with pytest.raises(UnsupportedFollowingModeError):
        built(hinge_world.world, tmp_path)


# %% how shapes look
def _block(visual: ColorVisuals | TextureVisuals) -> trimesh.Trimesh:
    """
    :return: A block of eight corners that looks as the visual says.
    """
    block = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    block.visual = visual
    return block


def _texture_image() -> Image.Image:
    """
    :return: An image of four by four pixels, no two alike.
    """
    pixels = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5
    return Image.fromarray(pixels, mode="RGB")


def _textured() -> TextureVisuals:
    """
    :return: A texture laid over the eight corners of a block.
    """
    corner_coordinates = np.linspace(0.05, 0.95, 16).reshape(8, 2)
    return TextureVisuals(uv=corner_coordinates, image=_texture_image())


def drawn_as(body: Body, block: trimesh.Trimesh) -> Mesh:
    """
    :return: The mesh the body is now drawn as, made of the block.
    """
    mesh = Mesh.from_trimesh(
        mesh=block, origin=HomogeneousTransformationMatrix(reference_frame=body)
    )
    with body._world.modify_world():
        body.visual = ShapeCollection([mesh], reference_frame=body)
    return mesh


def drawn_mesh_of(stage: Usd.Stage, body: Body) -> UsdGeom.Mesh:
    """
    :return: The one mesh prim the body is drawn as.
    """
    [mesh] = children_of_type(stage, body, UsdGeom.Mesh)
    return mesh


def bound_material(mesh: UsdGeom.Mesh) -> UsdShade.Material:
    """
    :return: The material the mesh prim is bound to, invalid when it is bound to none.
    """
    return UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]


def test_a_box_is_drawn_in_its_color(tmp_path):
    hinge_world = _hinge_world()
    [box] = hinge_world.free_box.collision.shapes
    box.color = Color.from_rgba(red=0.2, green=0.4, blue=0.6)
    stage = built(hinge_world.world, tmp_path)
    [cube] = children_of_type(stage, hinge_world.free_box, UsdGeom.Cube)
    color = cube.GetDisplayColorPrimvar()
    assert color.GetInterpolation() == UsdGeom.Tokens.constant
    assert np.array(color.Get()) == pytest.approx(np.array([[0.2, 0.4, 0.6]]))


def test_a_mesh_coloured_at_its_vertices_is_drawn_with_those_colours(tmp_path):
    hinge_world = _hinge_world()
    corner_colours = np.arange(32, dtype=np.uint8).reshape(8, 4) * 7
    corner_colours[:, 3] = 255
    mesh = drawn_as(
        hinge_world.free_box, _block(ColorVisuals(vertex_colors=corner_colours))
    )
    stage = built(hinge_world.world, tmp_path)
    color = drawn_mesh_of(stage, hinge_world.free_box).GetDisplayColorPrimvar()
    assert color.GetInterpolation() == UsdGeom.Tokens.vertex
    assert np.array(color.Get()) == pytest.approx(
        mesh.mesh.visual.vertex_colors[:, :3] / 255
    )


def test_a_textured_mesh_carries_where_each_vertex_lies_on_its_texture(tmp_path):
    hinge_world = _hinge_world()
    mesh = drawn_as(hinge_world.free_box, _block(_textured()))
    stage = built(hinge_world.world, tmp_path)
    drawn = drawn_mesh_of(stage, hinge_world.free_box)
    coordinates = UsdGeom.PrimvarsAPI(drawn.GetPrim()).GetPrimvar("st")
    assert coordinates.GetInterpolation() == UsdGeom.Tokens.vertex
    assert np.array(coordinates.Get()) == pytest.approx(mesh.mesh.visual.uv)


def test_a_textured_mesh_is_painted_with_its_image(tmp_path):
    hinge_world = _hinge_world()
    mesh = drawn_as(hinge_world.free_box, _block(_textured()))
    stage = built(hinge_world.world, tmp_path)
    material = bound_material(drawn_mesh_of(stage, hinge_world.free_box))
    surface = material.ComputeSurfaceSource()[0]
    [painted_by] = surface.GetInput("diffuseColor").GetConnectedSources()[0]
    image_file = painted_by.source.GetInput("file").Get().resolvedPath
    assert np.array(Image.open(image_file).convert("RGB")).tolist() == (
        np.array(mesh.mesh.visual.material.baseColorTexture.convert("RGB")).tolist()
    )


def test_a_painted_mesh_is_as_rough_and_as_metallic_as_its_material_states(tmp_path):
    hinge_world = _hinge_world()
    corner_coordinates = np.linspace(0.05, 0.95, 16).reshape(8, 2)
    mesh = drawn_as(
        hinge_world.free_box,
        _block(
            TextureVisuals(
                uv=corner_coordinates,
                material=PBRMaterial(
                    baseColorTexture=_texture_image(),
                    roughnessFactor=0.25,
                    metallicFactor=0.75,
                ),
            )
        ),
    )
    stage = built(hinge_world.world, tmp_path)
    material = bound_material(drawn_mesh_of(stage, hinge_world.free_box))
    surface = material.ComputeSurfaceSource()[0]
    stated = mesh.mesh.visual.material
    assert (
        surface.GetInput("roughness").Get(),
        surface.GetInput("metallic").Get(),
    ) == pytest.approx((stated.roughnessFactor, stated.metallicFactor))


def test_meshes_painted_with_the_same_image_share_one_material(tmp_path):
    hinge_world = _hinge_world()
    for body in (hinge_world.free_box, hinge_world.base):
        drawn_as(body, _block(_textured()))
    stage = built(hinge_world.world, tmp_path)
    materials = [
        bound_material(drawn_mesh_of(stage, body)).GetPath()
        for body in (hinge_world.free_box, hinge_world.base)
    ]
    assert materials[0] == materials[1]
    assert bound_material(drawn_mesh_of(stage, hinge_world.base))


def test_a_mesh_whose_material_has_no_image_is_drawn_in_the_materials_colour(tmp_path):
    hinge_world = _hinge_world()
    corner_coordinates = np.linspace(0.05, 0.95, 16).reshape(8, 2)
    mesh = drawn_as(
        hinge_world.free_box,
        _block(
            TextureVisuals(
                uv=corner_coordinates,
                material=SimpleMaterial(diffuse=[200, 30, 30, 255]),
            )
        ),
    )
    stage = built(hinge_world.world, tmp_path)
    drawn = drawn_mesh_of(stage, hinge_world.free_box)
    color = drawn.GetDisplayColorPrimvar()
    assert color.GetInterpolation() == UsdGeom.Tokens.constant
    assert np.array(color.Get()) == pytest.approx(
        mesh.mesh.visual.material.main_color[None, :3] / 255
    )
    assert not bound_material(drawn)


def test_a_mesh_that_is_not_drawn_is_painted_with_no_image(tmp_path):
    hinge_world = _hinge_world()
    free_box = hinge_world.free_box
    shown = free_box.collision
    textured = Mesh.from_trimesh(
        mesh=_block(_textured()),
        origin=HomogeneousTransformationMatrix(reference_frame=free_box),
    )
    with hinge_world.world.modify_world():
        free_box.visual = shown
        free_box.collision = ShapeCollection([textured], reference_frame=free_box)
    stage = built(hinge_world.world, tmp_path)
    assert not bound_material(drawn_mesh_of(stage, free_box))


# %% a written stage put in the world's state
def state_of_the_stage(file_path: Path) -> tuple[list[str], list[float]]:
    """
    :return: What the file of a stage says of the state of its world, read from the
        file itself: the names of the values and the values, which are where each prim
        is, the frame each joint has on the body it hangs from, where each joint is
        stated to be, and where each drive aims.
    """
    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(file_path)))
    transforms = UsdGeom.XformCache()
    names: list[str] = []
    values: list[float] = []

    def note(name: str, stated: list[float]) -> None:
        names.extend(f"{name}[{index}]" for index in range(len(stated)))
        values.extend(float(value) for value in stated)

    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if prim.IsA(UsdGeom.Xformable):
            placed = Gf.Transform(transforms.GetLocalToWorldTransform(prim))
            note(f"{path} place", list(placed.GetTranslation()))
            note(f"{path} turned", list(placed.GetRotation().GetQuat().GetImaginary()))
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        note(f"{path} frame place", list(joint.GetLocalPos0Attr().Get()))
        note(
            f"{path} frame turned",
            list(joint.GetLocalRot0Attr().Get().GetImaginary()),
        )
        for axis in (UsdPhysics.Tokens.angular, UsdPhysics.Tokens.linear):
            target = UsdPhysics.DriveAPI(prim, axis).GetTargetPositionAttr().Get()
            if target is not None:
                note(f"{path} {axis} target", [target])
            stated = prim.GetAttribute(UsdJointStateProperty.POSITION.on(instance=axis))
            if stated.IsValid():
                note(f"{path} {axis} stated", [stated.Get()])
    return names, values


def written_anew(world: World, tmp_path: Path) -> Path:
    """
    :return: The file of a stage written from the world as it is now.
    """
    file_path = tmp_path / "written_anew.usda"
    UsdBuilder().build_world(world=world, file_path=str(file_path))
    return file_path


def test_a_stage_put_in_the_worlds_state_says_what_one_written_anew_says(tmp_path):
    hinge_world = _hinge_world()
    world = hinge_world.world
    file_path = tmp_path / "scene.usda"
    builder = UsdBuilder()
    builder.build_world(world=world, file_path=str(file_path))

    with world.modify_world():
        world.state[hinge_world.hinge.raw_dof.id].position = 0.4
        world.state[hinge_world.slide.raw_dof.id].position = 0.05
    hinge_world.free_box.parent_connection.origin = (
        HomogeneousTransformationMatrix.from_xyz_rpy(
            x=0.3, z=0.6, yaw=0.5, reference_frame=world.root
        )
    )
    world.notify_state_change()
    builder.put_stage_in_world_state()

    names, values = state_of_the_stage(file_path)
    names_anew, values_anew = state_of_the_stage(written_anew(world, tmp_path))
    assert names == names_anew
    assert values == pytest.approx(values_anew, abs=1e-6)


def test_a_driven_base_moved_in_the_world_is_moved_on_the_stage_put_in_its_state(
    tmp_path,
):
    driven = _driven_base_world()
    world = driven.world
    file_path = tmp_path / "scene.usda"
    builder = UsdBuilder()
    builder.build_world(world=world, file_path=str(file_path))

    with world.modify_world():
        world.state[driven.drive.x.id].position = -0.7
        world.state[driven.drive.y.id].position = 0.4
        world.state[driven.drive.yaw.id].position = -1.1
    world.notify_state_change()
    builder.put_stage_in_world_state()

    names, values = state_of_the_stage(file_path)
    names_anew, values_anew = state_of_the_stage(written_anew(world, tmp_path))
    assert names == names_anew
    assert values == pytest.approx(values_anew, abs=1e-6)


def test_a_world_is_written_again_into_the_file_of_a_stage_still_open(tmp_path):
    hinge_world = _hinge_world()
    world = hinge_world.world
    file_path = tmp_path / "scene.usda"
    first_builder = UsdBuilder()
    first_builder.build_world(world=world, file_path=str(file_path))
    crate = Body(name=PrefixedName("crate"))
    with world.modify_world():
        world.add_connection(FixedConnection(parent=hinge_world.base, child=crate))

    UsdBuilder().build_world(world=world, file_path=str(file_path))

    stage = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(str(file_path)))
    assert prim_of(stage, crate).IsValid()
