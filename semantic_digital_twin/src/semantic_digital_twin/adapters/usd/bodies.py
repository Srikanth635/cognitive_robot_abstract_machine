"""
Writing a world's bodies onto a stage: where each is, what it weighs, and the shapes it is
drawn and collides with.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from dataclasses import dataclass

import numpy as np
from krrood.patterns.classproperty import classproperty
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from typing_extensions import Any

from semantic_digital_twin.adapters.multi_sim import (
    BodyConverter,
    BoxConverter,
    CylinderConverter,
    MeshConverter,
    ShapeConverter,
    SphereConverter,
)
from semantic_digital_twin.adapters.usd.contacts import (
    ContactGroupWriter,
    FrictionWriter,
)
from semantic_digital_twin.adapters.usd.parser import USDGeomPrimType
from semantic_digital_twin.adapters.usd.surfaces import SurfaceWriter
from semantic_digital_twin.adapters.usd.stage import (
    UsdCustomDataKey,
    UsdElementName,
    UsdMeshCollision,
    UsdPhysxAttribute,
    UsdPhysxForceMode,
    UsdPhysxSchema,
    WorldStage,
)
from semantic_digital_twin.world_description.geometry import Mesh, Shape
from semantic_digital_twin.world_description.world_entity import (
    Body,
    GravityCompensation,
    Region,
)

# %% converters


@dataclass(kw_only=True)
class UsdBodyConverter(BodyConverter):
    """
    Converts a body to its mass properties, as USD's mass API states them.
    """

    def _post_convert(
        self, *, entity: Body, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        return entity_props


@dataclass(kw_only=True)
class UsdShapeConverter(ShapeConverter, ABC):
    """
    Converts a shape to its pose on its body, its color, and the kind of USD geometry
    prim that draws it.
    """

    @classproperty
    @abstractmethod
    def prim_type(cls) -> USDGeomPrimType:
        """
        :return: The kind of USD geometry prim a shape of this kind becomes.
        """

    prim_type_str: str = "prim_type"
    """
    The key for the kind of geometry prim in the output dictionary.
    """

    def _post_convert(
        self, *, entity: Shape, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props[self.prim_type_str] = self.prim_type
        return entity_props


@dataclass(kw_only=True)
class UsdBoxConverter(UsdShapeConverter, BoxConverter):
    """
    Converts a box to the properties of the cube prim that draws it.
    """

    @classproperty
    def prim_type(cls) -> USDGeomPrimType:
        return USDGeomPrimType.CUBE


@dataclass(kw_only=True)
class UsdSphereConverter(UsdShapeConverter, SphereConverter):
    """
    Converts a sphere to the properties of the sphere prim that draws it.
    """

    @classproperty
    def prim_type(cls) -> USDGeomPrimType:
        return USDGeomPrimType.SPHERE


@dataclass(kw_only=True)
class UsdCylinderConverter(UsdShapeConverter, CylinderConverter):
    """
    Converts a cylinder to the properties of the cylinder prim that draws it.
    """

    @classproperty
    def prim_type(cls) -> USDGeomPrimType:
        return USDGeomPrimType.CYLINDER


@dataclass(kw_only=True)
class UsdMeshConverter(UsdShapeConverter, MeshConverter):
    """
    Converts a mesh to the properties of the mesh prim that draws it.
    """

    @classproperty
    def prim_type(cls) -> USDGeomPrimType:
        return USDGeomPrimType.MESH


# %% settings


@dataclass(kw_only=True)
class BodySettings:
    """
    How bodies are weighed and how their meshes collide on the stage.
    """

    moving_mesh_collision: UsdMeshCollision = UsdMeshCollision.CONVEX_HULL
    """
    How the mesh of a moving body collides; the mesh of a body that does not move
    collides as it is.
    """

    minimum_mass: float = 1e-3
    """
    The mass, in kilograms, of a moving body that has neither shapes nor an inertial, so
    that PhysX can move it.
    """

    minimum_inertia: float = 1e-6
    """
    The moment of inertia, in kilogram square metres, of such a body about each of its
    axes.
    """

    gravity: float = 9.81
    """
    The acceleration, in metres per square second, with which gravity pulls every body
    down.
    """


# %% the writer


@dataclass(kw_only=True)
class BodyWriter:
    """
    Writes each body as a prim placed where the world has it, moving under physics if
    anything between it and the world's root can move and a static collider otherwise,
    with the shapes it is drawn and collides with.
    """

    world_stage: WorldStage
    """
    The stage being written.
    """

    settings: BodySettings
    """
    How bodies are weighed.
    """

    contact_groups: ContactGroupWriter
    """
    What keeps the collision shapes of categories that do not collide apart.
    """

    surfaces: SurfaceWriter
    """
    What writes how the shapes look.
    """

    friction: FrictionWriter
    """
    What writes the friction the collision shapes state.
    """

    def build_body(self, *, body: Body) -> None:
        """
        Write a body's prim where the world has it, and, for a moving body, its rigid
        body, mass and the part of its weight it carries.

        :param body: The body to write.
        """
        prim = self.world_stage.define_body_prim(
            name=body.name.name, pose=self.world_stage.world_pose(body=body)
        )
        prim.SetCustomDataByKey(UsdCustomDataKey.ID.value, str(body.id))
        self.world_stage.body_paths[body] = prim.GetPath()
        if body.parent_connection is None:
            return
        body_props = UsdBodyConverter.convert(body)
        self.world_stage.reference_origins[body] = self.world_stage.pose_matrix(
            position=body_props[UsdBodyConverter.pos_str],
            quaternion=body_props[UsdBodyConverter.quat_str],
        )
        if not self.world_stage.moves(body=body):
            return
        UsdPhysics.RigidBodyAPI.Apply(prim)
        self._carry_weight(body=body, prim=prim)
        if UsdBodyConverter.mass_str not in body_props:
            if not body.collision.shapes:
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr(self.settings.minimum_mass)
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(self.settings.minimum_inertia))
            return
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(body_props[UsdBodyConverter.mass_str]))
        mass.CreateCenterOfMassAttr(
            Gf.Vec3f(*map(float, body_props[UsdBodyConverter.inertia_pos_str]))
        )
        mass.CreateDiagonalInertiaAttr(
            Gf.Vec3f(*map(float, body_props[UsdBodyConverter.diagonal_inertia_str]))
        )
        w, x, y, z = map(float, body_props[UsdBodyConverter.inertia_quat_str])
        mass.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    def place_bodies(self) -> None:
        """
        Put the prim of every body written so far where the world has the body now.
        """
        for body, path in self.world_stage.body_paths.items():
            self.world_stage.move_prim(
                xformable=UsdGeom.Xformable(self.world_stage.stage.GetPrimAtPath(path)),
                pose=self.world_stage.world_pose(body=body),
            )

    def build_shape(
        self,
        *,
        parent: Body | Region,
        shape: Shape,
        is_visible: bool,
        is_collidable: bool,
    ) -> None:
        """
        Write a shape of a body as a geometry prim under the body's prim; a region's
        shapes are left out.

        :param parent: The body or region the shape belongs to.
        :param shape: The shape to write.
        :param is_visible: Whether the shape is drawn.
        :param is_collidable: Whether the shape collides.
        """
        if isinstance(parent, Region):
            return
        shape_props = UsdShapeConverter.convert(shape)
        path = self.world_stage.body_paths[parent].AppendChild(
            self.world_stage.prim_name(name=UsdElementName.SHAPE)
        )
        geometry = self._define_geometry(
            path=path, shape=shape, shape_props=shape_props
        )
        prim = geometry.GetPrim()
        shape_color = shape_props[UsdShapeConverter.rgba_str]
        if is_visible:
            self.surfaces.paint(geometry=geometry, shape=shape, shape_color=shape_color)
        else:
            self.surfaces.paint_in_one_color(geometry=geometry, color=shape_color)
            geometry.CreatePurposeAttr(UsdGeom.Tokens.guide)
        if not is_collidable:
            return
        UsdPhysics.CollisionAPI.Apply(prim)
        self.contact_groups.add(shape=shape, path=path)
        self.friction.bind_friction_material(shape=shape, prim=prim)
        self.friction.write_torsional_patch(shape=shape, prim=prim)
        if isinstance(shape, Mesh):
            approximation = (
                self.settings.moving_mesh_collision
                if self.world_stage.moves(body=parent)
                else UsdPhysics.Tokens.none
            )
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                approximation
            )

    def _carry_weight(self, *, body: Body, prim: Usd.Prim) -> None:
        """
        Carry the part of a moving body's weight that its :class:`GravityCompensation`
        states, as an acceleration up against gravity.

        :param body: A moving body of the world.
        :param prim: The body's prim.
        """
        compensation = body.get_simulator_property_of_type(GravityCompensation)
        if compensation is None:
            return
        prim.AddAppliedSchema(UsdPhysxSchema.FORCE.value)
        prim.CreateAttribute(
            UsdPhysxAttribute.FORCE.value, Sdf.ValueTypeNames.Vector3f, custom=False
        ).Set(WorldStage.up * (compensation.fraction * self.settings.gravity))
        prim.CreateAttribute(
            UsdPhysxAttribute.FORCE_MODE.value,
            Sdf.ValueTypeNames.Token,
            custom=False,
            variability=Sdf.VariabilityUniform,
        ).Set(UsdPhysxForceMode.ACCELERATION.value)
        prim.CreateAttribute(
            UsdPhysxAttribute.FORCE_IN_WORLD_FRAME.value,
            Sdf.ValueTypeNames.Bool,
            custom=False,
        ).Set(True)

    def _define_geometry(
        self, *, path: Sdf.Path, shape: Shape, shape_props: dict[str, Any]
    ) -> UsdGeom.Gprim:
        """
        Write the geometry prim that draws a shape, placed on its body.

        :param path: Where to write it.
        :param shape: The shape.
        :param shape_props: The shape's converted properties.
        :return: The geometry prim.
        """
        prim_type = shape_props[UsdShapeConverter.prim_type_str]
        scale = Gf.Vec3d(1.0, 1.0, 1.0)
        if prim_type is USDGeomPrimType.CUBE:
            geometry = UsdGeom.Cube.Define(self.world_stage.stage, path)
            geometry.CreateSizeAttr(1.0)
            scale = Gf.Vec3d(*map(float, shape.scale.to_np()[:3]))
        elif prim_type is USDGeomPrimType.SPHERE:
            geometry = UsdGeom.Sphere.Define(self.world_stage.stage, path)
            geometry.CreateRadiusAttr(float(shape.radius))
        elif prim_type is USDGeomPrimType.CYLINDER:
            geometry = UsdGeom.Cylinder.Define(self.world_stage.stage, path)
            geometry.CreateRadiusAttr(float(shape.radius))
            geometry.CreateHeightAttr(float(shape.height))
            geometry.CreateAxisAttr(UsdGeom.Tokens.z)
        else:
            geometry = UsdGeom.Mesh.Define(self.world_stage.stage, path)
            mesh = shape.mesh
            geometry.CreatePointsAttr(
                Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32))
            )
            geometry.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32))
            )
            geometry.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).flatten())
            )
        self.world_stage.set_pose(
            xformable=geometry,
            pose=self.world_stage.pose_matrix(
                position=shape_props[UsdShapeConverter.pos_str],
                quaternion=shape_props[UsdShapeConverter.quat_str],
            ),
            scale=scale,
        )
        return geometry
