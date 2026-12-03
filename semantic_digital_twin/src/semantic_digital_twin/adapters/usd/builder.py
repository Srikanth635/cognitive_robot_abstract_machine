"""
Writing a world as a USD stage with USD Physics, the scene a PhysX simulator such as
Isaac Sim loads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from semantic_digital_twin.adapters.multi_sim import (
    MultiSimBuilder,
    MultiSimCamera,
    MultiSimLight,
)
from semantic_digital_twin.adapters.usd.appearance import (
    AppearanceSettings,
    AppearanceWriter,
)
from semantic_digital_twin.adapters.usd.bodies import BodySettings, BodyWriter
from semantic_digital_twin.adapters.usd.contacts import (
    ContactGroupWriter,
    FrictionWriter,
)
from semantic_digital_twin.adapters.usd.joints import JointSettings, JointWriter
from semantic_digital_twin.adapters.usd.stage import UsdStagePath, WorldStage
from semantic_digital_twin.adapters.usd.surfaces import SurfaceWriter
from semantic_digital_twin.world_description.geometry import Shape
from semantic_digital_twin.world_description.world_entity import (
    Actuator,
    Body,
    Connection,
    Region,
)

# %% the builder


@dataclass(kw_only=True)
class UsdBuilder(MultiSimBuilder, BodySettings, JointSettings, AppearanceSettings):
    """
    Writes a world as a USD stage with USD Physics: bodies and shapes
    (:class:`BodyWriter`), their look (:class:`SurfaceWriter`), their friction
    (:class:`FrictionWriter`), collision groups (:class:`ContactGroupWriter`), joints,
    drives and articulations (:class:`JointWriter`), and cameras and lights
    (:class:`AppearanceWriter`).
    """

    _world_stage: WorldStage = field(init=False)
    """
    The stage being written, and what is known of it so far.
    """

    _bodies: BodyWriter = field(init=False)
    """
    What writes the bodies and their shapes.
    """

    _surfaces: SurfaceWriter = field(init=False)
    """
    What writes how the shapes look.
    """

    _contact_groups: ContactGroupWriter = field(init=False)
    """
    What keeps the shapes of contact categories that do not collide apart.
    """

    _joints: JointWriter = field(init=False)
    """
    What writes the joints, their drives and the articulations.
    """

    _appearance: AppearanceWriter = field(init=False)
    """
    What writes the cameras and lights.
    """

    def put_stage_in_world_state(self) -> None:
        """
        Put the stage written last into the state its world is in now, in place, and
        save it to its file: where the bodies are, the frames children are held in place
        by, and where the position servos aim.

        .. warning::
            The structure of the world must be as it was when the stage was written.
        """
        self._bodies.place_bodies()
        self._joints.put_in_world_state()
        self._world_stage.stage.Save()

    @staticmethod
    def _empty_stage(*, file_path: str) -> Usd.Stage:
        """
        :param file_path: The file a stage is to be written to.
        :return: A stage with nothing on it that saves to the file; the one this
            process already has open for the file, emptied, if there is one.
        """
        open_layer = Sdf.Layer.Find(file_path)
        if open_layer is None:
            return Usd.Stage.CreateNew(file_path)
        open_layer.Clear()
        return Usd.Stage.Open(open_layer)

    def _start_build(self, *, file_path: str) -> None:
        stage = self._empty_stage(file_path=file_path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        world_prim = UsdGeom.Xform.Define(stage, UsdStagePath.WORLD.value).GetPrim()
        stage.SetDefaultPrim(world_prim)
        scene = UsdPhysics.Scene.Define(stage, UsdStagePath.PHYSICS_SCENE.value)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(self.gravity)
        UsdGeom.Scope.Define(stage, UsdStagePath.JOINTS.value)
        UsdGeom.Scope.Define(stage, UsdStagePath.MATERIALS.value)
        self._world_stage = WorldStage(stage=stage, world=self.world)
        self._contact_groups = ContactGroupWriter(world_stage=self._world_stage)
        self._surfaces = SurfaceWriter(
            world_stage=self._world_stage,
            image_directory=Path(self.asset_folder_path),
        )
        self._bodies = BodyWriter(
            world_stage=self._world_stage,
            settings=self,
            contact_groups=self._contact_groups,
            surfaces=self._surfaces,
            friction=FrictionWriter(world_stage=self._world_stage),
        )
        self._joints = JointWriter(world_stage=self._world_stage, settings=self)
        self._appearance = AppearanceWriter(
            world_stage=self._world_stage, settings=self
        )

    def _end_build(self, *, file_path: str) -> None:
        self._joints.finish()
        self._contact_groups.write()
        self._world_stage.stage.Save()

    def _build_body(self, *, body: Body) -> None:
        self._bodies.build_body(body=body)

    def _build_region(self, *, region: Region) -> None:
        """
        A region has no physics, so the stage leaves it out.
        """

    def _build_shape(
        self,
        *,
        parent: Body | Region,
        shape: Shape,
        is_visible: bool,
        is_collidable: bool,
    ) -> None:
        self._bodies.build_shape(
            parent=parent,
            shape=shape,
            is_visible=is_visible,
            is_collidable=is_collidable,
        )

    def _build_connection(self, *, connection: Connection) -> None:
        self._joints.build_connection(connection=connection)

    def _build_actuator(self, *, actuator: Actuator) -> None:
        self._joints.build_actuator(actuator=actuator)

    def _build_camera(self, *, camera: MultiSimCamera) -> None:
        self._appearance.build_camera(camera=camera)

    def _build_light(self, *, light: MultiSimLight) -> None:
        self._appearance.build_light(light=light)
