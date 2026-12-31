"""
A small room with things to set a table with.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import trimesh
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.knowledge_systems.frames.digital_twin import BreadBasket, Glass, JamJar, Jug
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Bread,
    Cereal,
    Cloth,
    Cup,
    Door,
    Drawer,
    Floor,
    Fork,
    Fridge,
    Handle,
    Knife,
    MilkCarton,
    Orange,
    Plate,
    ShelfLayer,
    Spoon,
    Table,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems.planner.table_setting.goals import Wanted

FRIDGE = """
<robot name="{name}">
  <link name="{name}">{housing}</link>
  <link name="{name}_shelf">{shelf}</link>
  <joint name="{name}_shelf_joint" type="fixed">
    <parent link="{name}"/><child link="{name}_shelf"/>
  </joint>
  <link name="{name}_door">{door}</link>
  <joint name="{name}_door_joint" type="revolute">
    <parent link="{name}"/><child link="{name}_door"/>
    <origin xyz="-0.32 0.3 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.6" upper="0" effort="10" velocity="1"/>
  </joint>
  <link name="{name}_handle">{handle}</link>
  <joint name="{name}_handle_joint" type="fixed">
    <parent link="{name}_door"/><child link="{name}_handle"/>
    <origin xyz="-0.05 -0.55 0"/>
  </joint>
</robot>
"""
"""
A fridge with one shelf, one door and a handle.
"""


DRAWER = """
<robot name="{name}_case">
  <link name="{name}_case"/>
  <link name="{name}">{tray}</link>
  <joint name="{name}_joint" type="prismatic">
    <parent link="{name}_case"/><child link="{name}"/><axis xyz="-1 0 0"/>
    <limit lower="0" upper="0.4" effort="10" velocity="1"/>
  </joint>
  <link name="{name}_handle">{handle}</link>
  <joint name="{name}_handle_joint" type="fixed">
    <parent link="{name}"/><child link="{name}_handle"/><origin xyz="-0.3 0 0"/>
  </joint>
</robot>
"""
"""
A drawer that slides out of a case.
"""


DOOR = """
<robot name="{name}_frame">
  <link name="{name}_frame"/>
  <link name="{name}">{door}</link>
  <joint name="{name}_joint" type="revolute">
    <parent link="{name}_frame"/><child link="{name}"/>
    <limit lower="-1.6" upper="0" effort="10" velocity="1"/><axis xyz="0 0 1"/>
  </joint>
  <link name="{name}_handle">{handle}</link>
  <joint name="{name}_handle_joint" type="fixed">
    <parent link="{name}"/><child link="{name}_handle"/>
    <origin xyz="-0.05 -0.55 0"/>
  </joint>
</robot>
"""
"""
A door with its hinge on one side.
"""


def box(*, at: tuple[float, float, float], size: tuple[float, float, float]) -> str:
    """
    :return: A box in URDF that is seen and can be touched.
    """
    shape = '<origin xyz="{} {} {}"/>'.format(
        *at
    ) + '<geometry><box size="{} {} {}"/></geometry>'.format(*size)
    return f"<visual>{shape}</visual><collision>{shape}</collision>"


@dataclass(kw_only=True)
class Scene:
    """
    A world with tables and things that are boxes.
    """

    world: World
    """
    The digital twin.
    """

    def add_table(
        self,
        *,
        name: str,
        annotation_type: type[Table],
        size: tuple[float, float],
        x: float = 0.0,
        height: float = 0.7,
    ) -> Table:
        """
        :param x: Where its middle is.
        :param height: How high its top is, in metres.
        :return: A new table.
        """
        scale = Scale(x=size[0], y=size[1], z=0.04)
        pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, z=height - scale.z / 2
        )
        return self._add(
            name=name, annotation_type=annotation_type, scale=scale, pose=pose
        )

    def add_fridge(self, *, name: str = "fridge", y: float = 4.0) -> Fridge:
        """
        :param y: Where its middle is, beside the table.
        :return: A new fridge, which is shut.
        """
        walls = [
            box(at=(0.29, 0, 0), size=(0.02, 0.6, 1.0)),
            box(at=(0, 0.29, 0), size=(0.6, 0.02, 1.0)),
            box(at=(0, -0.29, 0), size=(0.6, 0.02, 1.0)),
            box(at=(0, 0, 0.49), size=(0.6, 0.6, 0.02)),
            box(at=(0, 0, -0.49), size=(0.6, 0.6, 0.02)),
        ]
        path = Path(mkdtemp()) / f"{name}.urdf"
        path.write_text(
            FRIDGE.format(
                name=name,
                housing="".join(walls),
                shelf=box(at=(0, 0, 0), size=(0.5, 0.54, 0.02)),
                door=box(at=(0, -0.3, 0), size=(0.02, 0.6, 1.0)),
                handle=box(at=(0, 0, 0), size=(0.02, 0.02, 0.2)),
            )
        )
        made = WorldSpecification.from_urdf(file_path=str(path)).create_world()
        self.world.merge_world_at_pose(
            other=made,
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=0.8),
        )
        housing, shelf, door, handle = (
            self.world.get_body_by_name(name=f"{name}{part}")
            for part in ("", "_shelf", "_door", "_handle")
        )
        with self.world.modify_world():
            fridge = Fridge(
                root=housing, doors=[Door(root=door, handle=Handle(root=handle))]
            )
            for each in (fridge, ShelfLayer(root=shelf)):
                self.world.add_semantic_annotation_recursively(semantic_annotation=each)
        return fridge

    def add_drawer(self, *, name: str, y: float = -3.0) -> Drawer:
        """
        :param y: Where its middle is, beside the table.
        :return: A new drawer, which is shut.
        """
        sides = [
            box(at=(0, 0, -0.1), size=(0.5, 0.5, 0.02)),
            box(at=(0.24, 0, 0), size=(0.02, 0.5, 0.2)),
            box(at=(-0.24, 0, 0), size=(0.02, 0.5, 0.2)),
            box(at=(0, 0.24, 0), size=(0.5, 0.02, 0.2)),
            box(at=(0, -0.24, 0), size=(0.5, 0.02, 0.2)),
        ]
        path = Path(mkdtemp()) / f"{name}.urdf"
        handle = box(at=(0, 0, 0), size=(0.02, 0.2, 0.02))
        path.write_text(DRAWER.format(name=name, tray="".join(sides), handle=handle))
        self.world.merge_world_at_pose(
            other=WorldSpecification.from_urdf(file_path=str(path)).create_world(),
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=0.8),
        )
        tray, grip = (
            self.world.get_body_by_name(name=each) for each in (name, f"{name}_handle")
        )
        with self.world.modify_world():
            drawer = Drawer(root=tray, handle=Handle(root=grip))
            self.world.add_semantic_annotation_recursively(semantic_annotation=drawer)
        return drawer

    def add_door(self, *, name: str, x: float, y: float) -> Door:
        """
        :param x: Where its front is.
        :param y: Where its middle is.
        :return: A new door that is shut and stands on its own.
        """
        path = Path(mkdtemp()) / f"{name}.urdf"
        path.write_text(
            DOOR.format(
                name=name,
                door=box(at=(0, -0.3, 0), size=(0.02, 0.6, 0.4)),
                handle=box(at=(0, 0, 0), size=(0.02, 0.02, 0.2)),
            )
        )
        self.world.merge_world_at_pose(
            other=WorldSpecification.from_urdf(file_path=str(path)).create_world(),
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y + 0.3, z=0.8
            ),
        )
        panel, grip = (
            self.world.get_body_by_name(name=each) for each in (name, f"{name}_handle")
        )
        with self.world.modify_world():
            door = Door(root=panel, handle=Handle(root=grip))
            self.world.add_semantic_annotation_recursively(semantic_annotation=door)
        return door

    def put_into(
        self, *, fridge: Fridge, name: str, annotation_type: type[HasRootBody]
    ) -> HasRootBody:
        """
        :return: A new thing on the shelf of a fridge.
        """
        scale = self.size(annotation_type=annotation_type)
        pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=0.01 + scale.z / 2
        )
        housing = HomogeneousTransformationMatrix3Dimensional(
            fridge.root.global_transform.to_np()
        )
        return self._add(
            name=name, annotation_type=annotation_type, scale=scale, pose=housing @ pose
        )

    def add_floor(self) -> Floor:
        """
        :return: A new floor, which a robot needs to plan its ways.
        """
        return self._add(
            name="floor",
            annotation_type=Floor,
            scale=Scale(x=12, y=12, z=0.02),
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(z=-0.012),
        )

    def add_open_dish(
        self,
        *,
        name: str,
        annotation_type: type[HasRootBody],
        radius: float,
        folder: Path,
    ) -> HasRootBody:
        """
        :param folder: Where its mesh is written to.
        :return: A new round thing that is open at the top.
        """
        side = trimesh.creation.annulus(
            r_min=radius - 0.004, r_max=radius, height=0.05, sections=32
        )
        path = folder / f"{name}.stl"
        side.export(path)
        return SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=annotation_type,
            root_specification=BodySpecification.mesh(name=name, filename=str(path)),
        ).spawn(world=self.world)

    def add_thing(
        self,
        *,
        name: str,
        annotation_type: type[HasRootBody],
        x: float,
        y: float,
        bottom: float = 0.8,
        scale: Scale | None = None,
    ) -> HasRootBody:
        """
        :param bottom: How high its lowest side is, by default as high as the sideboard.
        :param scale: How large it is, by default as usual for such things.
        :return: A new thing.
        """
        scale = scale or self.size(annotation_type=annotation_type)
        pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=y, z=bottom + scale.z / 2
        )
        return self._add(
            name=name, annotation_type=annotation_type, scale=scale, pose=pose
        )

    def put_at(
        self,
        *,
        want: Wanted,
        annotation_type: type[HasRootBody] | None = None,
        name: str | None = None,
        away: float = 0.0,
        aside: float = 0.0,
    ) -> HasRootBody:
        """
        :param annotation_type: What to put there instead of the usual thing.
        :param away: How far off it is, away from the chair.
        :param aside: How far off it is, to the left.
        :return: A new thing where something is wanted.
        """
        kind = annotation_type or want.usual_type
        scale = self.size(annotation_type=kind)
        offset = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=away, y=aside, z=scale.z / 2
        )
        spot = HomogeneousTransformationMatrix3Dimensional(
            want.spot.root.global_transform.to_np()
        )
        return self._add(
            name=name or f"{kind.__name__} for {want}",
            annotation_type=kind,
            scale=scale,
            pose=spot @ offset,
        )

    def _add(
        self,
        *,
        name: str,
        annotation_type: type[HasRootBody],
        scale: Scale,
        pose: HomogeneousTransformationMatrix3Dimensional,
    ) -> HasRootBody:
        """
        :return: A new box with an annotation.
        """
        return SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=annotation_type,
            root_specification=BodySpecification.box(
                name=name,
                scale=scale,
                connection_specification=Connection6DoFSpecification(),
            ),
        ).spawn(world=self.world, parent=self.world.root, parent_T_self=pose)

    @staticmethod
    def size(*, annotation_type: type[HasRootBody]) -> Scale:
        """
        :return: How large the things of a kind are.
        """
        sizes = {
            Plate: Scale(x=0.22, y=0.22, z=0.02),
            Bowl: Scale(x=0.15, y=0.15, z=0.06),
            Knife: Scale(x=0.2, y=0.02, z=0.01),
            Spoon: Scale(x=0.18, y=0.03, z=0.01),
            Fork: Scale(x=0.19, y=0.024, z=0.01),
            Cup: Scale(x=0.07, y=0.07, z=0.09),
            Glass: Scale(x=0.06, y=0.06, z=0.12),
            MilkCarton: Scale(x=0.07, y=0.07, z=0.2),
            BreadBasket: Scale(x=0.2, y=0.08, z=0.08),
            JamJar: Scale(x=0.07, y=0.07, z=0.09),
            Cloth: Scale(x=0.12, y=0.03, z=0.03),
            Bread: Scale(x=0.2, y=0.08, z=0.08),
            Cereal: Scale(x=0.15, y=0.06, z=0.2),
            Orange: Scale(x=0.075, y=0.075, z=0.075),
            Jug: Scale(x=0.08, y=0.08, z=0.2),
        }
        return sizes[annotation_type]

    def move(self, *, thing: HasRootBody, x: float, y: float, z: float = 0.0) -> None:
        """
        Shift something in the world.
        """
        shift = np.eye(4)
        shift[:3, 3] = x, y, z
        thing.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional(
                shift @ thing.root.global_transform.to_np(),
                reference_frame=self.world.root,
            )
        )
