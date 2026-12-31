"""The apartment of CRAM with a PR2 in it, and things that stand where they are told to."""
from __future__ import annotations
import logging, sys, tempfile, warnings
logging.disable(logging.WARNING); warnings.filterwarnings("ignore")
from dataclasses import dataclass, field
import numpy as np, trimesh
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification
from semantic_digital_twin.specifications.semantic_annotations import SemanticAnnotationWithRootSpecification
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as T
from kr_systems.knowledge_systems.properties.digital_twin import SeenProperties

ISLAND_TOP = 0.9465
TABLE_TOP = 0.722


@dataclass
class Thing:
    kind: type
    name: str
    x: float
    y: float
    radius: float = 0.035
    height: float = 0.10
    hollow: bool = True
    top: float = ISLAND_TOP
    wall: float = 0.004
    noted: dict = field(default_factory=dict)

    def mesh(self) -> str:
        """A cup-like shape, open at the top, or a solid.  Its origin is in the middle."""
        solid = trimesh.creation.cylinder(radius=self.radius, height=self.height, sections=32)
        if self.hollow:
            wall = self.wall
            wall_mesh = trimesh.creation.annulus(r_min=self.radius - wall, r_max=self.radius, height=self.height, sections=32)
            floor = trimesh.creation.cylinder(radius=self.radius - wall / 2, height=wall, sections=32)
            floor.apply_translation([0, 0, -self.height / 2 + wall / 2])
            solid = trimesh.util.concatenate([wall_mesh, floor])
        path = f"{tempfile.mkdtemp()}/{self.name}.stl"
        solid.export(path)
        return path


APARTMENT = "package://iai_apartment/urdf/apartment.urdf"


def build(things: list[Thing], start=(1.1, 2.5, 0.0), rooms: str = APARTMENT):
    """:param rooms: the URDF of the place that the robot and the things are put into."""
    world = WorldSpecification.from_urdf(file_path=rooms).create_world()
    RobotSpecification(semantic_annotation_type=PR2, localization_pose=T.from_xyz_rpy(x=start[0], y=start[1], z=0, yaw=start[2])).spawn(world=world)
    made = {}
    for thing in things:
        SemanticAnnotationWithRootSpecification(name=thing.name, semantic_annotation_type=thing.kind,
            root_specification=BodySpecification.mesh(name=thing.name, filename=thing.mesh()),
        ).spawn(world=world, parent=None, parent_T_self=T.from_xyz_rpy(x=thing.x, y=thing.y, z=thing.top + thing.height / 2 + 0.001))
        body = world.get_body_by_name(name=thing.name)
        made[thing.name] = next(a for a in world.semantic_annotations if type(a) is thing.kind and a.root is body)
        if thing.noted:
            with world.modify_world():
                world.add_semantic_annotation(semantic_annotation=SeenProperties(root=body, **thing.noted))
    return world, world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)[0], made


def lay_floor(world, robot):
    """
    A floor under all that the kitchen has, since neither kitchen has one and Coraplex plans the ways of the robot on it.  What is free on it is worked out by the digital twin.
    """
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
    from semantic_digital_twin.world_description.geometry import Scale

    own, origin = {*robot.bodies}, T(reference_frame=world.root)
    boxes = [each.collision.bounding_box_collection_at_origin(origin=origin).bounding_box() for each in world.bodies_with_collision if each not in own]
    (x0, x1), (y0, y1) = ((min(getattr(each, f"min_{axis}") for each in boxes), max(getattr(each, f"max_{axis}") for each in boxes)) for axis in "xy")
    floor = SemanticAnnotationWithRootSpecification(
        name="floor", semantic_annotation_type=Floor, root_specification=BodySpecification.box(name="floor", scale=Scale(x=x1 - x0, y=y1 - y0, z=0.02))
    ).spawn(world=world, parent=None, parent_T_self=T.from_xyz_rpy(x=(x0 + x1) / 2, y=(y0 + y1) / 2, z=-0.012))
    floor.navigable_space(robot=robot, margin=0.0)  # the first time it also notes the surface in the world, and that is to be over before a plan begins
    return floor
