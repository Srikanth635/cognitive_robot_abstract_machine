"""
A small kitchen with nobody's things in it: a table, a cupboard with two doors that turn
in opposite directions, a shelf in it, a drawer, and three things on the table.
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel, HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cabinet,
    Door,
    Drawer,
    Mug,
    ShelfLayer,
    Table,
    Vase,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification


@dataclass(eq=False, kw_only=True)
class MugWithLevel(Mug, HasFillLevel):
    """
    A mug whose level can be measured.
    """


@dataclass(eq=False, kw_only=True)
class Note(HasRootBody):
    """
    What somebody wrote down of a thing.
    """

    fill_level: float | None = field(default=None, hash=False)


def link(name, boxes):
    shapes = "".join(
        f'<{part}><origin xyz="{x} {y} {z}"/><geometry><box size="{a} {b} {c}"/></geometry></{part}>'
        for (x, y, z, a, b, c) in boxes
        for part in ("visual", "collision")
    )
    return f'<link name="{name}">{shapes}</link>'


def joint(name, parent, kind, at, axis="0 0 1", limits=(0, 0)):
    x, y, z = at
    return (
        f'<joint name="{name}_joint" type="{kind}"><parent link="{parent}"/><child link="{name}"/>'
        f'<origin xyz="{x} {y} {z}"/><axis xyz="{axis}"/>'
        f'<limit lower="{limits[0]}" upper="{limits[1]}" effort="10" velocity="1"/></joint>'
    )


CUPBOARD = [
    (0.29, 0, 0, 0.02, 1.0, 1.0),
    (0, 0.49, 0, 0.6, 0.02, 1.0),
    (0, -0.49, 0, 0.6, 0.02, 1.0),
    (0, 0, 0.49, 0.6, 1.0, 0.02),
    (0, 0, -0.49, 0.6, 1.0, 0.02),
]


def urdf():
    return "".join(
        [
            '<robot name="kitchen">',
            '<link name="room"/>',
            link("table", [(0, 0, 0, 0.8, 1.2, 0.04)]),
            joint("table", "room", "fixed", (0, 0, 0.7)),
            link("cupboard", CUPBOARD),
            joint("cupboard", "room", "fixed", (2, 0, 1.0)),
            link("shelf", [(0, 0, 0, 0.5, 0.9, 0.02)]),
            joint("shelf", "cupboard", "fixed", (0, 0, 0)),
            link("left_door", [(0, -0.25, 0, 0.02, 0.5, 1.0)]),
            joint("left_door", "cupboard", "revolute", (-0.32, 0.5, 0), limits=(-1.6, 0)),
            link("right_door", [(0, 0.25, 0, 0.02, 0.5, 1.0)]),
            joint("right_door", "cupboard", "revolute", (-0.32, -0.5, 0), limits=(0, 1.6)),
            link("drawer", [(0, 0, 0, 0.5, 0.6, 0.02)]),
            joint("drawer", "room", "prismatic", (2, 2, 0.5), axis="-1 0 0", limits=(0, 0.5)),
            link("mug", [(0, 0, 0, 0.07, 0.07, 0.1)]),
            joint("mug", "room", "floating", (0, 0, 0.771)),
            link("vase", [(0, 0, 0, 0.08, 0.08, 0.2)]),
            joint("vase", "room", "fixed", (0, 0.35, 0.821)),
            link("fallen", [(0, 0, 0, 0.2, 0.08, 0.08)]),
            '<joint name="fallen_joint" type="fixed"><parent link="room"/><child link="fallen"/>'
            '<origin xyz="0 -0.4 0.761" rpy="0 1.5707963 0"/></joint>',
            "</robot>",
        ]
    )


def make():
    file = Path(tempfile.mkdtemp()) / "kitchen.urdf"
    file.write_text(urdf())
    world = WorldSpecification.from_urdf(file_path=str(file)).create_world()
    body = lambda name: world.get_body_by_name(name=name)  # noqa: E731
    with world.modify_world():
        doors = [Door(root=body(name)) for name in ("left_door", "right_door")]
        made = dict(
            table=Table(root=body("table")),
            left_door=doors[0],
            right_door=doors[1],
            cupboard=Cabinet(root=body("cupboard"), doors=doors),
            shelf=ShelfLayer(root=body("shelf")),
            drawer=Drawer(root=body("drawer")),
            mug=MugWithLevel(root=body("mug")),
            vase=Vase(root=body("vase")),
            fallen=Vase(root=body("fallen")),
        )
        for each in made.values():
            world.add_semantic_annotation(semantic_annotation=each)
    return SimpleNamespace(world=world, **made)


def turn(part, share):
    """Opens something by a share of its way, whichever way it goes."""
    limits = part.movable_joint.dof.limits
    furthest = max(limits.lower.position, limits.upper.position, key=abs)
    part.movable_joint.position = share * furthest


def lift(world, thing, by):
    """Puts a thing higher than it was."""
    raised = thing.root.global_transform.to_np().copy()
    raised[2, 3] += by
    thing.root.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(raised, reference_frame=world.root)
