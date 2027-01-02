"""CRAM's apartment with whatever a trial needs in it.  Kinds that no knowledge system has ever heard of are in here too."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace

from kr_systems.coordinator import cram  # noqa: F401  it finds the systems

import numpy as np  # noqa: E402
from . import scene as base  # noqa: E402  it has to come first, since it silences what loads after it
import semantic_digital_twin.semantic_annotations.semantic_annotations as S  # noqa: E402
import trimesh  # noqa: E402
from . import with_level as L  # noqa: E402
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel, HasRootBody, IsGraspable  # noqa: E402
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402


@dataclass(eq=False, kw_only=True)
class BowlWithLevel(S.Bowl, HasFillLevel):
    """See the others in with_level.py."""


@dataclass(eq=False, kw_only=True)
class VaseWithLevel(S.Vase, HasFillLevel):
    """See the others in with_level.py."""


for each, kind in ((L.CartonWithLevel, S.MilkCarton), (L.MugWithLevel, S.Mug), (BowlWithLevel, S.Bowl), (VaseWithLevel, S.Vase)):
    each.__doc__, each.__name__ = kind.__doc__, kind.__name__  # they are known by what they are, and not by why they are in here
    setattr(sys.modules[each.__module__], each.__name__, each)  # CRAM looks the class up by its name when it copies the world


# Nobody has stored anything of these: neither CRAM, nor the frames, nor the properties
@dataclass(eq=False, kw_only=True)
class Terrarium(IsGraspable, HasRootBody):
    """A closed glass jar with living plants and damp soil in it, for decoration."""


@dataclass(eq=False, kw_only=True)
class InsulinPen(IsGraspable, HasRootBody):
    """A pen for injections, with insulin in it that goes bad if it is not kept cold."""


@dataclass(eq=False, kw_only=True)
class Theremin(IsGraspable, HasRootBody):
    """An electronic musical instrument that is played without touching it."""


@dataclass
class Box(base.Thing):
    """Something that lies there, such as a book or a knife: length, width and height."""

    size: tuple = (0.2, 0.1, 0.03)

    def mesh(self):
        self.height = self.size[2]
        path = f"{base.tempfile.mkdtemp()}/{self.name}.stl"
        trimesh.creation.box(extents=self.size).export(path)
        return path


def cup(kind, name, x, y, radius=0.035, height=0.10, level=None, **noted):
    return base.Thing(kind, name, x, y, radius, height, noted=noted | ({} if level is None else {"fill_level": level}))


def lump(kind, name, x, y, radius=0.035, height=0.07, **noted):
    return base.Thing(kind, name, x, y, radius, height, hollow=False, noted=noted)


def flat(kind, name, x, y, size, **noted):
    return Box(kind, name, x, y, height=size[2], size=size, noted=noted)


ISLAND = [(2.37, 2.00), (2.45, 2.62), (2.35, 2.30), (2.60, 2.75), (2.60, 2.15), (2.35, 2.90), (2.60, 2.45), (2.35, 1.70)]
"""Where things stand, with room for a hand in between."""
MAKE = {
    "milk": lambda x, y, **m: cup(L.CartonWithLevel, "milk", x, y, 0.034, 0.19, **{"level": 0.5} | m),
    "mug": lambda x, y, **m: cup(L.MugWithLevel, "mug", x, y, **{"level": 0.0, "material": "ceramic"} | m),
    "full_mug": lambda x, y, **m: cup(L.MugWithLevel, "full_mug", x, y, 0.038, **{"level": 1.0, "material": "ceramic"} | m),
    "bowl": lambda x, y, **m: cup(BowlWithLevel, "bowl", x, y, 0.07, 0.06, **{"level": 0.0, "material": "ceramic"} | m),
    "vase": lambda x, y, **m: cup(VaseWithLevel, "vase", x, y, 0.04, 0.18, **{"level": 0.0, "material": "glass"} | m),
    "plate": lambda x, y, **m: lump(S.Plate, "plate", x, y, 0.10, 0.02, **{"material": "ceramic"} | m),
    "soap": lambda x, y, **m: lump(S.SoapBottle, "soap", x, y, 0.03, 0.18, **m),
    "apple": lambda x, y, **m: lump(S.Apple, "apple", x, y, 0.035, 0.07, **m),
    "egg": lambda x, y, **m: lump(S.Egg, "egg", x, y, 0.022, 0.055, **m),
    "soup": lambda x, y, **m: lump(S.TomatoSoup, "soup", x, y, 0.034, 0.10, **m),
    "book": lambda x, y, **m: flat(S.Book, "book", x, y, (0.20, 0.06, 0.03), **m),
    "bread": lambda x, y, **m: flat(S.Bread, "bread", x, y, (0.20, 0.08, 0.08), **m),
    "knife": lambda x, y, **m: flat(S.CuttingKnife, "knife", x, y, (0.24, 0.03, 0.02), **{"material": "steel"} | m),
    "whisk": lambda x, y, **m: flat(S.Whisk, "whisk", x, y, (0.24, 0.05, 0.05), **{"material": "steel"} | m),
    "sponge": lambda x, y, **m: flat(S.Sponge, "sponge", x, y, (0.10, 0.06, 0.03), **m),
    "screwdriver": lambda x, y, **m: flat(S.Screwdriver, "screwdriver", x, y, (0.20, 0.03, 0.03), **{"material": "steel"} | m),
    "terrarium": lambda x, y, **m: lump(Terrarium, "terrarium", x, y, 0.05, 0.12, **{"material": "glass"} | m),
    "insulin": lambda x, y, **m: flat(InsulinPen, "insulin", x, y, (0.16, 0.03, 0.03), **m),
    "theremin": lambda x, y, **m: flat(Theremin, "theremin", x, y, (0.30, 0.06, 0.05), **m),
}  # fmt: skip


def no_room_in(world, robot, furniture, thing):
    """Puts bottles wherever the thing would still have room in it."""
    from kr_systems.careful_execution.free_places import FreePlaces

    robots, height, number = set(world.get_kinematic_structure_entities_of_branch(root=robot.root)), float(thing.root.collision.scale.z), 0
    while spots := list(FreePlaces(world=world, spacing=0.12).on(furniture, thing, near=np.zeros(3), ignored=robots, is_inside=True)):
        for x, y, z in spots:
            bottle = base.Thing(S.SoapBottle, f"bottle_{number}", x, y, 0.045, height, hollow=False)
            base.SemanticAnnotationWithRootSpecification(
                name=bottle.name, semantic_annotation_type=S.SoapBottle, root_specification=base.BodySpecification.mesh(name=bottle.name, filename=bottle.mesh())
            ).spawn(world=world, parent=None, parent_T_self=base.T.from_xyz_rpy(x=x, y=y, z=z + 0.001))
            number += 1


def make(*names, seed=0, fill=None, unmeasured=(), really=None, suffix="", moved=0, **noted):
    """
    :param fill: ``fridge`` if there is to be no room in it.
    :param unmeasured: those whose level nobody has measured, although somebody has noted it.
    :param really: how full one really is, if that is not what somebody has noted.
    :param suffix: is put behind every name, so that these are other things of the same sorts.
    :param moved: by how many places everything stands further on.
    :param noted: what is different about one of them, such as ``mug={"level": 1.0}``.
    """
    from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
    from cramph.context import StatechartContext
    from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner

    things = [MAKE[name](*at, **noted.get(name, {})) for name, at in zip(names, ISLAND[moved:] + ISLAND[:moved], strict=False)]
    unmeasured, really = [f"{each}{suffix}" for each in unmeasured], {f"{name}{suffix}": level for name, level in (really or {}).items()}
    for each in things:
        each.name += suffix
    world, robot, made = base.build(things)
    with world.modify_world():
        WorldReasoner(world=world).reason()
    cupboard = next(each for each in world.get_semantic_annotations_by_type(semantic_annotation_type=S.Cabinet) if each.root.name.name == "cabinet3")
    x, y, z = (cupboard.root.global_transform.inverse().to_np() @ base.T.from_xyz_rpy(x=0.29, y=2.465, z=1.0).to_np())[:3, 3]
    base.SemanticAnnotationWithRootSpecification(
        name="fridge_shelf", semantic_annotation_type=S.ShelfLayer, root_specification=base.BodySpecification.box(name="fridge_shelf", scale=Scale(x=0.52, y=0.56, z=0.02))
    ).spawn(world=world, parent=cupboard.root, parent_T_self=base.T.from_xyz_rpy(x=x, y=y, z=z))
    base.lay_floor(world, robot)
    with world.modify_world():
        fridge = S.Fridge(root=cupboard.root, doors=list(cupboard.doors))
        world.remove_semantic_annotation(semantic_annotation=cupboard)
        world.add_semantic_annotation(semantic_annotation=fridge)
    for thing in things:
        if isinstance(made[thing.name], HasFillLevel) and thing.name not in unmeasured:
            made[thing.name].measured_capacity = np.pi * (thing.radius - 0.004) ** 2 * (thing.height - 0.004)
            made[thing.name].initialize_fill_level(initial_fill=really.get(thing.name, thing.noted.get("fill_level", 0.0)))
    if fill == "fridge":
        no_room_in(world, robot, fridge, made[things[0].name])
    context = StatechartContext.with_extensions(world=world, extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=seed)])
    return SimpleNamespace(world=world, robot=robot, context=context, made={name.removesuffix(suffix): each for name, each in made.items()}, fridge=fridge, arm=robot.left_arm)
