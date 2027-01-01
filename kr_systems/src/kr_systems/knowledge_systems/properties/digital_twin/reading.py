"""
Asks the world agent what a world of the semantic digital twin says of one thing, and puts it in the words of the property system.  It only gives
what is really said there.  What is not said is left out, so that what is usual fills it.  The world is never changed.
"""

from __future__ import annotations

import functools
import typing
from dataclasses import MISSING, dataclass, fields

from kr_systems import NotKnown, WorldFacts
from kr_systems.cram_interface.things import (
    HasCaseAsRootBody,
    HasHandle,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
    MassDensity,
    MaterialElasticity,
    semantic_annotations as twin,
)
from kr_systems.cram_interface.world import SemanticAnnotation
from krrood_image.color import Color

from kr_systems.world.world_agent import (
    BoxAround,
    FillLevelOf,
    HeightOfTopOf,
    MassDensityOf,
    MassOf,
    MaterialElasticityOf,
    NamesNotedOf,
    NotedOf,
    PartsOf,
    RoomInside,
    ShownColor,
    agent_for,
)

from kr_systems.knowledge_systems.properties import Colour, Item, Substance, Surface, Thing, Vessel
from kr_systems.knowledge_systems.properties.deriving import QUANTITIES, is_number
from kr_systems.knowledge_systems.properties.learning import GENERAL_KINDS, Hint, is_possible
from kr_systems.knowledge_systems.properties.materials import CardboardMaterial, GlassMaterial, SteelMaterial
from kr_systems.knowledge_systems.properties.things import kinds, plain, property_names

SAME: dict[type[SemanticAnnotation], str] = {
    twin.Container: "Vessel",
    twin.Cup: "Mug",
    twin.SaltPepperShaker: "Shaker",
    HasCaseAsRootBody: "Furniture",
    twin.Chair: "Surface",
    twin.Sofa: "Surface",
    HasSupportingSurface: "Surface",
}
"""Annotations and kinds that mean the same, or nearly so, under different names."""

PARTS = (twin.Handle, twin.Rim, twin.BottleCap)
"""What belongs to a thing and is not one by itself."""

NOT_ASKED_ABOUT = (
    *PARTS, twin.Agent, twin.UnknownObject, twin.Aperture, twin.Door, twin.Wall, twin.FruitPart, twin.EggPart, twin.Leg, twin.BoltHead,
    twin.BoltShaft, twin.BookFront,
)  # fmt: skip
"""What is no thing by itself, or says nothing of what it is, so that no model is asked what is usual of it."""


def kind_of(annotation: type[SemanticAnnotation], learned: typing.Iterable[type[Thing]] = ()) -> type[Thing] | None:
    """
    The closest kind of thing for an annotation, or None if there is none.  What can be grasped is an item at least, unless it is a part of something.

    :param learned: kinds that are known besides those that are laid down.
    """
    by_name = {plain(kind.__name__): kind for kind in (*learned, *kinds().values())}
    for each in annotation.__mro__:
        if each is SemanticAnnotation:
            break
        if found := by_name.get(plain(SAME.get(each, each.__name__))):
            return found
    return Item if issubclass(annotation, IsGraspable) and can_be_asked_about(annotation) else None


def can_be_asked_about(annotation: type[SemanticAnnotation]) -> bool:
    """Whether it stands for some sort of thing, and not for a part, a person or what somebody noted down of a thing."""
    return (
        issubclass(annotation, HasRootBody)
        and not issubclass(annotation, NOT_ASKED_ABOUT)
        and any(each.__module__ == twin.__name__ for each in annotation.__mro__)
    )


@functools.cache
def hint_for(annotation: type[SemanticAnnotation]) -> Hint:
    """What the class of an annotation already says of such things."""
    closest = kind_of(annotation)
    sorts = tuple(kind for kind in GENERAL_KINDS.values() if closest is not None and issubclass(kind, closest))
    if closest is Item or not sorts and issubclass(annotation, IsGraspable):
        food = (
            [each for each in GENERAL_KINDS.values() if issubclass(each, Substance)]
            if issubclass(annotation, twin.Food)
            else []
        )
        sorts = (Item, Vessel, *food)
    text = " ".join((annotation.__dict__.get("__doc__") or "").split("\n\n")[0].split())
    is_written = text and not text.startswith(f"{annotation.__name__}(")  # a dataclass without one gets its signature
    return Hint(sorts=sorts or tuple(GENERAL_KINDS.values()), description=text[:200] if is_written else "")


def said_of(
    annotation: HasRootBody, kind: type[Thing] | None = None, *, world: WorldFacts | None = None
) -> dict[str, typing.Any]:
    """
    Everything that the world says of a thing, by the names of the properties.  The later ones here count more: what the digital twin says of
    every such thing, then what somebody noted of this one, and then what the digital twin says of this one.

    :param kind: what sort of thing it is, if that is more than :func:`kind_of` can tell.
    :param world: whom to ask.  Without one it is the world agent for the world that the thing is in.
    """
    kind = kind or kind_of(type(annotation))
    said: dict[str, typing.Any] = {}
    if kind is None:
        return said
    if issubclass(kind, Substance):
        kind = kind.usual_vessel  # the body of milk is that of its carton
    ask = _Asking(world=world or agent_for(annotation._world))
    noted, own = _noted(annotation=annotation, kind=kind, ask=ask), _qualities(annotation=annotation, kind=kind, ask=ask, is_of_its_class=False)
    if not {"material", "density"} & {*noted, *own}:
        said.update(_qualities(annotation=annotation, kind=kind, ask=ask, is_of_its_class=True))
    said.update(noted)
    said.update(own)
    said.update(_shape(annotation, kind, ask))
    if (color := ask(ShownColor(thing=annotation))) is not None:
        said["colour"] = word_for(color)
    if isinstance(annotation, HasHandle) and any(isinstance(each, twin.Handle) for each in ask(PartsOf(whole=annotation))):
        said["has_handle"] = True  # a missing one only says that none was found yet
    said.update(_measured(annotation=annotation, kind=kind, ask=ask))
    return said


def _measured(*, annotation: HasRootBody, kind: type[Thing], ask: _Asking) -> dict[str, typing.Any]:
    """What the digital twin has of its mass, and of how much it holds, as far as that can be."""
    mass = ask(MassOf(thing=annotation)) if issubclass(kind, Item) else None
    capacity = ask(RoomInside(thing=annotation))
    found = {
        "weight": mass,
        "capacity": None if capacity is None else _from_si("capacity", capacity),
        "fill_level": ask(FillLevelOf(thing=annotation)),
    }
    return {name: value for name, value in found.items() if value is not None and is_possible(name=name, value=value)}


@dataclass(frozen=True, kw_only=True)
class _Asking:
    """Asks the world for the properties, and gives None for what is not known."""

    world: WorldFacts

    def __call__(self, question: typing.Any) -> typing.Any:
        holds = self.world.ask(question, asked_by="properties").holds
        return None if isinstance(holds, NotKnown) else holds


def _from_si(name: str, number: float) -> typing.Any:
    return QUANTITIES[name].from_si(float(number))


def _shape(annotation: HasRootBody, kind: type[Thing], ask: _Asking) -> dict[str, typing.Any]:
    """The size of the body.  For furniture the height is that of its top above the floor, since only its worktop may be modelled."""
    if (box := ask(BoxAround(thing=annotation))) is None:
        return {}
    x, y, z = (float(each) for each in box.size)
    said = {"length": max(x, y), "width": min(x, y), "height": z}
    if issubclass(kind, Surface):
        said["height"] = ask(HeightOfTopOf(thing=annotation))
        if said["height"] <= 0:
            del said["height"]
    return {name: _from_si(name, size) for name, size in said.items()}


def word_for(color: Color) -> Colour:
    """What people call a colour."""
    hue, saturation, value = color.hue * 360, color.saturation, color.value
    if color.opacity < 0.5:
        return Colour.CLEAR
    if value < 0.2:
        return Colour.BLACK
    if saturation < 0.15:
        return Colour.WHITE if value > 0.85 else Colour.GREY
    if 15 <= hue < 50 and value < 0.7:
        return Colour.BROWN
    if 20 <= hue < 60 and saturation < 0.4:
        return Colour.BEIGE
    ends = (
        (15, Colour.RED), (42, Colour.ORANGE), (70, Colour.YELLOW), (165, Colour.GREEN), (195, Colour.TURQUOISE), (255, Colour.BLUE),
        (300, Colour.PURPLE), (345, Colour.PINK), (360, Colour.RED),
    )  # fmt: skip
    return next(colour for end, colour in ends if hue <= end)


def _qualities(
    *, annotation: HasRootBody, kind: type[Thing], ask: _Asking, is_of_its_class: bool
) -> dict[str, typing.Any]:
    """
    How dense something is, and its material as far as that can be told from how stiff it is.

    :param is_of_its_class: whether to give what every such annotation has from the start, or what was said of this one.
    """
    said, density = {}, ask(MassDensityOf(thing=annotation))
    if (
        density is not None
        and not issubclass(kind, Vessel)  # for a vessel, that can be about what is in it
        and _has_from_its_class(annotation=annotation, field_name="mass_density") is is_of_its_class
    ):
        said["density"] = _density(density)
    elasticity = ask(MaterialElasticityOf(thing=annotation))
    if (
        elasticity is not None
        and (material := _material_as_stiff_as(elasticity=elasticity)) is not None
        and _has_from_its_class(annotation=annotation, field_name="material_elasticity") is is_of_its_class
    ):
        said["material"] = material
    return said


def _has_from_its_class(*, annotation: HasRootBody, field_name: str) -> bool:
    """Whether the value of a field is what every annotation of that class starts with."""
    [found] = [each for each in fields(annotation) if each.name == field_name]
    return found.default_factory is not MISSING and found.default_factory() == vars(annotation)[field_name]


def _material_as_stiff_as(*, elasticity: MaterialElasticity) -> str | None:
    """The word for one of the materials that the digital twin has the elasticity of, or None for any other."""
    known = {
        SteelMaterial.word: MaterialElasticity.steel,
        GlassMaterial.word: MaterialElasticity.glass,
        CardboardMaterial.word: MaterialElasticity.paperboard,
    }
    return next((word for word, each in known.items() if each == elasticity), None)


def _density(density: MassDensity) -> typing.Any:
    low, high = density.value.lower, density.value.upper
    return QUANTITIES["density"].from_si(float(density.value.center()), float(low), float(high))


def _noted(*, annotation: HasRootBody, kind: type[Thing], ask: _Asking) -> dict[str, typing.Any]:
    """
    What somebody noted under the name of a property.  So other annotations can be used too, such as the ones that the frame generator brings
    along, without knowing them.  What cannot be is left out, and so is what no property here can hold, such as the colour lilac.
    """
    noted = {}
    for name in set(property_names()).intersection(ask(NamesNotedOf(thing=annotation))):
        value = ask(NotedOf(thing=annotation, name=name))
        if name in QUANTITIES and is_number(value):
            value = _from_si(name, value)
        elif isinstance(value, str):
            value = value.lower()
        if is_possible(name=name, value=value):
            noted[name] = value
    if "weight" in noted and issubclass(kind, Vessel):  # what was noted is without what is in it
        noted.setdefault("empty_weight", noted.pop("weight"))
    return noted
