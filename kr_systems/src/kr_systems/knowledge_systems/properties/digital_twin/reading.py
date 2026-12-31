"""
Asks the world agent what a world of the semantic digital twin says of one thing, and puts it in the words of the property system.  It only gives
what is really said there.  What is not said is left out, so that what is usual fills it.  The world is never changed.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import NotKnown, WorldFacts
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.semantic_annotations.mixins import (
    HasCaseAsRootBody,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import HasHandle
from semantic_digital_twin.semantic_annotations.qualities.quality import MassDensity
from semantic_digital_twin.world_description.geometry import Color
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation

from kr_systems.world.world_agent import (
    BoxAround,
    FillLevelOf,
    HeightOfTopOf,
    MassDensityOf,
    MassOf,
    NamesNotedOf,
    NotedOf,
    PartsOf,
    RoomInside,
    ShownColor,
    agent_for,
)

from kr_systems.knowledge_systems.properties import Colour, Item, Substance, Surface, Thing, Vessel
from kr_systems.knowledge_systems.properties.deriving import QUANTITIES, WORDS
from kr_systems.knowledge_systems.properties.learning import GENERAL_KINDS, Hint
from kr_systems.knowledge_systems.properties.things import kinds, plain, property_names

SAME: dict[type[SemanticAnnotation], str] = {
    twin.Container: "Vessel",
    twin.Cup: "Mug",
    twin.SaltPepperShaker: "Shaker",
    HasCaseAsRootBody: "Furniture",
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
    The closest kind of thing for an annotation, or None if there is none.

    :param learned: kinds that are known besides those that are laid down.
    """
    by_name = {plain(kind.__name__): kind for kind in (*learned, *kinds().values())}
    for each in annotation.__mro__:
        if each is SemanticAnnotation:
            break
        if found := by_name.get(plain(SAME.get(each, each.__name__))):
            return found
    return None


def can_be_asked_about(annotation: type[SemanticAnnotation]) -> bool:
    """Whether it stands for some sort of thing, and not for a part, a person or what somebody noted down of a thing."""
    return (
        issubclass(annotation, HasRootBody)
        and not issubclass(annotation, NOT_ASKED_ABOUT)
        and any(each.__module__ == twin.__name__ for each in annotation.__mro__)
    )


def hint_for(annotation: type[SemanticAnnotation]) -> Hint:
    """What the class of an annotation already says of such things."""
    closest = kind_of(annotation)
    sorts = tuple(kind for kind in GENERAL_KINDS.values() if closest is not None and issubclass(kind, closest))
    if not sorts and issubclass(annotation, IsGraspable):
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
    Everything that the world says of a thing, by the names of the properties.  The later ones here count more: what was noted down on purpose
    more than what was measured.  Only the fill level goes by what was measured first, as for all systems.

    :param kind: what sort of thing it is, if that is more than :func:`kind_of` can tell.
    :param world: whom to ask.  Without one it is the world agent for the world that the thing is in.
    """
    kind = kind or kind_of(type(annotation))
    said: dict[str, typing.Any] = {}
    if kind is None:
        return said
    ask = _Asking(world=world or agent_for(annotation._world))
    if not issubclass(kind, Substance):  # the body of milk is that of its carton
        said.update(_shape(annotation, kind, ask))
        if (color := ask(ShownColor(thing=annotation))) is not None:
            said["colour"] = word_for(color)
    if isinstance(annotation, HasHandle) and any(isinstance(each, twin.Handle) for each in ask(PartsOf(whole=annotation))):
        said["has_handle"] = True  # a missing one only says that none was found yet
    if issubclass(kind, Item) and (mass := ask(MassOf(thing=annotation))) is not None:
        said["weight"] = mass
    if not issubclass(kind, Vessel) and (density := ask(MassDensityOf(thing=annotation))) is not None:
        said["density"] = _density(density)  # for a vessel, that is about vessel and contents together
    if (capacity := ask(RoomInside(thing=annotation))) is not None:
        said["capacity"] = _from_si("capacity", capacity)
    said.update(_noted(annotation, ask))
    if (level := ask(FillLevelOf(thing=annotation))) is not None:
        said["fill_level"] = level
    return said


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


def _density(density: MassDensity) -> typing.Any:
    low, high = density.value.lower, density.value.upper
    return QUANTITIES["density"].from_si(float(density.value.center()), float(low), float(high))


def _noted(annotation: HasRootBody, ask: _Asking) -> dict[str, typing.Any]:
    """
    What somebody noted under the name of a property.  So other annotations can be used too, such as the ones that the frame generator brings
    along, without knowing them.
    """
    noted = {}
    for name in set(property_names()).intersection(ask(NamesNotedOf(thing=annotation))):
        value = ask(NotedOf(thing=annotation, name=name))
        if name in WORDS and str(value).lower() not in {str(word) for word in WORDS[name]}:
            continue  # such as lilac, which no property here can hold
        noted[name] = (
            _from_si(name, value) if name in QUANTITIES else value.lower() if isinstance(value, str) else value
        )
    return noted
