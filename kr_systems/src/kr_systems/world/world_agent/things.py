"""
What can be asked of a single thing: how large, heavy and full it is, how it looks, and
what somebody noted of it.

Everything is in the units of the SI, and each system turns that into its own words.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from kr_systems import (
    CanChangeUnnoticed,
    StaysWhileThingsMove,
    NOT_KNOWN,
    FactSource,
    TellsItsSource,
    ValueOf,
)
from krrood.patterns.classproperty import classproperty
from kr_systems.cram_interface.filling import MeasuredFilling
from kr_systems.cram_interface.things import (
    HasMassDensity,
    HasMaterialElasticity,
    HasParts,
    HasRootBody,
    MassDensity,
    MaterialElasticity,
    semantic_annotations as annotations_of_cram,
)
from kr_systems.cram_interface.world import (
    Body,
    Inertial,
    KinematicStructureEntity,
    SemanticAnnotation,
)
from krrood_image.color import Color
from typing_extensions import Any

from kr_systems.world.world_agent.recognition import NamesTheUnnamed


def body_of(thing: HasRootBody | KinematicStructureEntity) -> KinematicStructureEntity:
    """
    :return: The body or region that an annotation is about, or the body itself.
    """
    return thing if isinstance(thing, KinematicStructureEntity) else thing.root


# %% what is said of one body


@dataclass(eq=False, kw_only=True)
class AnnotationsOf(StaysWhileThingsMove, ValueOf, TellsItsSource):
    """
    Every annotation of the same body, such as a carton, its contents and what somebody
    noted.

    The digital twin also gives those that a body is only a part of.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> list[SemanticAnnotation]:
        body = body_of(self.thing)
        return [
            each
            for each in body._world.semantic_annotations
            if getattr(each, "root", None) is body
        ]

    @property
    def source(self) -> FactSource:
        is_recognised = any(
            NamesTheUnnamed.has_recognised(annotation=each) for each in self()
        )
        return FactSource.INFERRED if is_recognised else FactSource.MEASURED


@dataclass(eq=False, kw_only=True)
class NotesOn(CanChangeUnnoticed, ValueOf):
    """
    The annotations in which somebody noted something of a thing.

    That is the annotation of the thing, and all of the same body that stand for no
    thing of their own. The milk in a carton does, so what is said of the milk is not
    said of the carton.
    """

    thing: HasRootBody
    """
    What the notes are about.
    """

    def __call__(self) -> list[SemanticAnnotation]:
        return [
            each
            for each in AnnotationsOf(thing=self.thing)()
            if each is self.thing or not self._is_a_thing(annotation=each)
        ]

    @staticmethod
    def _is_a_thing(*, annotation: SemanticAnnotation) -> bool:
        """
        :return: Whether an annotation is one of CRAM's things, or builds on one.
        """
        things = annotations_of_cram.__name__
        return any(each.__module__ == things for each in type(annotation).__mro__)


@dataclass(eq=False, kw_only=True)
class NamesNotedOf(CanChangeUnnoticed, ValueOf):
    """
    Of what somebody noted something, such as ``material``.
    """

    thing: HasRootBody
    """
    What the notes are about.
    """

    def __call__(self) -> list[str]:
        return sorted(
            {
                field.name
                for each in NotesOn(thing=self.thing)()
                for field in fields(each)
                if isinstance(vars(each).get(field.name), bool | int | float | str)
            }
        )


@dataclass(eq=False, kw_only=True)
class NotedOf(CanChangeUnnoticed, ValueOf, TellsItsSource):
    """
    What somebody noted of a thing under a name, whatever annotation it is in.

    If it was noted twice, the later annotation counts.
    """

    thing: HasRootBody
    """
    What the note is about.
    """

    name: str
    """
    The name of what was noted, such as ``material``.
    """

    def __call__(self) -> Any:
        noted = [
            value
            for each in NotesOn(thing=self.thing)()
            if (value := vars(each).get(self.name)) is not None
        ]
        return noted[-1] if noted else NOT_KNOWN

    @property
    def source(self) -> FactSource:
        return FactSource.NOT_SEEN if self() is NOT_KNOWN else FactSource.NOTED


# %% what is in something


@dataclass(eq=False, kw_only=True)
class FillLevelOf(ValueOf, TellsItsSource):
    """
    How full something is, from 0 to 1.

    What is measured counts, also in another annotation of the same body. Otherwise it
    is what somebody noted.
    """

    thing: HasRootBody
    """
    The vessel.
    """

    def __call__(self) -> float:
        measured = self._measured
        if measured is not None:
            return measured
        noted = self._note()
        return noted if noted is NOT_KNOWN else float(noted)

    @property
    def source(self) -> FactSource:
        if self._measured is not None:
            return FactSource.MEASURED
        return self._note.source

    @property
    def _note(self) -> NotedOf:
        """
        What asks for the note.
        """
        return NotedOf(thing=self.thing, name="fill_level")

    @property
    def _measured(self) -> float | None:
        """
        What the digital twin has as its level, if it has one.
        """
        for each in AnnotationsOf(thing=self.thing)():
            if (filling := MeasuredFilling.from_thing(thing=each)) is not None:
                return filling.level
        return None


@dataclass(eq=False, kw_only=True)
class RoomInside(CanChangeUnnoticed, ValueOf):
    """
    How much goes into something, in cubic metres.
    """

    thing: HasRootBody
    """
    The vessel.
    """

    from_outside: bool = False
    """
    Whether the size of the vessel from outside will do if nobody has measured it.
    """

    def __call__(self) -> float:
        for each in AnnotationsOf(thing=self.thing)():
            if MeasuredFilling.from_thing(thing=each) is None:
                continue
            if each.measured_capacity is not None or self.from_outside:
                return float(each.capacity)
        return NOT_KNOWN


# %% size and weight


@dataclass(frozen=True, eq=False, kw_only=True)
class Box:
    """
    The box around a body, in the frame of the body and in metres.
    """

    low: np.ndarray
    """
    The lowest corner.
    """

    high: np.ndarray
    """
    The highest corner.
    """

    @property
    def size(self) -> np.ndarray:
        """
        How long it is along each axis.
        """
        return self.high - self.low


@dataclass(eq=False, kw_only=True)
class BoxAround(StaysWhileThingsMove, ValueOf):
    """
    The box around something, which tells its size.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, its body or a region.
    """

    def __call__(self) -> Box:
        mesh = getattr(body_of(self.thing), "combined_mesh", None)
        if mesh is None or mesh.is_empty:
            return NOT_KNOWN
        low, high = mesh.bounds
        return Box(low=low, high=high)


@dataclass(eq=False, kw_only=True)
class HeightOfTopOf(ValueOf):
    """
    How high the top of something is above the origin of the world, in metres, for what
    stands upright.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> float:
        box = BoxAround(thing=self.thing)()
        if box is NOT_KNOWN:
            return NOT_KNOWN
        return float(body_of(self.thing).global_transform.to_np()[2, 3] + box.high[2])


@dataclass(eq=False, kw_only=True)
class MassOf(CanChangeUnnoticed, ValueOf):
    """
    How heavy the body of something is, in kilograms.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> float:
        inertial = getattr(body_of(self.thing), "inertial", None)
        return NOT_KNOWN if inertial is None else inertial.mass


@dataclass(eq=False, kw_only=True)
class KnownMassOf(CanChangeUnnoticed, ValueOf):
    """
    How heavy a thing is, in kilograms, if anybody said so.

    The digital twin gives every body the same mass of which nobody said anything. That
    counts as not said.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> float:
        stated = MassOf(thing=self.thing)()
        return NOT_KNOWN if stated == Inertial().mass else stated


@dataclass(eq=False, kw_only=True)
class SlidingFrictionOf(CanChangeUnnoticed, ValueOf):
    """
    The least friction coefficient that the surface of a thing has.
    """

    thing: HasRootBody | Body
    """
    The thing, or its body.
    """

    def __call__(self) -> float:
        friction = body_of(self.thing).sliding_friction
        return NOT_KNOWN if friction is None else friction


@dataclass(eq=False, kw_only=True)
class MassDensityOf(CanChangeUnnoticed, ValueOf):
    """
    How dense something is, as the digital twin has it.
    """

    thing: HasRootBody
    """
    The thing.
    """

    def __call__(self) -> MassDensity:
        if not isinstance(self.thing, HasMassDensity):
            return NOT_KNOWN
        density = self.thing.mass_density
        return NOT_KNOWN if density is None else density


@dataclass(eq=False, kw_only=True)
class MaterialElasticityOf(CanChangeUnnoticed, ValueOf):
    """
    How stiff the material of something is, as the digital twin has it.
    """

    thing: HasRootBody
    """
    The thing.
    """

    def __call__(self) -> MaterialElasticity:
        if not isinstance(self.thing, HasMaterialElasticity):
            return NOT_KNOWN
        elasticity = self.thing.material_elasticity
        return NOT_KNOWN if elasticity is None else elasticity


# %% how it looks


@dataclass(eq=False, kw_only=True)
class ShownColor(CanChangeUnnoticed, ValueOf):
    """
    The colour of the largest shape of something that was given one.

    A plain white is what every shape has of which nobody said anything, and CRAM takes
    it as not set as well.
    """

    thing: HasRootBody
    """
    The thing.
    """

    def __call__(self) -> Color:
        visual = getattr(self.thing.root, "visual", None)
        given = [
            each for each in getattr(visual, "shapes", ()) if each.color != Color()
        ]
        if not given:
            return NOT_KNOWN
        return max(given, key=lambda each: self._volume(shape=each)).color

    @staticmethod
    def _volume(*, shape: Any) -> float:
        """
        :return: How large a shape is, or 0 for a mesh.
        """
        return float(shape.scale.volume) if hasattr(shape, "scale") else 0.0


# %% its parts


@dataclass(eq=False, kw_only=True)
class PartsOf(StaysWhileThingsMove, ValueOf):
    """
    The parts of something: those that its annotation lists, and those that are only
    mounted on its body.
    """

    whole: HasRootBody
    """
    What the parts belong to.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "whole"

    def __call__(self) -> list[SemanticAnnotation]:
        whole = self.whole
        listed = whole.parts if isinstance(whole, HasParts) else []
        bodies = whole.root.child_kinematic_structure_entities
        mounted = [
            each
            for each in whole._world.semantic_annotations
            if any(getattr(each, "root", None) is body for body in bodies)
        ]
        return [*{id(each): each for each in [*listed, *mounted]}.values()]


@dataclass(eq=False, kw_only=True)
class WholesOf(StaysWhileThingsMove, ValueOf):
    """
    Everything that lists something among its parts.
    """

    part: HasRootBody | KinematicStructureEntity
    """
    The part, or its body.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "part"

    def __call__(self) -> list[HasParts]:
        body = body_of(self.part)
        return [
            each
            for each in body._world.semantic_annotations
            if isinstance(each, HasParts)
            and any(getattr(part, "root", None) is body for part in each.parts)
        ]


@dataclass(eq=False, kw_only=True)
class HangsFrom(StaysWhileThingsMove, ValueOf):
    """
    The annotations of everything that carries something along when it moves, the
    closest first.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    What is carried along, or its body.
    """

    def __call__(self) -> list[SemanticAnnotation]:
        found, body = [], body_of(self.thing)
        while (body := body.parent_kinematic_structure_entity) is not None:
            found += AnnotationsOf(thing=body)()
        return found
