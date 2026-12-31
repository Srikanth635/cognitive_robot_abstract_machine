"""
What can be asked of events, scenes and image schemas in a query, in the same form as CRAM's own predicates::

    schema, scene = variable(Containment, event.schemas), variable(Scene, event.scenes)
    set_of(schema, scene).where(HoldsIn(schema=schema, scene=scene), schema.contained == milk)

What is asked about two things at once is a ``Triple`` of KRROOD, as ``SupportedBy`` is in CRAM.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import YesOrNo
from krrood.entity_query_language.predicate import Triple

from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.likeness import counterparts
from kr_systems.knowledge_systems.image_schemas.schemas import ImageSchema, SourcePathGoal


@dataclass(kw_only=True, eq=False)
class HoldsIn(Triple[ImageSchema, Scene]):
    """Whether an image schema holds in a scene."""

    schema: ImageSchema
    scene: Scene

    @property
    def subject(self) -> ImageSchema:
        return self.schema

    @property
    def object(self) -> Scene:
        return self.scene

    def __call__(self) -> bool:
        return any(each is self.schema for each in self.scene.schemas)


@dataclass(kw_only=True, eq=False)
class BeginsIn(HoldsIn):
    """Whether an image schema holds from a scene on, and did not before.  What holds from the start begins in no scene."""

    def __call__(self) -> bool:
        return self.scene.number > 0 and self.schema.begins == self.scene.number and HoldsIn.__call__(self)


@dataclass(kw_only=True, eq=False)
class EndsIn(HoldsIn):
    """Whether an image schema held until a scene, and does not any more."""

    def __call__(self) -> bool:
        return self.schema.ends == self.scene.number


@dataclass(kw_only=True, eq=False)
class TakesPartIn(Triple[typing.Any, ImageSchema]):
    """Whether something is a participant of an image schema."""

    thing: typing.Any
    schema: ImageSchema

    @property
    def subject(self) -> typing.Any:
        return self.thing

    @property
    def object(self) -> ImageSchema:
        return self.schema

    def __call__(self) -> bool:
        return any(each is self.thing or each == self.thing for each in self.schema.participants)


@dataclass(kw_only=True, eq=False)
class Requires(Triple[ImageSchema, ImageSchema]):
    """Whether one image schema can only come about because of another, see :attr:`ImageSchema.requires`."""

    schema: ImageSchema
    needed: ImageSchema

    @property
    def subject(self) -> ImageSchema:
        return self.schema

    @property
    def object(self) -> ImageSchema:
        return self.needed

    def __call__(self) -> bool:
        return any(each is self.needed for each in self.schema.requires)


@dataclass(kw_only=True, eq=False)
class GoesInto(Triple[SourcePathGoal, typing.Any]):
    """Whether a movement ends inside of something, which is GOING_IN."""

    movement: SourcePathGoal
    container: typing.Any

    @property
    def subject(self) -> SourcePathGoal:
        return self.movement

    @property
    def object(self) -> typing.Any:
        return self.container

    def __call__(self) -> bool:
        return any(each is self.container or each == self.container for each in self.movement.into)


@dataclass(kw_only=True, eq=False)
class GoesOutOf(GoesInto):
    """Whether a movement leaves the inside of something, which is GOING_OUT."""

    def __call__(self) -> bool:
        return any(each is self.container or each == self.container for each in self.movement.out_of)


@dataclass(kw_only=True, eq=False)
class IsFalling(YesOrNo):
    """Whether nothing moves the mover but its weight.  Whatever runs out of something falls too."""

    about: typing.ClassVar[str] = "movement"
    movement: SourcePathGoal

    @property
    def said(self) -> bool:
        return self.movement.falls


@dataclass(kw_only=True, eq=False)
class IsImplied(YesOrNo):
    """Whether an image schema follows from others by a law, and nobody said it itself."""

    about: typing.ClassVar[str] = "schema"
    schema: ImageSchema

    @property
    def said(self) -> bool:
        return self.schema.follows_from is not None


@dataclass(kw_only=True, eq=False)
class ResemblesEvent(Triple[Event, Event]):
    """Whether two events end in the same change of image schemas, whatever takes part in them."""

    event: Event
    other: Event

    @property
    def subject(self) -> Event:
        return self.event

    @property
    def object(self) -> Event:
        return self.other

    def __call__(self) -> bool:
        return counterparts(self.event, self.other) is not None
