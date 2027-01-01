"""An event as a chain of scenes, after Hedblom et al. 2019: a new scene begins whenever an image schema begins to hold or ceases to."""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.image_schemas.schemas import ImageSchema, SourcePathGoal
from kr_systems.knowledge_systems.image_schemas.words import Kind


@dataclass(eq=False, kw_only=True)
class Scene(Statement):
    """The image schemas that hold together, until one of them ends or another begins."""

    number: int
    """From 0."""
    words: str
    schemas: list[ImageSchema] = field(default_factory=list)
    """All that hold in it, movements included.  A schema that lasts for several scenes is the same object in all of them."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @property
    def begins(self) -> list[ImageSchema]:
        """What is new in it.  In the first scene that is everything."""
        return [each for each in self.schemas if each.begins == self.number]

    @property
    def relations(self) -> list[ImageSchema]:
        return [each for each in self.schemas if not isinstance(each, SourcePathGoal)]

    @property
    def movements(self) -> list[SourcePathGoal]:
        return [each for each in self.schemas if isinstance(each, SourcePathGoal)]

    def __str__(self) -> str:
        return f"{self.number + 1}. {self.words}: {', '.join(map(str, self.schemas))}"


@dataclass(eq=False, kw_only=True)
class Event(Statement):
    """Something that happens, as the scenes that it consists of."""

    name: str
    participants: dict[str, typing.Any]
    """By the names that the model uses: the thing itself, if the caller said what it is, and else the name again."""
    kinds: dict[str, Kind]
    scenes: list[Scene] = field(default_factory=list)
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)
    description: typing.Any = field(default=None, repr=False)
    """The answer of a model that it was made from, to tell it from a later one."""

    @property
    def schemas(self) -> list[ImageSchema]:
        """Every image schema of the event once, in the order in which they begin."""
        return [*dict.fromkeys(schema for scene in self.scenes for schema in scene.schemas)]

    @property
    def lost(self) -> list[ImageSchema]:
        """What holds in the first scene and not in the last."""
        return _only_in(self.scenes[0], self.scenes[-1])

    @property
    def gained(self) -> list[ImageSchema]:
        """What holds in the last scene and not in the first."""
        return _only_in(self.scenes[-1], self.scenes[0])

    @property
    def everything(self) -> list[Statement]:
        return [self, *self.scenes, *self.schemas]

    def __str__(self) -> str:
        return "\n".join([self.name, *map(str, self.scenes)])


def _only_in(scene: Scene, other: Scene) -> list[ImageSchema]:
    """What ended in between and began again is so in both."""
    there = {(type(each), each.named) for each in other.relations}
    return [each for each in scene.relations if (type(each), each.named) not in there]
