"""
The similarity network: for a frame, the ones nearest to it, each with what would speak for it.  A thing that is like a
cup but for its handle may be a glass.  Most of this follows from the frames themselves.  What somebody said, and what
turned out when a thing was recognised, goes first.
"""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.matching import Difference
from kr_systems.knowledge_systems.frames.knowledge.recognition import Appearance, FrameMatcher

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

LOOKS = ("width", "height", "weight", "has_handle", "form", "material")
"""What two frames are compared by, which is what a camera and a hand can tell."""


@dataclass(frozen=True, kw_only=True)
class Neighbour:
    """Another frame to try if this one does not fit."""

    kind: str
    differences: tuple[Difference, ...]
    """What a thing would be like, against what this frame expects.  Empty if the two can hardly be told apart."""
    basis: str
    """experience, advice (somebody said so) or comparison (of the two frames)."""


@dataclass(kw_only=True)
class Similarities:
    knowledge: KnowledgeBase
    context: str | None = None

    def __post_init__(self) -> None:
        self._matcher = FrameMatcher(knowledge=self.knowledge)

    def of(self, kind: str) -> tuple[Neighbour, ...]:
        """The nearest frames for things, each once, best founded first."""
        if not issubclass(self.knowledge.kind(kind), Item):
            return ()
        found: dict[str, Neighbour] = {}
        for neighbour in (*self._from_experience(kind), *self._from_advice(kind), *self._compared(kind)):
            found.setdefault(neighbour.kind, neighbour)
        return tuple(found.values())[: self.knowledge.settings.recognising.neighbours]

    def _from_experience(self, kind: str) -> Iterator[Neighbour]:
        for link in self.knowledge.similarities:
            if link.kind == kind and self._is_thing(link.instead):
                yield Neighbour(kind=link.instead, differences=link.differences, basis="experience")

    def _from_advice(self, kind: str) -> Iterator[Neighbour]:
        for advice in self.knowledge.advice:
            if advice.kind == kind and self._is_thing(advice.instead):
                difference = Difference(slot=advice.slot, direction=advice.direction)
                yield Neighbour(kind=advice.instead, differences=(difference,), basis="advice")

    def _compared(self, kind: str) -> list[Neighbour]:
        """What a usual thing of another kind would look like to somebody who takes it for one of this kind."""
        frame, near = self.knowledge.kind(kind), []
        if not self._matcher.has_looks(kind):
            return []
        for other in self.knowledge.kinds:
            is_relevant = issubclass(other, Item) and not issubclass(frame, other)
            if not is_relevant or not self._matcher.has_looks(other.__name__):
                continue
            fit = self._matcher.fit(kind, Appearance(features=self._usual_looks(other), context=self.context))
            if fit.distance <= self.knowledge.settings.recognising.near:
                near.append((round(fit.distance, 6), other.__name__, fit.differences))
        return [Neighbour(kind=name, differences=unlike, basis="comparison") for _, name, unlike in sorted(near)]

    def _usual_looks(self, kind: type[Entity]) -> dict[str, Value]:
        slots = self.knowledge.slots(kind, self.context)
        return {name: slots[name].typical for name in LOOKS if name in slots and slots[name].typical is not None}

    def _is_thing(self, name: str) -> bool:
        return self.knowledge.knows(name) and self.knowledge.is_kind_of(name, Item.__name__)
