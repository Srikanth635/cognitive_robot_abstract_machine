"""
Parts of things, which are frames of their own: a jar has a slot for its cap, and what fills it is a screw
cap, with slots of its own.  What is learned about screw caps then holds for everything that has one.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import HasOpenState
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, slot


@dataclass(kw_only=True, eq=False)
class Part(Entity):
    """Something that is fixed to a thing, and goes where that goes."""

    whole: Entity | None = field(default=None, init=False, repr=False)
    """What it is a part of."""
    name: str = field(default="", init=False, repr=False)
    """The slot of the whole that it fills."""

    @property
    def label(self) -> str:
        return self.individual or part_label(self.whole.label if self.whole else self.kind, self.name)


@dataclass(kw_only=True, eq=False)
class Closure(Part, HasOpenState):
    """What keeps a thing shut, and is turned to open it."""

    shares: typing.ClassVar[tuple[str, ...]] = ("open",)

    open: bool | None = slot()


@dataclass(kw_only=True, eq=False)
class ScrewCap(Closure):
    """A cap or lid with a thread, as on bottles, cartons and jars."""


PARTS: tuple[type[Part], ...] = (Part, Closure, ScrewCap)


@dataclass(frozen=True, kw_only=True)
class PartOf:
    """A slot of a kind of thing that is filled by a part of it."""

    name: str = documented("snake_case, what it is to the whole.")
    kind: str = documented("The class of the part, a kind of Part.")
    confidence: float = documented("0 to 1, how often such a thing has one.")

    @property
    def slot(self) -> Slot:
        return Slot(name=self.name, typical=self.kind, confidence=self.confidence, is_part=True)


def part_label(whole: str, name: str) -> str:
    """What a part goes by as long as nobody has given it a name."""
    return f"{whole}'s {name}"
