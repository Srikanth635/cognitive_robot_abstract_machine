"""
What is kept of a kind of thing that nobody wrote a class for, and the class made from it.
"""

from __future__ import annotations

import dataclasses
import enum
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, accepted_kind, spanning


class Origin(enum.Enum):
    """Who described a kind."""

    HANDWRITTEN = "handwritten"
    MODEL = "model"
    BORROWED = "borrowed"
    DERIVED = "derived"
    """From what was seen of a more general kind."""
    WORLD_MODEL = "world model"
    """Only from the ontology of the world model: what family it belongs to and how it is built."""


@dataclass(frozen=True, kw_only=True)
class Default:
    value: Value
    confidence: float
    because: str = ""
    """The reason, if one was given."""
    others: tuple[tuple[Value, float], ...] = ()
    """Other usual values with their confidence."""
    least: float | None = documented("Nine out of ten are not below this.", is_optional=True, default=None)
    most: float | None = documented("Nine out of ten are not above this.", is_optional=True, default=None)

    def in_slot(self, slot: Slot, **more: typing.Any) -> Slot:
        """A slot that has this as its default."""
        return dataclasses.replace(
            slot,
            typical=self.value,
            confidence=self.confidence,
            alternatives=self.others,
            span=spanning(self.least, self.most),
            **more,
        )


@dataclass(frozen=True, kw_only=True)
class Description:
    """Everything needed to make a class for a kind nobody wrote one for."""

    name: str
    parent: str
    summary: str
    origin: Origin
    defaults: dict[str, Default] = field(default_factory=dict)
    serves: tuple[str, ...] = ()
    """What it is good for, so that one thing can stand in for another."""
    applicable_states: tuple[str, ...] = ()
    """Which states apply to it, besides what is inherited: names of classes in ``applicable_states.py``, such as HasOpenState."""
    parts: tuple[PartOf, ...] = ()
    """What it is made of, as far as that matters.  Inherited like everything else."""
    traits: tuple[Trait, ...] = ()
    """What people know about it besides."""
    topics: tuple[str, ...] = ()
    """What was asked for one by one, if it was."""
    formerly: tuple[str, ...] = ()
    """Parents that turned out not to fit, oldest first.  It never goes back to one of them."""
    why_here: str = ""
    """What speaks for this parent if there seems to be a closer one, or if it is like nothing else that is known."""

    def make_class(self, parent: type[Entity]) -> type[Entity]:
        """A dataclass like the hand-written ones, with the parent's fields specialised."""
        inherited = {f.name: f for f in dataclasses.fields(parent)}
        fields = []
        for name, default in self.defaults.items():
            slot = default.in_slot(inherited[name].metadata["slot"])
            kind = accepted_kind(parent, name)
            start = None if issubclass(kind, Frame) else default.value  # see slots.slot
            fields.append((name, kind | None, field(default=start, metadata={"slot": slot})))
        for part in self.parts:
            fields.append((part.name, Part | None, field(default=None, metadata={"slot": part.slot})))
        namespace = {"__doc__": self.summary} | ({"serves": self.serves} if self.serves else {})
        new = [
            APPLICABLE_STATES[name]
            for name in self.applicable_states
            if not issubclass(parent, APPLICABLE_STATES[name])
        ]
        return dataclasses.make_dataclass(
            self.name, fields, bases=(parent, *new), namespace=namespace, kw_only=True, eq=False
        )


@dataclass(frozen=True, kw_only=True)
class Usual:
    """What plays a role that an instruction leaves open: milk is poured from the carton."""

    action: str
    role: str
    given: dict[str, str]
    """The roles the instruction did fill."""
    filler: str
