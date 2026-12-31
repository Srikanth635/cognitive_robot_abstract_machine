"""
The base class of every frame, and how sure one is of what its slots hold.
"""

from __future__ import annotations

import enum
import inspect
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.values import Quantity, typed


class Status(enum.Enum):
    UNKNOWN = "unknown"
    DEFAULT = "default"
    INFERRED = "inferred"
    """Expected as the effect of an action."""
    STATED = "stated"
    OBSERVED = "observed"


@dataclass(frozen=True, kw_only=True)
class Belief:
    status: Status
    confidence: float = 1.0


@dataclass(kw_only=True, eq=False)
class Frame:
    """
    A stereotype.  The class says what is typical, an instance is one thing in one task.
    Slots are plain attributes, and :attr:`beliefs` says why each holds its value.
    """

    shares: typing.ClassVar[tuple[str, ...]] = ()
    """For parts of things: slots that are the same terminals as those of the whole, whatever they hold."""

    beliefs: dict[str, Belief] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        for kind in self.lineage():
            for name, slot in own_slots(kind).items():
                if name not in self.beliefs:
                    setattr(self, name, typed(name, getattr(self, name), slot.unit))
                    known = getattr(self, name) is not None
                    self.beliefs[name] = Belief(
                        status=Status.DEFAULT if known else Status.UNKNOWN, confidence=slot.confidence
                    )

    @classmethod
    def lineage(cls) -> list[type[Frame]]:
        """The class and the frame classes it inherits from, most specific first."""
        return [c for c in cls.__mro__ if issubclass(c, Frame) and c is not Frame]

    @classmethod
    def description(cls) -> str:
        return inspect.cleandoc(cls.__doc__ or "")

    @property
    def kind(self) -> str:
        return type(self).__name__

    def believe(self, name: str, value: Value | Frame | None, status: Status, confidence: float = 1.0) -> None:
        setattr(self, name, self._typed(name, value))
        self.beliefs[name] = Belief(status=status, confidence=confidence)

    def _typed(self, name: str, value: typing.Any) -> typing.Any:
        """What somebody saw is a bare number, and a mass here if the slot is for that."""
        if isinstance(value, Quantity) or not isinstance(value, (float, str)):
            return value
        held = getattr(self, name, None)
        declared = next((own_slots(kind)[name] for kind in self.lineage() if name in own_slots(kind)), None)
        return typed(name, value, held.unit if isinstance(held, Quantity) else declared.unit if declared else None)

    def observe(self, name: str, value: Value | Frame) -> None:
        """Replace whatever was assumed by what was seen."""
        self.believe(name, value, Status.OBSERVED)

    def infer(self, name: str, value: Value | Frame) -> None:
        """Take over what an action should have brought about."""
        self.believe(name, value, Status.INFERRED)

    def is_assumed(self, name: str) -> bool:
        """Whether a slot is empty or holds no more than a default."""
        return self.beliefs[name].status in (Status.UNKNOWN, Status.DEFAULT)

    def assume(self, slot: Slot, value: Value | Frame | None) -> None:
        """Take over a default, unless something better is known already."""
        if slot.name in self.beliefs and not self.is_assumed(slot.name):
            return
        status = Status.UNKNOWN if value is None else Status.DEFAULT
        self.believe(slot.name, value, status, slot.confidence)


class UnknownValue(Exception):
    """Raised by a :class:`View` when a condition needs a slot nobody can fill yet."""


@dataclass(frozen=True, kw_only=True)
class Reading:
    """One slot a condition looked at."""

    frame: Frame
    name: str

    @property
    def belief(self) -> Belief | None:
        return self.frame.beliefs.get(self.name)

    def __str__(self) -> str:
        return f"{self.frame.kind}.{self.name}"


class View:
    """
    Stands in for a frame while a condition is evaluated, and notes every slot it reads.

    That is how a plain method such as ``return self.target.weight <= self.robot.payload``
    can tell that it cannot be decided yet, or which guess it rests on.  Computed
    properties are evaluated on the view as well, so what they depend on is noted too.
    """

    def __init__(self, frame: Frame, readings: list[Reading]):
        self._frame = frame
        self._readings = readings

    def __getattr__(self, name: str) -> typing.Any:
        attribute = getattr(type(self._frame), name, None)
        if isinstance(attribute, property):
            value = attribute.fget(self)
        elif callable(attribute):
            return attribute.__get__(self)
        else:
            value = getattr(self._frame, name)
            self._readings.append(Reading(frame=self._frame, name=name))
        if value is None:
            raise UnknownValue(name)
        return View(value, self._readings) if isinstance(value, Frame) else value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, View) and self._frame is other._frame

    def __hash__(self) -> int:
        return hash(id(self._frame))
