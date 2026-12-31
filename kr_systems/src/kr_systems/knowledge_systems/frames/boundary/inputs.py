"""
What the generator can be given.  Most inputs are a text.  Readers turn it into the forms in ``requests.py``, and
nothing behind them sees the text.  An :class:`ActionInput` has no words in it and needs no reader.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Input:
    name: typing.ClassVar[str]
    """What this sort of input is called."""

    text: str


@dataclass(frozen=True)
class TextInput(Input):
    """Something somebody said.  Whether it is an instruction, a scenario or an event has to be worked out."""

    name = "text"


@dataclass(frozen=True)
class WorldInput(Input):
    """Nothing is said.  What is going on has to be worked out from the believed world alone."""

    name = "world"

    text: str = ""


@dataclass(frozen=True)
class InstructionInput(Input):
    """What somebody wants done: 'pour the milk into the bowl'."""

    name = "instruction"


@dataclass(frozen=True)
class ScenarioInput(Input):
    """How things are, or what is about to be: 'the table is dirty and two people want breakfast'."""

    name = "scenario"


@dataclass(frozen=True)
class EventInput(Input):
    """What just happened: 'the cup fell off the table'."""

    name = "event"


@dataclass(frozen=True, kw_only=True)
class Filler:
    """What is said to play a role: one entity of the believed world, or anything of a kind."""

    entity: str | None = None
    kind: str | None = None
    """A CamelCase class name.  Not needed for an entity that the believed world has."""

    def __str__(self) -> str:
        return self.entity or f"some {self.kind}"


@dataclass(frozen=True, kw_only=True)
class ActionInput(Input):
    """
    An action that is to be done, with some of its roles left open.  Nothing is said in words, so nothing has to be read:
    whoever has actions of their own, such as a plan executive, translates them into this.
    """

    name = "action"

    text: str = ""
    """What it is called where it comes from.  Only shown."""
    action: str
    """The name of its frame: Pouring."""
    roles: dict[str, Filler] = field(default_factory=dict)
    """What is settled.  Every other role of the frame is open."""
    candidates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For an open role, the entities that it is to be chosen from.  Without them, it can be anything that is in view."""

    def __post_init__(self) -> None:
        if not self.text:
            said = ", ".join(f"{role}={filler}" for role, filler in self.roles.items())
            object.__setattr__(self, "text", f"{self.action}({said})")
