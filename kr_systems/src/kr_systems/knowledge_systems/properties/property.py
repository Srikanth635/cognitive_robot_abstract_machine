"""
One property of one thing: what it holds, how sure that is, where it comes from and why.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

from kr_systems import Evidence, Standing, Statement, Trust

from kr_systems.knowledge_systems.properties.values import DOES_NOT_APPLY, NOT_KNOWN, NotKnown, Quantity, Word

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.things import Thing

Value = bool | Quantity | str | NotKnown


class Layer(Word):
    """The four layers of a thing.  Each follows from the ones before it."""

    VISUAL = "visual"
    GEOMETRICAL = "geometrical"
    PHYSICAL = "physical"
    DISPOSITION = "disposition"


class Origin(Word):
    """Where something comes from, the strongest first."""

    WORLD = "world"
    """The world says so.  That always counts more than anything else here."""
    DERIVED = "derived"
    """It follows from other properties of the same thing, which can be from the world or assumed."""
    ASSUMED = "assumed"
    """It is usual for such things."""
    SUGGESTED = "suggested"
    """A language model said that it is usual for such things."""


@dataclass(frozen=True, kw_only=True)
class Usual(Statement):
    """What is usual for one property of a kind of thing."""

    value: typing.Any = None
    """None if nobody has said."""
    low: float | None = None
    high: float | None = None
    confidence: float = 0.0
    """How many of such things are so, from 0 to 1.  For a quantity, how many are within its range."""
    others: Mapping[str, float] = field(default_factory=dict)
    """Further usual words, and how often each is so."""
    by_material: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    """For a quantity that depends on what the thing is made of: value, low and high for each material."""
    layer: Layer | None = None
    applies: bool = True
    said_by: str | None = None
    """The language model that said so.  None if a person wrote it down here."""
    taken_from: str | None = None
    """The system that it was copied from.  None if it was written down for the properties."""
    share_of_a_model: float = 0.7
    """How much of its confidence counts if a language model said it, since models are sure of nearly everything."""

    @property
    def reliance(self) -> float:
        """How sure one can be of it, from 0 to 1."""
        return self.confidence if self.said_by is None else self.confidence * self.share_of_a_model

    @property
    def chances(self) -> dict[typing.Any, float]:
        return {} if self.value is None else {self.value: self.confidence, **self.others}


NEAR = 0.2
"""How far off a measured number may be, in parts of the one that is stated."""
NEXT_TO_NOTHING = 0.02
"""The same for a number close to 0, in its own unit."""


class NotSaid:
    """The world has not said anything about it."""

    def __repr__(self) -> str:
        return "not said"


NOT_SAID = NotSaid()


def usual(
    value: typing.Any,
    low: float | None = None,
    high: float | None = None,
    *,
    sure: float,
    others: Mapping[str, float] | None = None,
    by_material: Mapping[str, tuple[float, float, float]] | None = None,
) -> typing.Any:
    """A field for something that is usual, such as ``usual(80, 70, 95, sure=0.8)``."""
    said = Usual(value=value, low=low, high=high, confidence=sure, others=others or {}, by_material=by_material or {})
    return dataclasses.field(default=NOT_SAID, metadata={"usual": said})


def nobody_knows(layer: Layer) -> typing.Any:
    """A field for a property of which nothing can be said in general."""
    return dataclasses.field(default=NOT_SAID, metadata={"usual": Usual(layer=layer)})


def does_not_apply() -> typing.Any:
    """A field for a property that makes no sense for such things."""
    return dataclasses.field(default=NOT_SAID, metadata={"usual": Usual(applies=False)})


@dataclass(frozen=True, kw_only=True, repr=False)
class Property(Statement):
    """What is known of one property of one thing."""

    thing: Thing
    name: str
    """What the attribute is called, such as weight."""
    value: typing.Any
    layer: Layer
    origin: Origin | None
    """None if it is not known or does not apply."""
    confidence: float
    """From 0 to 1.  What the world says counts as certain here, since how far to trust the world is not for this system to say."""
    because: str
    """The reason, for people."""
    rests_on: tuple[str, ...] = ()
    """The properties of the same thing that it follows from."""
    chances: Mapping[str, float] = field(default_factory=dict)
    """All usual words, with how often each is so."""
    said_by: str | None = None
    """The language model whose word it rests on, also if it only follows from what that said.  None if it rests on none."""

    evidence: tuple[Evidence, ...] = ()
    """What was observed of it.  See :meth:`~kr_systems.knowledge_systems.properties.asking.Properties.observe`."""

    @property
    def is_known(self) -> bool:
        return not isinstance(self.value, NotKnown)

    def agrees_with(self, observed: typing.Any) -> bool:
        """
        Whether an observation fits: for a quantity, if it is within what is usual, or close to it if nobody said what that is, and for a word, if
        it is one of the usual ones.
        """
        if isinstance(self.value, Quantity):
            near = max(abs(float(self.value)) * NEAR, NEXT_TO_NOTHING)
            low = float(self.value) - near if isinstance(self.value.low, NotKnown) else self.value.low
            high = float(self.value) + near if isinstance(self.value.high, NotKnown) else self.value.high
            return low <= float(observed) <= high
        return observed == self.value or str(observed) in map(str, self.chances)

    @property
    def trust(self) -> Trust:
        """
        As :attr:`~kr_systems.statements.Statement.trust`, but what the world says was seen, as far as is known in a simulation, and what follows from
        others can be relied on no more than the weakest of these.  What is usual of all things of a sort is a guess if a model said that this is one.
        """
        if self.standing is not Standing.OPEN:
            return super().trust
        if self.origin is Origin.WORLD:
            return Trust.SIMULATED
        if self.origin is Origin.ASSUMED and self.thing.sort_said_by is not None:
            return Trust.GUESSED
        return min((super().trust, *(self.thing.properties[name].trust for name in self.rests_on)))

    @property
    def is_assumed(self) -> bool:
        """Whether it rests on anything that is only usual, so that a look at the thing could change it."""
        return self.is_known and self.confidence < 1

    @property
    def unit(self) -> str | None:
        return self.value.unit if isinstance(self.value, Quantity) else None

    def __repr__(self) -> str:
        if not self.is_known:
            return f"{self.thing}.{self.name}: {self.value}"
        return f"{self.thing}.{self.name}: {self.value} ({self.origin}, {self.confidence:.2f}, {self.because})"


__all__ = [
    "DOES_NOT_APPLY", "NOT_KNOWN", "NOT_SAID", "Layer", "NotSaid", "Origin", "Property", "Usual", "Value", "does_not_apply",
    "nobody_knows", "usual",
]  # fmt: skip
