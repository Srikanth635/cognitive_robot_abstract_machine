"""
From which number on a word applies, such as "heavy" from 1.5 kg.  Causal models speak in words, and the digital twin and the robot in numbers, all in the units of the SI.

Where one word ends and the next begins is nothing that anybody measured.  A model said it, as it said the causes, so what is read in this way rests on its word too.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

from typing_extensions import TYPE_CHECKING, Any, Self

from kr_systems.knowledge_systems.causal.words import CausalError

if TYPE_CHECKING:
    from kr_systems.knowledge_systems.causal.causal_model import CausalVariable


# %% what there are numbers for


class Quantity(enum.StrEnum):
    """What can be measured of a thing, or set by whoever acts, with its unit.  A mere number has none."""

    MASS = "mass", "kg"
    FRICTION = "friction", ""
    """The friction coefficient of the surface."""
    SLENDERNESS = "slenderness", ""
    """How many times as high as wide it is."""
    TILT = "tilt", "rad"
    AMOUNT_INSIDE = "amount inside", "m³"
    ROOM_INSIDE = "room inside", "m³"
    """How much still goes into it."""
    OPENING_WIDTH = "opening width", "m"
    BRITTLENESS = "brittleness", ""
    """1 for what is brittle, and 0 for what is not."""
    SOFTNESS = "softness", ""
    """1 for what a firm grip dents or crushes, and 0 for what it does not."""
    LOOSE_CONTENTS = "loose contents", ""
    """1 for what is open and has something in it that can spill, and 0 for what has not."""
    FINGER_PRESS = "finger press", "N"
    """How hard each finger presses."""
    TURNING_SPEED = "turning speed", "rad/s"
    """How fast the hand turns what it holds."""
    LOWERING_SPEED = "lowering speed", "m/s"
    CARRYING_SPEED = "carrying speed", "m/s"
    CLEARANCE_OF_THE_BASE = "clearance of the base", "m"
    """How much further away than it has to the base stays from obstacles."""
    DISTANCE_TO_OTHERS = "distance to others", "m"
    """How far away from other things the hand and what it holds stay."""

    unit: str
    """What it is measured in, in the SI."""

    def __new__(cls, words: str, unit: str) -> Self:
        """:return: The word, with its unit beside it."""
        member = str.__new__(cls, words)
        member._value_, member.unit = words, unit
        return member


# %% from numbers to words and back


@dataclass(frozen=True, kw_only=True)
class Interval:
    """The numbers that a word stands for."""

    least: float
    """The first number for which it applies."""
    below: float
    """The first number for which another word applies, or infinity."""

    def holds(self, *, number: float) -> bool:
        """Whether the word applies to a number."""
        return self.least <= number < self.below


@dataclass(frozen=True, kw_only=True)
class Limits:
    """Between which numbers it goes well with one thing, such as how hard it has to be pressed and how hard it may be."""

    borne: float
    """More than that does harm.  Infinity if nothing does."""
    needed: float | None = None
    """Less than that is too little.  None if nothing is."""
    said_by: str | None = None
    """The model whose word they rest on, or None if they rest on none."""


@dataclass(frozen=True, kw_only=True)
class Scale:
    """What the values of one variable mean in numbers."""

    quantity: Quantity
    """What is measured."""
    starts: Mapping[str, float]
    """From which number on each value applies.  A value that no number shows is left out."""
    said_by: str
    """The model that gave the numbers."""

    def __post_init__(self) -> None:
        """:raises CausalError: if two values begin at the same number, so that nobody could tell them apart."""
        if len({*self.starts.values()}) < max(len(self.starts), 2):
            raise CausalError(f"A scale needs two values at least, each from another number on, and not {dict(self.starts)}.")

    @property
    def intervals(self) -> dict[str, Interval]:
        """What each value stands for, the lowest numbers first."""
        ordered = sorted(self.starts.items(), key=lambda each: each[1])
        ends = [start for _, start in ordered[1:]] + [math.inf]
        return {value: Interval(least=start, below=end) for (value, start), end in zip(ordered, ends, strict=True)}

    def capped(self, *, limits: Limits) -> Self:
        """:return: The same words for this thing: the highest one from what it does not bear any more, and no later than before."""
        highest = max(self.starts, key=self.starts.__getitem__)
        above_the_lowest = math.nextafter(min(self.starts.values()), math.inf)  # so that the lowest word stays, even if nothing is borne
        too_much = max(min(limits.borne, self.starts[highest]), above_the_lowest)
        starts = {value: start for value, start in self.starts.items() if start < too_much}
        return replace(self, starts=starts | {highest: too_much}, said_by=limits.said_by or self.said_by)

    def fitted(self, *, enough: str, limits: Limits) -> Self:
        """
        :param enough: The value from which on it is enough for the thing that it is about.
        :return: The same words for this thing: that value from what it needs, and the highest one from what it does not bear any more.
        """
        highest = max(self.starts, key=self.starts.__getitem__)
        too_much = limits.needed if enough == highest else limits.borne
        starts = {value: start for value, start in self.starts.items() if start < min(limits.needed, too_much) and value != enough}
        if limits.needed < too_much:
            starts[enough] = limits.needed
        return replace(self, starts=starts | {highest: too_much}, said_by=limits.said_by or self.said_by)

    def word_for(self, *, number: float) -> str:
        """What a number is called.  Below the lowest start it is the same as there."""
        intervals = self.intervals
        return next((value for value, interval in intervals.items() if interval.holds(number=number)), next(iter(intervals)))

    def __str__(self) -> str:
        """Each value with the number from which it applies."""
        unit = f" {self.quantity.unit}" if self.quantity.unit else ""
        return ", ".join(f"{value} from {interval.least:g}{unit}" for value, interval in self.intervals.items())


@dataclass(frozen=True, kw_only=True)
class Reading:
    """The value of a variable this time, as somebody said it in numbers."""

    variable: CausalVariable
    """What it is the value of."""
    number: float
    """In the unit of the scale."""
    source: str
    """Who said the number, such as the digital twin."""
    scale: Scale
    """What turns the number into a word."""

    @property
    def value(self) -> str:
        """The same in the word of the variable."""
        return self.scale.word_for(number=self.number)

    def __str__(self) -> str:
        """The value, the number behind it, and who said that."""
        return " ".join([f"{self.variable} is {self.value}:", f"{self.number:.3g}", self.scale.quantity.unit, f"says {self.source}"])


def readable_scales(*, entry: Mapping[str, Any] | None) -> dict[str, Scale]:
    """
    :param entry: what is kept of one action, or None if nobody gave numbers for it.
    :return: the scales by the names of the variables.
    """
    if entry is None:
        return {}
    return {
        name: Scale(quantity=Quantity(each["quantity"]), starts={value: float(start) for value, start in each["from"].items()}, said_by=entry["model"])
        for name, each in entry["answer"].items()
    }
