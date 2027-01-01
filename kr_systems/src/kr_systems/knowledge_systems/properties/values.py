"""
What a property can hold: quantities with a unit, words from a list, yes or no, or what nobody has said.  They behave like those of the
frame generator, so a query is written the same way for both, but nothing is imported from there.  What is not known comes from the core.
"""

from __future__ import annotations

import enum
import typing

from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, DoesNotApply, KnowledgeError, NotKnown


class PropertyError(KnowledgeError):
    """Something is wrong with what somebody asked or said."""


class NoSuchName(PropertyError, LookupError):
    """
    Somebody asked for something that does not exist, most likely with a slip in the spelling.  It is no ``AttributeError``, since a
    query passes over these without a word.
    """


class NotComparable(PropertyError, TypeError):
    """Two quantities of different sorts, such as a weight and a length, were compared."""


# Quantities --------------------------------------------------------------------------------------


class Quantity(float):
    """
    A number with its unit.  As a number it is what is typical, or what the world says.

    ``Mass(0.3, low=0.15, high=0.7) < 0.5`` compares with a number in the same unit.
    """

    UNIT: typing.ClassVar[str] = ""
    IN_SI: typing.ClassVar[float] = 1.0
    """What a number is multiplied by for the SI unit, in which the semantic digital twin has everything."""

    low: float | NotKnown
    """Nearly all are not below this, if somebody said so."""
    high: float | NotKnown

    def __new__(cls, typical: float, low: float | None = None, high: float | None = None) -> typing.Self:
        made = super().__new__(cls, typical)
        made.low, made.high = (NOT_KNOWN if end is None or end is NOT_KNOWN else float(end) for end in (low, high))
        return made

    def __getnewargs__(self) -> tuple[typing.Any, ...]:
        return float(self), self.low, self.high

    @classmethod
    def from_si(cls, number: float, low: float | None = None, high: float | None = None) -> typing.Self:
        """What the semantic digital twin says in metres, kilograms and so on."""
        return cls(*(None if each is None else round(each / cls.IN_SI, 6) for each in (number, low, high)))

    @property
    def unit(self) -> str:
        return self.UNIT

    @property
    def typical(self) -> float:
        return float(self)

    @property
    def si(self) -> float:
        return float(self) * self.IN_SI

    def times(self, factor: float) -> typing.Self:
        """The same with everything that much larger."""
        ends = (None if end is NOT_KNOWN else float(end) * factor for end in (self.low, self.high))
        return type(self)(float(self) * factor, *ends)

    def in_words(self) -> str:
        """With its unit, such as ``0.35 kg``."""
        return f"{float(self):.3g} {self.UNIT}".rstrip()

    def _number(self, other: typing.Any) -> typing.Any:
        if isinstance(other, Quantity):
            if type(other) is not type(self):
                raise NotComparable(f"{self!r} and {other!r} cannot be compared.")
            return float(other)
        return other

    def __eq__(self, other: object) -> bool:
        return (not isinstance(other, Quantity) or type(other) is type(self)) and float(self) == other

    def __ne__(self, other: object) -> bool:
        """What is not known is different as well."""
        return not self == other

    def __lt__(self, other: typing.Any) -> bool:
        return float(self) < self._number(other)

    def __le__(self, other: typing.Any) -> bool:
        return float(self) <= self._number(other)

    def __gt__(self, other: typing.Any) -> bool:
        return float(self) > self._number(other)

    def __ge__(self, other: typing.Any) -> bool:
        return float(self) >= self._number(other)

    __hash__ = float.__hash__

    def __str__(self) -> str:
        return self.in_words()

    def __repr__(self) -> str:
        ends = "".join(
            f", {name}={end:.4g}" for name, end in (("low", self.low), ("high", self.high)) if end is not NOT_KNOWN
        )
        return f"{type(self).__name__}({float(self):.4g}{ends})"


class Mass(Quantity):
    UNIT = "kg"


class Length(Quantity):
    UNIT = "mm"
    IN_SI = 0.001


class Volume(Quantity):
    UNIT = "ml"
    IN_SI = 1e-6


class Density(Quantity):
    UNIT = "kg/l"
    IN_SI = 1000.0


class Ratio(Quantity):
    """A plain number, such as how many times as high as wide something is, or which part of it is full."""


# Words from a list -------------------------------------------------------------------------------


class Word(enum.StrEnum):
    """
    A word from a list.  It is an error to compare it with a word that is not in the list, since that would find nothing without telling
    why.
    """

    def __eq__(self, other: object) -> bool:
        if type(other) is str and other not in {str(word) for word in type(self)}:
            words = ", ".join(str(word) for word in type(self))
            raise NoSuchName(f"There is no {type(self).__name__.lower()} {other!r}, only {words}.")
        return str(self) == other

    def __ne__(self, other: object) -> bool:
        """What is not known is different as well."""
        return not self == other

    __hash__ = str.__hash__


class Colour(Word):
    """The most striking colour of something."""

    WHITE = "white"
    BLACK = "black"
    GREY = "grey"
    SILVER = "silver"
    BROWN = "brown"
    BEIGE = "beige"
    RED = "red"
    ORANGE = "orange"
    YELLOW = "yellow"
    GREEN = "green"
    TURQUOISE = "turquoise"
    BLUE = "blue"
    PURPLE = "purple"
    PINK = "pink"
    CLEAR = "clear"
    """One can see through it."""


class Finish(Word):
    """How a surface looks."""

    SHINY = "shiny"
    MATT = "matt"


class Form(Word):
    """What something roughly is as a solid."""

    CYLINDER = "cylinder"
    BOX = "box"
    BOWL = "bowl"
    DISC = "disc"
    BALL = "ball"
    BAR = "bar"
    SLAB = "slab"


class OpenAt(Word):
    """The side on which one can get at the inside of something."""

    TOP = "top"
    SIDE = "side"
    NONE = "none"


class Matter(Word):
    SOLID = "solid"
    LIQUID = "liquid"
    PASTE = "paste"
    """Soft and without a shape of its own, but it does not run, such as butter or dough."""
    POWDER = "powder"
    """Dry and loose.  It can be poured, such as salt or flour."""


class Care(Word):
    """What a careful person does so that nothing goes wrong.  These are words on purpose: what they mean in newtons or metres per second
    is up to the robot."""

    GENTLY = "gently"
    SLOWLY = "slowly"
    UPRIGHT = "upright"
    AWAY_FROM_THE_EDGE = "away from the edge"
    ONLY_LET_GO_WHEN_IT_STANDS = "only let go when it stands"
    WHERE_IT_CANNOT_ROLL = "where it cannot roll"
    BY_THE_HANDLE = "by the handle"
    AWAY_FROM_PEOPLE = "away from people"
    WITH_LITTLE_WATER = "with little water"


__all__ = [
    "DOES_NOT_APPLY", "NOT_KNOWN", "Care", "Colour", "Density", "DoesNotApply", "Finish", "Form", "Length", "Mass", "Matter", "NoSuchName",
    "NotComparable", "NotKnown", "OpenAt", "PropertyError", "Quantity", "Ratio", "Volume", "Word",
]  # fmt: skip
