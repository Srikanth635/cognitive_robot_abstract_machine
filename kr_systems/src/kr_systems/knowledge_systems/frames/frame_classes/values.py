"""
What slots hold: quantities, words from a list, and words that stand for a frame.

A :class:`Mass` or a :class:`Length` is a number that knows its unit and what is usual, so it can be compared with a bare number in
that unit and with others of its sort, but not with something else.  :class:`Colour` and the like are enumerations of the words that
exist.  All of them can be used wherever a plain number or word can, and are saved as these.  What is not known is the same in all systems, so it
comes from the core.
"""

from __future__ import annotations

import enum
import operator
import typing

from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, DoesNotApply, NotKnown

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name

__all__ = [
    "DOES_NOT_APPLY", "NOT_KNOWN", "Care", "Colour", "Density", "DoesNotApply", "Duration", "Finish", "Form", "FrameWord", "Length", "Mass",
    "MaterialWord", "NotComparable", "NotKnown", "OpenAt", "OrderedWord", "QUANTITIES", "Quantity", "SORT_OF", "Span", "Temperature", "Texture",
    "VesselWord", "Volume", "WORDS", "choices", "plain", "typed",
]  # fmt: skip

Span = tuple[float, float]
"""The least and the most."""


class NotComparable(FrameError, TypeError):
    """Two quantities of different sorts, such as a weight and a length, were compared."""


# Quantities --------------------------------------------------------------------------------------


class Quantity(float):
    """
    A number with its unit.  As a number it is what is typical, or what was measured.

    ``Mass(0.3, low=0.15, high=0.7) < 0.5`` compares with a number in the same unit.
    """

    UNITS: typing.ClassVar[dict[str, tuple[float, float]]] = {}
    """The units it can be in, the usual one first: what a number is multiplied by for the SI unit, and what is added then."""

    unit: str
    low: float | NotKnown
    """Nearly all are not below this, if somebody said so."""
    high: float | NotKnown
    """Nearly all are not above this, if somebody said so."""

    def __new__(
        cls, typical: float, low: float | None = None, high: float | None = None, unit: str | None = None
    ) -> typing.Self:
        made = super().__new__(cls, typical)
        made.unit = unit if unit is not None else next(iter(cls.UNITS), "")
        if cls.UNITS and made.unit not in cls.UNITS:
            raise ValueError(f"A {cls.__name__} is in {' or '.join(cls.UNITS)}, and not in {made.unit}.")
        made.low, made.high = (NOT_KNOWN if end is None or end is NOT_KNOWN else float(end) for end in (low, high))
        return made

    def __getnewargs__(self) -> tuple[typing.Any, ...]:
        return float(self), self.low, self.high, self.unit

    def in_words(self) -> str:
        """With its unit, such as ``0.3 kg``."""
        return f"{float(self):g} {self.unit}".rstrip()

    @property
    def typical(self) -> float:
        return float(self)

    @property
    def si(self) -> float:
        """The same in the unit of the SI, such as metres, in which the semantic digital twin has everything."""
        factor, added = self.UNITS.get(self.unit, (1.0, 0.0))
        return float(self) * factor + added

    def _both(self, other: object) -> tuple[float, float]:
        """Itself and something else as numbers that can be compared."""
        if not isinstance(other, Quantity) or (type(self), self.unit) == (type(other), other.unit):
            return float(self), other if not isinstance(other, Quantity) else float(other)
        if type(self) is not type(other) or not self.UNITS:
            raise NotComparable(f"{self!r} and {other!r} cannot be compared.")
        return self.si, other.si

    def __eq__(self, other: object) -> bool:
        try:
            one, two = self._both(other)
        except NotComparable:
            return False
        return one == two

    def __ne__(self, other: object) -> bool:
        """What is not known is different as well."""
        return not self == other

    def __lt__(self, other: typing.Any) -> bool:
        one, two = self._both(other)
        return one < two

    def __le__(self, other: typing.Any) -> bool:
        one, two = self._both(other)
        return one <= two

    def __gt__(self, other: typing.Any) -> bool:
        one, two = self._both(other)
        return one > two

    def __ge__(self, other: typing.Any) -> bool:
        one, two = self._both(other)
        return one >= two

    __hash__ = float.__hash__

    def __str__(self) -> str:
        return float.__repr__(self)

    def __repr__(self) -> str:
        ends = "".join(
            f", {name}={end:g}" for name, end in (("low", self.low), ("high", self.high)) if end is not NOT_KNOWN
        )
        is_usual = self.unit == next(iter(self.UNITS), "")
        return f"{type(self).__name__}({float(self):g}{ends}{'' if is_usual else f', unit={self.unit!r}'})"


class Mass(Quantity):
    UNITS: typing.ClassVar = {"kg": (1.0, 0.0)}


class Length(Quantity):
    UNITS: typing.ClassVar = {"mm": (0.001, 0.0)}


class Volume(Quantity):
    UNITS: typing.ClassVar = {"ml": (1e-6, 0.0)}


class Density(Quantity):
    UNITS: typing.ClassVar = {"kg/l": (1000.0, 0.0)}


class Temperature(Quantity):
    UNITS: typing.ClassVar = {"°C": (1.0, 273.15)}


class Duration(Quantity):
    """How long something takes or lasts.  One in minutes can be compared with one in days."""

    UNITS: typing.ClassVar = {
        "s": (1.0, 0.0), "min": (60.0, 0.0), "h": (3600.0, 0.0), "days": (86400.0, 0.0), "weeks": (604800.0, 0.0),
        "months": (2629800.0, 0.0), "years": (31557600.0, 0.0),
    }  # fmt: skip


QUANTITIES: tuple[type[Quantity], ...] = (Mass, Length, Volume, Density, Temperature, Duration)
SORT_OF: dict[str, type[Quantity]] = {unit: sort for sort in QUANTITIES for unit in sort.UNITS}
"""By the unit, what sort of quantity it is.  Any other unit makes a plain :class:`Quantity`."""


# Words from a list -------------------------------------------------------------------------------


class Colour(enum.StrEnum):
    """The most striking colour of something."""

    WHITE = "white"
    BLACK = "black"
    GREY = "grey"
    SILVER = "silver"
    GOLD = "gold"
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


class Form(enum.StrEnum):
    """What something roughly is as a solid.  See ``looks.py`` for the outlines."""

    CYLINDER = "cylinder"
    CONE = "cone"
    BOX = "box"
    BOWL = "bowl"
    DISC = "disc"
    BALL = "ball"
    OVAL = "oval"
    BAR = "bar"


class Finish(enum.StrEnum):
    """How a surface looks."""

    SHINY = "shiny"
    MATT = "matt"
    TRANSPARENT = "transparent"


class OpenAt(enum.StrEnum):
    """The side on which one can get at the inside of something."""

    TOP = "top"
    SIDE = "side"
    BOTTOM = "bottom"
    NONE = "none"


class Texture(enum.StrEnum):
    """How a substance feels and moves."""

    THIN = "thin"
    THICK = "thick"
    SOFT = "soft"
    HARD = "hard"
    LOOSE = "loose"
    GRAINY = "grainy"
    POWDERY = "powdery"
    CRUNCHY = "crunchy"


class OrderedWord(enum.StrEnum):
    """Words that go from less to more, in the order in which they are written down, so they can be compared like numbers."""

    @property
    def rank(self) -> int:
        return list(type(self)).index(self)

    def _compared(self, other: object, holds: typing.Callable[[int, int], bool]) -> bool:
        if not isinstance(other, str) or other not in tuple(type(self)):
            return NotImplemented
        return holds(self.rank, type(self)(other).rank)

    def __lt__(self, other: object) -> bool:
        return self._compared(other, operator.lt)

    def __le__(self, other: object) -> bool:
        return self._compared(other, operator.le)

    def __gt__(self, other: object) -> bool:
        return self._compared(other, operator.gt)

    def __ge__(self, other: object) -> bool:
        return self._compared(other, operator.ge)


class Care(OrderedWord):
    """How careful one usually is with something, so that neither it nor whoever does it comes to harm."""

    LITTLE = "little"
    SOME = "some"
    MUCH = "much"


# Words that stand for a frame --------------------------------------------------------------------


class FrameWord(str):
    """A word that there is a frame for, or could be."""

    __slots__ = ()

    @property
    def frame_name(self) -> str:
        """What that frame is called."""
        return class_name(self)


class VesselWord(FrameWord):
    """What something comes in, such as ``carton`` for the frame ``Carton``."""

    __slots__ = ()


class MaterialWord(FrameWord):
    """What something is made of, such as ``glass`` for the frame ``GlassMaterial``."""

    __slots__ = ()

    @property
    def frame_name(self) -> str:
        return "".join(part.capitalize() for part in self.replace("_", " ").split()) + "Material"


WORDS: dict[str, type[enum.StrEnum] | type[FrameWord]] = {
    "colour": Colour,
    "form": Form,
    "finish": Finish,
    "open_at": OpenAt,
    "texture": Texture,
    "material": MaterialWord,
    "kept_in": VesselWord,
    "washing_care": Care,
}
"""For every slot that holds a word, the type of that.  It is the same wherever a slot of that name occurs."""


def choices(slot: str) -> tuple[str, ...]:
    """The words that a slot can hold, or nothing if there is no list of them."""
    sort = WORDS.get(slot)
    return tuple(sort) if sort and issubclass(sort, enum.Enum) else ()


def typed(slot: str, value: typing.Any, unit: str | None = None, span: Span | None = None) -> typing.Any:
    """
    A plain number or word as what it is in a slot of that name.

    What somebody saw is never refused: a word that is in no list, such as the colour lilac, stays a plain word.
    """
    if value is None or isinstance(value, (bool, Quantity)):
        return value
    if isinstance(value, float) and unit:
        return SORT_OF.get(unit, Quantity)(value, *(span or ()), unit=unit)
    if type(value) is str and (sort := WORDS.get(slot)):
        return sort(value) if not issubclass(sort, enum.Enum) or value in choices(slot) else value
    return value


def plain(value: typing.Any) -> typing.Any:
    """The bare number or word again, as it is saved and given to others."""
    if isinstance(value, Quantity):
        return float(value)
    return str(value) if isinstance(value, str) and type(value) is not str else value
