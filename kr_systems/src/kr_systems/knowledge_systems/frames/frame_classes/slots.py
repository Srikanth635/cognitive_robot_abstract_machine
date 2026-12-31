"""
Slots: ordinary dataclass fields that also say how sure one can be of their default.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.values import Span, plain, typed

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame

Value = bool | float | str
"""A quantity, a word or yes or no, as in ``values.py``, or the name of a kind of frame."""


@dataclass(frozen=True, kw_only=True)
class Slot:
    """What is typical of one field of a frame class."""

    name: str = ""
    typical: Value | None = None
    confidence: float = 0.0
    unit: str | None = None
    transient: bool = False
    """It only describes the moment, such as being held, so there is nothing to learn."""
    critical: bool = False
    """A wrong value could cause damage."""
    varies: bool = False
    """It is different from one day to the next, like the place of a cup and unlike its width."""
    yes_or_no: bool = False
    """For learned slots, which have no annotation: a truth value, not a number."""
    is_background: bool = False
    """It is known besides, and need not be of use for anything."""
    is_sign: bool = False
    """It is out of the ordinary if this is true, so it tells something about what is going on."""
    is_text: bool = False
    """For background: a word such as glass, and not the name of a kind."""
    origin: str = ""
    """Who said so, if it was somebody else than who described the class."""
    is_part: bool = False
    """What fills it is a part of the thing, with a frame of its own."""
    aspect: str = ""
    """What it belongs to when there are many of them: the shape of a thing, or its appearance."""
    alternatives: tuple[tuple[Value, float], ...] = ()
    """Other usual values with their confidence, likeliest first: most cups are ceramic, and some are plastic."""

    span: Span | None = None
    """For a number, what nearly all are between, if somebody said so.  See :attr:`usual_range`."""

    def __post_init__(self) -> None:
        """Numbers and words get the types that they have in such a slot."""
        object.__setattr__(self, "typical", typed(self.name, plain(self.typical), self.unit, self._range()))
        others = tuple((typed(self.name, plain(value), self.unit), sure) for value, sure in self.alternatives)
        object.__setattr__(self, "alternatives", others)

    @property
    def usual_range(self) -> Span | None:
        """The least and the most that is nothing special.  What is typical is always between them."""
        return self._range()

    def _range(self) -> Span | None:
        if self.span is None or not isinstance(self.typical, float):
            return None
        return min(self.span[0], self.typical), max(self.span[1], self.typical)

    @property
    def usual(self) -> dict[Value, float]:
        """Every usual value with its confidence, the most typical first."""
        return ({} if self.typical is None else {self.typical: self.confidence}) | dict(self.alternatives)

    def describe(self, value: Value | None) -> str:
        if value is None:
            return "?"
        if isinstance(value, bool):
            return str(value).lower()
        text = f"{value:g}" if isinstance(value, float) else str(value)
        return f"{text} {self.unit}" if self.unit else text

    def __str__(self) -> str:
        if self.typical is None:
            return "no default"
        others = "".join(f", or {self.describe(value)} ({sure:.2f})" for value, sure in self.alternatives)
        return f"{self.describe(self.typical)} ({self.confidence:.2f}{ranging(self.usual_range)}){others}"


def ranging(span: Span | None) -> str:
    """How a range is added to what is typical, in words."""
    return f", usually {span[0]:g} to {span[1]:g}" if span else ""


def spanning(least: float | None, most: float | None) -> Span | None:
    """A range, if both ends of it are known."""
    return None if least is None or most is None else (float(least), float(most))


def word(typical: str | None = None, confidence: float = 0.0, aspect: str = "", **others: float) -> typing.Any:
    """
    Declare a slot that holds a word and that nothing has to use, such as
    ``material: str | None = word("ceramic", 0.8, plastic=0.1)``.

    :param others: further usual values with their confidence.
    """
    alternatives = tuple(sorted(others.items(), key=lambda entry: -entry[1]))
    return slot(typical, confidence, is_background=True, is_text=True, aspect=aspect, alternatives=alternatives)


def slot(typical: Value | type[Frame] | None = None, confidence: float = 0.0, **options) -> typing.Any:
    """
    Declare a slot in a frame class, e.g. ``weight: float | None = slot(0.3, 0.5, unit="kg")``.

    When the default is a kind of frame, the field starts empty.  The imagination fills it
    with the one thing of that kind in the task.
    """
    if span := options.get("span"):
        options["span"] = spanning(*span)
    if isinstance(typical, type):
        return field(default=None, metadata={"slot": Slot(typical=typical.__name__, confidence=confidence, **options)})
    if isinstance(typical, int) and not isinstance(typical, bool):
        typical = float(typical)
    declared = Slot(typical=typical, confidence=confidence, **options)
    return field(default=declared.typical, metadata={"slot": declared})


@functools.lru_cache(maxsize=4096)
def own_slots(kind: type) -> dict[str, Slot]:
    """The slots a class declares itself, without the inherited ones."""
    declared = inspect.get_annotations(kind)
    return {
        f.name: dataclasses.replace(f.metadata["slot"], name=f.name)
        for f in dataclasses.fields(kind)
        if f.name in declared and "slot" in f.metadata
    }


@functools.lru_cache(maxsize=4096)
def _hints(kind: type) -> dict[str, typing.Any]:
    """Working these out takes long, and there is a class for everything that was ever learned."""
    return typing.get_type_hints(kind)


@functools.lru_cache(maxsize=32768)
def accepted_kind(kind: type, name: str) -> type:
    """The class a field accepts: ``Item`` for the target of ``PickingUp``."""
    annotation = _hints(kind)[name]
    options = [t for t in typing.get_args(annotation) if t is not type(None)]
    return options[0] if options else annotation
