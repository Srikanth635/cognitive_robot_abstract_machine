"""
What people know about something besides what a task needs: what it is made of, how long it takes, what can go wrong.
A frame keeps it although nothing uses it yet.  Later conditions, questions and descriptions may.  What only follows from
what it consists of, such as that glass breaks, is left out (``elsewhere.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, spanning
from kr_systems.knowledge_systems.frames.frame_classes.units import kept_in

COMMON_SENSE = (
    "Under traits, add what people know about it besides, such as what it is made of, how long it takes or what can go "
    "wrong. Leave out what only follows from its material, such as whether it breaks, burns or gets soaked. Nothing "
    "has to use it yet: it is background for decisions that come later. Give what could matter to somebody who deals "
    "with it, and use the names of known background slots where they fit."
)
"""What a model is told wherever it describes a frame."""


@dataclass(frozen=True, kw_only=True)
class Trait:
    """One piece of background knowledge."""

    name: str = documented("snake_case, e.g. ripens, single_use or duration.")
    value: Value = documented("What is usual: a truth value, a number in the given unit, or a word.")
    confidence: float = documented("0 to 1, how often that is so.")
    unit: str | None = documented("For numbers.", default=None)
    because: str = documented("The reason, in a few words, above all if it is unusual. Else empty.", default="")
    least: float | None = documented("Nine out of ten are not below this.", is_optional=True, default=None)
    most: float | None = documented("Nine out of ten are not above this.", is_optional=True, default=None)

    def __post_init__(self) -> None:
        """Whatever unit somebody gives it in, it is kept in the one that formulas reckon with."""
        unit, factor = kept_in(self.unit)
        if unit == self.unit or isinstance(self.value, bool | str):
            return
        object.__setattr__(self, "unit", unit)
        for name in ("value", "least", "most"):
            if (number := getattr(self, name)) is not None:
                object.__setattr__(self, name, float(f"{number * factor:.12g}"))

    def as_slot(self, origin: str) -> Slot:
        return Slot(
            name=self.name,
            typical=self.value,
            confidence=self.confidence,
            unit=self.unit,
            yes_or_no=isinstance(self.value, bool),
            is_text=isinstance(self.value, str),
            is_background=True,
            origin=origin,
            span=spanning(self.least, self.most),
        )


def traits() -> tuple[Trait, ...]:
    """The field for them in a description."""
    return documented("Background knowledge that nothing has to use.", default=())
