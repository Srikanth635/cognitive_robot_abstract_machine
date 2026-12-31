"""
What is possible at all: how large, heavy or fast something can be.  Nobody has to know anything about a thing for
these checks, so whatever a model says goes through them first.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

BY_UNIT: dict[str, tuple[float, float]] = {
    "mm": (0.1, 5000.0),
    "cm": (0.01, 500.0),
    "m": (0.0001, 50.0),
    "g": (0.1, 100000.0),
    "kg": (0.0001, 100.0),
    "ml": (0.1, 100000.0),
    "l": (0.0001, 100.0),
    "s": (0.1, 86400.0),
    "min": (0.01, 10080.0),
    "h": (0.01, 8760.0),
    "days": (0.01, 36500.0),
    "°C": (-40.0, 1200.0),
}
"""The least and the most of a quantity that a household robot can have to do with."""

OF_ITEMS: dict[str, tuple[float, float]] = {
    "width": (0.5, 600.0),
    "height": (0.5, 1500.0),
    "length": (2.0, 2000.0),
    "weight": (0.0005, 30.0),
}
"""The same for what somebody can pick up, in the units of its slots."""

HEAVIEST = 12.0
"""In kg per litre.  Nothing in a household is heavier for its size: steel has 8, and lead 11."""
LIGHTEST = 0.002
"""In kg per litre of the room that something takes up.  Foam and paper bags have more."""
UNSEEN_LENGTH = 300.0
"""In mm.  How far something may extend where its frame does not say how long it is, as with a knife."""


def impossible(slot: str, value: Value, unit: str | None, kind: type | None = None) -> str | None:
    """
    Why a value cannot be, or None if it can.

    :param kind: what it is said of.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    is_item = isinstance(kind, type) and issubclass(kind, Item)
    limits = OF_ITEMS.get(slot) if is_item else None
    low, high = limits or BY_UNIT.get(unit or "", (float("-inf"), float("inf")))
    if low <= value <= high:
        return None
    shown = f"{value:g} {unit}" if unit else f"{value:g}"
    return f"{slot} cannot be {shown}. It lies between {low:g} and {high:g}."


def impossible_together(values: typing.Mapping[str, Value | None], heaviest: float = HEAVIEST) -> str | None:
    """
    Why something cannot have such a size and weigh so much, or None if it can.

    :param heaviest: what it is made of may weigh, in kg per litre.
    """
    width, height, weight = (values.get(name) for name in ("width", "height", "weight"))
    if not all(isinstance(value, float) and value > 0 for value in (width, height, weight)):
        return None
    length = values.get("length")
    longest = length if isinstance(length, float) and length > 0 else max(width, height, UNSEEN_LENGTH)
    if weight > (most := heaviest * width * height * longest / 1e6):
        return (
            f"weight cannot be {weight:g} kg for something of this size, which is {most:.2g} kg if it is solid metal."
        )
    if weight < (least := LIGHTEST * width * height * min(width, height) / 1e6):
        return f"weight cannot be {weight:g} kg for something of this size, which is more than {least:.2g} kg."
    return None
