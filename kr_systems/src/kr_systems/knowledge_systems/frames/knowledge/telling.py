"""What the frames tell others of size, weight and material.  What a thing is for and where it is kept stays here."""

from __future__ import annotations

import typing

from kr_systems.basic_facts import BasicFact, Claim, Extent, OneOf, Rank

from kr_systems.knowledge_systems.frames.frame_classes.values import Length, Mass, Quantity
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin

TOLD: dict[str, tuple[BasicFact, type[Quantity] | None]] = {
    "length": (BasicFact.LENGTH, Length),
    "width": (BasicFact.WIDTH, Length),
    "height": (BasicFact.HEIGHT, Length),
    "weight": (BasicFact.MASS, Mass),
    "material": (BasicFact.MATERIAL, None),
}
"""By the slot, what it means for everybody, and what sort of number it holds."""

RANKS = {Origin.HANDWRITTEN: Rank.WRITTEN, Origin.MODEL: Rank.GUESSED}
"""What was borrowed or derived is no claim of its own."""


def claims_of(description: Description, author: str | None) -> typing.Iterator[Claim]:
    """What was said of this kind itself, and not of the family that it belongs to."""
    rank = RANKS.get(description.origin)
    if rank is None:
        return
    for name, (fact, sort) in TOLD.items():
        default = description.defaults.get(name)
        if default is not None and default.value is not None:
            yield Claim(
                kind=description.name, fact=fact, value=_value(default, sort), rank=rank, told_by="frames",
                said_by=(author or "a model") if rank is Rank.GUESSED else None,
            )  # fmt: skip


def _value(default: Default, sort: type[Quantity] | None) -> Extent | OneOf:
    if sort is None:
        return OneOf(words=frozenset({default.value, *(each for each, _ in default.others)}))
    factor, _ = next(iter(sort.UNITS.values()))
    ends = (None if end is None else end * factor for end in (default.least, default.most))
    return Extent.usual(float(default.value) * factor, *ends)
