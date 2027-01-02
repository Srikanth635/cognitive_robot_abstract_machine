"""What the frames tell others of size, weight, material and handles.  What a thing is for and where it is kept stays here."""

from __future__ import annotations

import typing

from kr_systems.basic_facts import BasicFact, Claim, Extent, OneOf, Rank

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.slots import own_slots
from kr_systems.knowledge_systems.frames.frame_classes.values import Length, Mass, Quantity
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin

TOLD: dict[str, tuple[BasicFact, type[Quantity] | None]] = {
    "length": (BasicFact.LENGTH, Length),
    "width": (BasicFact.WIDTH, Length),
    "height": (BasicFact.HEIGHT, Length),
    "weight": (BasicFact.MASS, Mass),
    "material": (BasicFact.MATERIAL, None),
    "has_handle": (BasicFact.HAS_HANDLE, None),
}
"""By the slot, what it means for everybody, and what sort of number it holds."""

RANKS = {Origin.HANDWRITTEN: Rank.WRITTEN, Origin.MODEL: Rank.GUESSED}
"""What was borrowed or derived is no claim of its own."""


def description_of(*, kind: type[Entity]) -> Description:
    """
    :param kind: A hand-written class.
    :return: What it says of such things itself, in the form in which learned kinds are kept.
    """
    defaults = {}
    for name, slot in own_slots(kind).items():
        least, most = slot.usual_range or (None, None)
        defaults[name] = Default(
            value=slot.typical, confidence=slot.confidence, others=slot.alternatives, least=least, most=most
        )
    return Description(
        name=kind.__name__,
        parent=kind.__base__.__name__,
        summary=kind.__doc__ or "",
        origin=Origin.HANDWRITTEN,
        defaults=defaults,
    )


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
                typical=None if sort is None else float(default.value) * _factor(sort=sort),
                said_by=(author or "a model") if rank is Rank.GUESSED else None,
            )  # fmt: skip


def _value(default: Default, sort: type[Quantity] | None) -> Extent | OneOf:
    if sort is None:
        return OneOf(words=frozenset({default.value, *(each for each, _ in default.others)}))
    factor = _factor(sort=sort)
    ends = (None if end is None else end * factor for end in (default.least, default.most))
    return Extent.usual(float(default.value) * factor, *ends)


def _factor(*, sort: type[Quantity]) -> float:
    """
    :return: What a number in the usual unit of the frames is multiplied by to have it in SI units.
    """
    factor, _ = next(iter(sort.UNITS.values()))
    return factor
