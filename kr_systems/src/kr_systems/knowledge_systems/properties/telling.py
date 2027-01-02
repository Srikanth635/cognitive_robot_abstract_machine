"""What the properties tell others of size, weight, material and handles.  What follows from these, such as fragile, stays here."""

from __future__ import annotations

import typing

from kr_systems.basic_facts import BasicFact, Claim, Extent, OneOf, Rank, SettledFact

from kr_systems.knowledge_systems.properties.deriving import QUANTITIES
from kr_systems.knowledge_systems.properties.property import Origin, Usual
from kr_systems.knowledge_systems.properties.values import NotKnown, Quantity

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.property import Property
    from kr_systems.knowledge_systems.properties.things import Thing

TOLD = {
    "length": BasicFact.LENGTH,
    "width": BasicFact.WIDTH,
    "height": BasicFact.HEIGHT,
    "opening_width": BasicFact.OPENING_WIDTH,
    "empty_weight": BasicFact.EMPTY_MASS,
    "weight": BasicFact.MASS,
    "material": BasicFact.MATERIAL,
    "hollow": BasicFact.HOLLOW,
    "has_handle": BasicFact.HAS_HANDLE,
}
"""By the name of the property, what it means for everybody."""


def claims_of(thing: Thing) -> typing.Iterator[Claim]:
    """What is laid down or was learned of a kind, and not what only follows from that."""
    for name, fact in TOLD.items():
        found = thing.details(name)
        if found.is_known and found.origin in (Origin.ASSUMED, Origin.SUGGESTED):
            yield Claim(
                kind=thing.kind, fact=fact, value=_value(found), rank=Rank.WRITTEN if found.said_by is None else Rank.GUESSED,
                told_by="properties", said_by=found.said_by,
                taken_from=type(thing).usual(name).taken_from, evidence=found.evidence,
                typical=float(found.value) * found.value.IN_SI if isinstance(found.value, Quantity) else None,
            )  # fmt: skip


SURE = 0.9
"""How many of such things are within a range that others tell."""


def usual_from(told: typing.Mapping[BasicFact, SettledFact]) -> dict[str, Usual]:
    """What others know, as what is usual.  Materials are left out, since nobody else says how common each of them is."""
    found = {}
    for name, fact in TOLD.items():
        settled = told.get(fact)
        if settled is None or fact is BasicFact.MATERIAL:
            continue
        if isinstance(settled.value, Extent):
            low, high = (round(end / QUANTITIES[name].IN_SI, 6) for end in (settled.value.low, settled.value.high))
            found[name] = Usual(value=(low + high) / 2, low=low, high=high, confidence=SURE, said_by=settled.said_by)
        elif len(settled.value.words) == 1:
            found[name] = Usual(value=next(iter(settled.value.words)), confidence=SURE, said_by=settled.said_by)
    return found


def _value(found: Property) -> Extent | OneOf:
    value = found.value
    if isinstance(value, Quantity):
        ends = (None if isinstance(end, NotKnown) else end * value.IN_SI for end in (value.low, value.high))
        return Extent.usual(float(value) * value.IN_SI, *ends)
    return OneOf(words=frozenset(found.chances) or frozenset({value}))
