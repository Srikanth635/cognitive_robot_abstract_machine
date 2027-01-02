"""
What the physics system tells others of size and weight.

Friction and what a thing bears stay here, since no other system needs them.
"""

from __future__ import annotations

from kr_systems.basic_facts import (
    BasicFact,
    Claim,
    Extent,
    OneOf,
    Rank,
    SettledFact,
)
from krrood.patterns.called_positionally import called_positionally
from typing_extensions import Iterator, Mapping

from kr_systems.knowledge_systems.physics.things import (
    Origin,
    PhysicalThing,
    Trait,
    TraitName,
)

TOLD: Mapping[TraitName, tuple[BasicFact, float]] = {
    TraitName.EMPTY_MASS: (BasicFact.EMPTY_MASS, 1.0),
    TraitName.FULL_MASS: (BasicFact.FULL_MASS, 1.0),
    TraitName.BASE_RADIUS: (BasicFact.BASE_WIDTH, 2.0),
    TraitName.INNER_RADIUS: (BasicFact.INNER_WIDTH, 2.0),
    TraitName.INNER_HEIGHT: (BasicFact.INNER_HEIGHT, 1.0),
}
"""
By the trait, what it means for everybody, and what it is multiplied by for that.
"""


def claims_of(thing: PhysicalThing) -> Iterator[Claim]:
    """
    :param thing: A sort of thing, or a single one.
    :return: What is known of its size and weight itself, and not only carried over.
    """
    for name, (fact, factor) in TOLD.items():
        trait = vars(thing).get(name)
        if isinstance(trait, Trait) and not trait.is_carried_over:
            yield _claim(thing=thing, trait=trait, fact=fact, factor=factor)
    inside = thing.inner_radius
    if isinstance(inside, Trait) and not inside.is_carried_over:
        # whatever has room inside is hollow
        yield Claim(
            kind=thing.sort,
            fact=BasicFact.HOLLOW,
            value=OneOf(words=frozenset({True})),
            rank=_rank_of(trait=inside),
            told_by="physics",
            said_by=inside.said_by,
        )


@called_positionally
def traits_told(told: Mapping[BasicFact, SettledFact]) -> dict[TraitName, Trait]:
    """
    :param told: What other systems know of a sort of thing.
    :return: The traits that this says. Something that is not hollow weighs the same
        whatever is done with it, so its mass is that of an empty one. Its inside is
        still asked for, since a plate is not hollow and holds soup.
    """
    by_trait = {
        name: (told[fact], factor)
        for name, (fact, factor) in TOLD.items()
        if fact in told
    }
    hollow, mass = told.get(BasicFact.HOLLOW), told.get(BasicFact.MASS)
    if hollow and mass and hollow.value.words == {False}:
        by_trait.setdefault(TraitName.EMPTY_MASS, (mass, 1.0))
    return {
        name: Trait(
            trait_name=name,
            value=Trait.closed_range(
                lower=fact.value.low / factor, upper=fact.value.high / factor
            ),
            origin=Origin.ESTIMATED,
            said_by=fact.said_by,
        )
        for name, (fact, factor) in by_trait.items()
    }


def _claim(
    *, thing: PhysicalThing, trait: Trait, fact: BasicFact, factor: float
) -> Claim:
    """
    :return: A trait in the words that all systems share.
    """
    is_of_one = trait.origin in (Origin.WORLD, Origin.OBSERVED)
    return Claim(
        kind=thing.sort,
        fact=fact,
        value=Extent(low=trait.value.lower * factor, high=trait.value.upper * factor),
        rank=_rank_of(trait=trait),
        told_by="physics",
        thing=thing.identity if is_of_one else None,
        said_by=trait.said_by,
        evidence=trait.evidence,
    )


def _rank_of(*, trait: Trait) -> Rank:
    """
    :return: Where a trait is from, in the order that all systems share.
    """
    if trait.origin in (Origin.WORLD, Origin.OBSERVED):
        return Rank.MEASURED
    return Rank.GUESSED if trait.said_by is not None else Rank.WRITTEN
