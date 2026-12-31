"""
How large and heavy the things of a step are in the digital twin, in the words that all
systems share.
"""

from __future__ import annotations

from kr_systems import NOT_KNOWN, BasicFact, Claim, Extent, Rank
from kr_systems.knowledge_systems.physics.digital_twin.reading import KnownMassOf
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from kr_systems.world.world_agent import BoxAround


def sizes_of(*, thing: HasRootBody) -> list[Claim]:
    """
    :return: What the digital twin says of its size from outside and of its weight.
        What it does not know is left out.
    """
    found: dict[BasicFact, float] = {}
    box = BoxAround(thing=thing)()
    if box is not NOT_KNOWN:
        width, length = sorted(map(float, box.size[:2]))
        found |= {
            BasicFact.LENGTH: length,
            BasicFact.WIDTH: width,
            BasicFact.HEIGHT: float(box.size[2]),
        }
    mass = KnownMassOf(thing=thing)()
    if mass is not NOT_KNOWN:
        found[BasicFact.MASS] = float(mass)
    return [
        Claim(
            kind=type(thing).__name__,
            thing=str(thing.root.name),
            fact=fact,
            value=Extent(low=value, high=value),
            rank=Rank.MEASURED,
            told_by="the digital twin",
        )
        for fact, value in found.items()
    ]
