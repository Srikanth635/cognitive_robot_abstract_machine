"""
What was measured on single things, told to all systems for others of the same type.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_core import BasicFact, Claim, Extent, Rank, TellsBasicFacts

from kr_systems.coordinator_oo.experience import Experience, KnownSize


@dataclass(kw_only=True)
class MeasuredThings(TellsBasicFacts):
    """
    Tells what the experience holds of sizes and weights, like any other system.
    """

    experience: Experience
    """
    What was kept.
    """

    enough_things: int = 3
    """
    How many things of a type it takes before surprising sizes among them are told. One
    alone may just as well have been taken for something that it is not.
    """

    def basic_facts(self) -> list[Claim]:
        """
        :return: What was measured, without surprises that nothing has confirmed.
        """
        sizes = self.experience.sizes
        return [
            Claim(
                kind=each.kind,
                fact=BasicFact(each.fact),
                value=Extent(low=each.low, high=each.high),
                rank=Rank.MEASURED,
                told_by="what was measured",
                thing=each.which,
            )
            for each in sizes
            if not each.was_surprising or self._is_confirmed(size=each, among=sizes)
        ]

    def _is_confirmed(self, *, size: KnownSize, among: list[KnownSize]) -> bool:
        """
        :return: Whether enough things of the type were as surprising.
        """
        alike = {
            each.which
            for each in among
            if (each.kind, each.fact) == (size.kind, size.fact) and each.was_surprising
        }
        return len(alike) >= self.enough_things
