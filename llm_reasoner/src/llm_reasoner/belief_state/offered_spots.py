"""
The spots offered for putting things of the believed world down.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_reasoner.belief_state.resting_spots import RestingSpot


# %% the spots kept
@dataclass(kw_only=True)
class OfferedSpots:
    """
    The spots offered for putting a thing down, kept so that a spot stays one object,
    and keeps its handle, across questions.
    """

    spots_by_thing: dict[HasRootBody, list[RestingSpot]] = field(
        default_factory=dict, init=False
    )
    """
    The spots offered so far, by the thing they are for.
    """

    def offer(self, *, thing: HasRootBody, spots: list[RestingSpot]) -> None:
        """
        Keep the spots as those offered for the thing, in place of any offered for it
        before.

        :param thing: A thing of the believed world.
        :param spots: Where it could be put down, the best first.
        """
        self.spots_by_thing[thing] = list(spots)

    def spots_offered(self, *, thing: HasRootBody) -> list[RestingSpot]:
        """
        :param thing: A thing of the believed world.
        :return: The spots offered for it, the same objects on every asking; none
            when none was offered.
        """
        return self.spots_by_thing.get(thing, [])
