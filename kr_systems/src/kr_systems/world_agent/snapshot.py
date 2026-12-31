"""
What the world was like at a moment, to tell later what has changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kr_systems.knowledge_core import Moment
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel, HasRootBody
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

from kr_systems.world_agent.exceptions import NotThereBefore


@dataclass(frozen=True, eq=False, kw_only=True)
class Snapshot:
    """
    Where everything was, and how full.

    It holds numbers for the bodies of the world, and is no copy of it.
    """

    moment: Moment
    """
    When it was so.
    """

    positions: dict[Body, np.ndarray]
    """
    Where the root of each thing was, in the world.
    """

    levels: dict[Body, float]
    """
    How full each vessel was whose level is measured.
    """

    @classmethod
    def from_world(cls, *, world: World, moment: Moment) -> Self:
        """
        :param moment: The moment of the world now.
        :return: What the world is like now.
        """
        things = [
            each for each in world.semantic_annotations if isinstance(each, HasRootBody)
        ]
        levels = {}
        for each in things:
            if (level := cls.measured_level_of(thing=each)) is not None:
                levels[each.root] = level
        return cls(
            moment=moment,
            positions={each.root: cls.position_of(body=each.root) for each in things},
            levels=levels,
        )

    @staticmethod
    def position_of(*, body: Body) -> np.ndarray:
        """
        :return: Where a body is now, in the world.
        """
        return body.global_transform.to_np()[:3, 3].copy()

    @staticmethod
    def measured_level_of(*, thing: HasRootBody) -> float | None:
        """
        :return: How full a thing is now, if the digital twin has a level for it.
        """
        is_measured = (
            isinstance(thing, HasFillLevel) and thing.fill_connection is not None
        )
        return thing.fill_level if is_measured else None

    def position_then(self, *, thing: HasRootBody) -> np.ndarray:
        """
        :return: Where a thing was.
        :raises NotThereBefore: If it did not exist.
        """
        if thing.root not in self.positions:
            raise NotThereBefore(thing_name=thing.root.name.name)
        return self.positions[thing.root]
