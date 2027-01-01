"""
What the world was like at a moment, to tell later what has changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kr_systems import Moment
from kr_systems.cram_interface.filling import MeasuredFilling
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import Body, World
from typing_extensions import Self

from kr_systems.world.world_agent.exceptions import NotThereBefore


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

    rotations: dict[Body, np.ndarray]
    """
    How the root of each thing was turned in the world, as a matrix, since a door turns
    without its hinge moving.
    """

    levels: dict[Body, float]
    """
    How full each vessel was whose level is measured.
    """

    @classmethod
    def from_world(cls, *, world: World) -> Self:
        """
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
            moment=cls.moment_of(world=world),
            positions={each.root: cls.position_of(body=each.root) for each in things},
            rotations={
                each.root: each.root.global_transform.to_np()[:3, :3].copy()
                for each in things
            },
            levels=levels,
        )

    @staticmethod
    def moment_of(*, world: World) -> Moment:
        """
        :return: The moment of a world now.
        """
        return Moment(
            model_version=world.get_world_model_manager().version,
            state_version=world.state.version,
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
        filling = MeasuredFilling.from_thing(thing=thing)
        return None if filling is None else filling.level

    def position_then(self, *, thing: HasRootBody) -> np.ndarray:
        """
        :return: Where a thing was.
        :raises NotThereBefore: If it did not exist.
        """
        if thing.root not in self.positions:
            raise NotThereBefore(thing_name=thing.root.name.name)
        return self.positions[thing.root]
