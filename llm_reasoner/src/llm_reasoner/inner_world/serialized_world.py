"""
A world written out as data, to rebuild it in another process.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from semantic_digital_twin.adapters.multi_sim import MujocoGeom
from semantic_digital_twin.adapters.ros.messages import WorldModelSnapshot
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World
from typing_extensions import Any, Self


# %% a world as data
@dataclass(kw_only=True)
class SerializedWorld:
    """
    A world's structure, semantic annotations and state as plain data that can be sent
    to another process; the world rebuilt from it keeps every entity's id.

    The contact categories of the shapes are left out: one without a name cannot be
    written as data, and a scene written from the world holds them.
    """

    snapshot: dict[str, Any]
    """
    The world as the JSON of a :class:`WorldModelSnapshot`.
    """

    @classmethod
    def from_world(cls, *, world: World) -> Self:
        """
        :param world: The world to write out; it is left unchanged.
        :return: The world's structure and its current state.
        """
        written = deepcopy(world)
        for body in written.bodies:
            for shape in [*body.collision, *body.visual]:
                shape.simulator_additional_properties = [
                    simulator_property
                    for simulator_property in shape.simulator_additional_properties
                    if not isinstance(simulator_property, MujocoGeom)
                ]
        snapshot = WorldModelSnapshot(
            modifications=list(
                written.get_world_model_manager().model_modification_blocks
            ),
            ids=list(written.state.keys()),
            states=list(written.state.positions),
        )
        return cls(snapshot=snapshot.to_json())

    def to_world(self) -> World:
        """
        :return: A new world with the written-out structure, semantic annotations and
            positions.
        """
        world = World()
        WorldModelSnapshot.apply_to_json_snapshot_to_world(
            world,
            self.snapshot,
            **WorldEntityWithIDKwargsTracker.from_world(world).create_kwargs(),
        )
        return world
