"""
A hypothetical world simulated under Isaac Sim's PhysX, in a process that has started
Isaac Sim before importing this module.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.adapters.isaac.simulation import IsaacSim
from typing_extensions import Self

from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.simulated_world import SimulatedWorld


# %% the world under Isaac Sim
@dataclass(kw_only=True)
class IsaacHypotheticalWorld(SimulatedWorld[IsaacSim]):
    """
    A world rebuilt from one sent by another process, ready for physics and at rest,
    stepped by Isaac Sim's PhysX.

    Each entity has the id of the entity it was rebuilt from.
    """

    @classmethod
    def from_serialized_world(
        cls,
        *,
        serialized_world: SerializedWorld,
        physics_settings: IsaacPhysicsSettings,
    ) -> Self:
        """
        :param serialized_world: The world to simulate, as it was sent.
        :param physics_settings: How PhysX is to step the world.
        :return: The world rebuilt, made ready and put into Isaac Sim, headless.
        """
        world = serialized_world.to_world()
        cls.make_ready_at_rest(world=world)
        simulation = IsaacSim(
            world=world, headless=True, step_size=physics_settings.step_size
        )
        simulation.start_stepped_simulation()
        return cls(world=world, simulation=simulation)

    def stop(self) -> None:
        self.simulation.stop_simulation()
