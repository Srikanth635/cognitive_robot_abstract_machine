"""
A hypothetical world simulated under Isaac Sim's PhysX, in a process that has started
Isaac Sim before importing this module.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.adapters.isaac.simulation import IsaacSim
from semantic_digital_twin.world import World
from typing_extensions import Self

from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import ReceivedWorld, SerializedWorld
from llm_reasoner.inner_world.simulated_world import SimulatedWorld
from llm_reasoner.inner_world.world_correspondence import WorldCorrespondence


# %% the world under Isaac Sim
@dataclass(kw_only=True)
class IsaacHypotheticalWorld(SimulatedWorld[IsaacSim]):
    """
    A world rebuilt from one sent by another process, ready for physics and at rest,
    stepped by Isaac Sim's PhysX; it can be rewound to a later state of that world.

    Each entity has the id of the entity it was rebuilt from.
    """

    built_from: SerializedWorld
    """
    The world as it was sent, which this world was rebuilt from.
    """

    physics_settings: IsaacPhysicsSettings
    """
    How PhysX steps the world.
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
        return cls(
            world=world,
            simulation=simulation,
            built_from=serialized_world,
            physics_settings=physics_settings,
        )

    def can_rewind_to(
        self, *, believed_world: ReceivedWorld, physics_settings: IsaacPhysicsSettings
    ) -> bool:
        """
        :return: Whether :meth:`rewind_to` makes this world what
            :meth:`from_serialized_world` would build of the believed world: it has the
            same structure, is stepped the same way and has everything this world holds
            in place where this world holds it.
        """
        return (
            physics_settings == self.physics_settings
            and believed_world.sent.shares_structure_with(other=self.built_from)
            and WorldCorrespondence(
                believed_world=believed_world.world, copied_world=self.world
            ).copy_can_follow_state()
        )

    def rewind_to(self, *, believed_world: World) -> None:
        """
        Put everything at rest where the believed world has it, in this world and in its
        simulation, with the simulation's time back at zero.

        :param believed_world: A world :meth:`can_rewind_to` accepts.
        """
        WorldCorrespondence(
            believed_world=believed_world, copied_world=self.world
        ).put_copy_in_believed_state()
        self._bring_to_rest(world=self.world)
        self.world.notify_state_change()
        self.simulation.rewind_to_world()

    def restart_servo_set_points(self) -> None:
        self.simulation.synchronizer.command_actuators_from_world_state()

    def stop(self) -> None:
        self.simulation.stop_simulation()
