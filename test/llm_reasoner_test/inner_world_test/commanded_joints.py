"""
A joint of a simulated world commanded tick by tick, as a controller commands it between
the steps of the physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

from llm_reasoner.inner_world.simulated_world import SimulatedWorld


# %% a joint commanded tick by tick
@dataclass(kw_only=True)
class CommandedJoint:
    """
    A joint a servo drives in a simulated world, commanded a little further before every
    step of the physics.
    """

    hypothetical: SimulatedWorld
    """
    The simulated world the joint is in.
    """

    joint_name: str
    """
    The name of the joint.
    """

    tick: timedelta = field(default_factory=lambda: timedelta(milliseconds=20))
    """
    The simulated time between two commands.
    """

    settling_time: timedelta = field(default_factory=lambda: timedelta(seconds=0.5))
    """
    The simulated time the servo is given to bring the joint where it was last commanded
    to.
    """

    @property
    def connection(self) -> ActiveConnection1DOF:
        """
        The joint in the simulated world.
        """
        return self.hypothetical.world.get_connection_by_name(self.joint_name)

    @property
    def lower_limit(self) -> float:
        """
        The lowest position the joint can take.
        """
        return self.connection.dof.limits.lower.position

    def command_move(self, *, distance: float, ticks: int = 50) -> None:
        """
        Command the joint to move by the distance, in equal parts over that many ticks.
        """
        connection = self.connection
        for _ in range(ticks):
            connection.position += distance / ticks
            self.hypothetical.simulation.step_simulation(self.tick)

    def press_against_lower_limit(self, *, commanded_beyond: float) -> None:
        """
        Command the joint that far below its lower limit, which holds it back.
        """
        self.command_move(
            distance=self.lower_limit - self.connection.position - commanded_beyond
        )

    def settled_position(self) -> float:
        """
        :return: Where the joint is once :attr:`settling_time` passed without a command.
        """
        self.hypothetical.simulation.step_simulation(self.settling_time)
        return self.connection.position
