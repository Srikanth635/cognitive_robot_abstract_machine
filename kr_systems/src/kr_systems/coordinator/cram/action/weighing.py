"""
What a thing weighs, found out while the robot carries it in a simulation with forces.

It is what the fingers have to push up, and so what a real hand would feel too.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from kr_systems.cram_interface.simulation import MujocoSim
from kr_systems.cram_interface.statecharts import (
    Executor,
    LifeCycleValue,
    TickingExecutorExtension,
)
from kr_systems.knowledge_systems.physics import TraitName
from kr_systems.knowledge_systems.physics.mujoco import CarriedWeight
from typing_extensions import TYPE_CHECKING

from kr_systems.coordinator import Measured

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


@dataclass(kw_only=True)
class WeighsWhatIsCarried(TickingExecutorExtension):
    """
    Weighs the thing of one action while that runs and nothing but the robot touches it.
    """

    one: OneAction
    """
    The action.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks what the hand carries, as long as the action goes on.
        """
        node = self.one.follower.node
        if node is not None and node.life_cycle_state is LifeCycleValue.RUNNING:
            self._weight.look()

    @functools.cached_property
    def _weight(self) -> CarriedWeight:
        """
        What was seen of the forces on the thing so far.
        """
        simulator = self.simulation.simulator
        return CarriedWeight(
            model=simulator._mj_model,
            data=simulator._mj_data,
            thing_name=self.one.thing.root.name.name,
            robot_names=frozenset(
                each.name.name for each in self.one.arm._robot.bodies
            ),
        )

    @property
    def measured(self) -> list[Measured]:
        """
        The weight, if the thing was carried long enough to tell.
        """
        mass = self._weight.mass
        if mass is None:
            return []
        return [
            Measured(
                thing=self.one.step.given.thing_name,
                property_name=TraitName.MEASURED_MASS,
                value=mass,
                how="by what the hand had to push up to carry it",
            )
        ]
