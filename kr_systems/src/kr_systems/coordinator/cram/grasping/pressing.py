"""
How firmly the hand holds something, once that is decided.

Coraplex has no parameter for it. In MuJoCo the motor of the hand has a limit for its
torque, which is set as soon as the action begins. The usual simulation of CRAM knows no
forces, so there it is only written down.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.cram_interface.simulation import MujocoSim
from kr_systems.cram_interface.statecharts import (
    Executor,
    LifeCycleValue,
    TickingExecutorExtension,
)
from kr_systems.knowledge_systems.physics.mujoco.hand import SimulatedHand
from typing_extensions import TYPE_CHECKING

from kr_systems.coordinator.cram.systems.physics import SettingName

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


@dataclass(kw_only=True)
class PressesAsDecided(TickingExecutorExtension):
    """
    Lets the fingers press as hard as was decided while something is picked up, and from
    then on.
    """

    one: OneAction
    """
    The action that picks something up.
    """

    simulation: MujocoSim
    """
    The running simulation.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        How much torque a press takes changes a little while the fingers close, so it is
        worked out anew.
        """
        node, press = self.one.follower.node, self.press
        if node is None or node.life_cycle_state is not LifeCycleValue.RUNNING:
            return
        hand = SimulatedHand(hand=node.arm.end_effector, simulation=self.simulation)
        if press is None:
            hand.press_as_before()
        else:
            hand.press_at_most(press=press)

    @property
    def press(self) -> float | None:
        """
        How hard each finger is to press, in newtons; none if nobody worked it out.
        """
        decision = self.one.step.settings.get(SettingName.PRESS)
        return None if decision is None else decision.number
