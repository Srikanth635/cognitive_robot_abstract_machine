"""
A world and the simulation that steps it forward, such as a hypothetical world a plan is
tried in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from semantic_digital_twin.adapters.multi_sim import SteppedSimulation
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.derivatives import Derivatives
from typing_extensions import Generic, TypeVar

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness

# %% a world and its simulation
SimulationType = TypeVar("SimulationType", bound=SteppedSimulation)
"""
The kind of simulation that steps a world forward.
"""


@dataclass(kw_only=True)
class SimulatedWorld(Generic[SimulationType], SubClassSafeGeneric, ABC):
    """
    A world whose physics a simulation steps forward, between the steps of whoever acts
    in it.
    """

    world: World
    """
    The world simulated.
    """

    simulation: SimulationType
    """
    What steps the world forward, already started.
    """

    @classmethod
    def make_ready_at_rest(cls, *, world: World) -> None:
        """
        Make a world ready for physics and still: every degree of freedom keeps its
        position, with no velocity or higher derivative.
        """
        PhysicsReadiness(world=world).make_ready()
        cls._bring_to_rest(world=world)

    @staticmethod
    def _bring_to_rest(*, world: World) -> None:
        """
        Still a world: every degree of freedom keeps its position, with no velocity or
        higher derivative.
        """
        state = world.state
        for derivative in set(Derivatives) - {Derivatives.position}:
            state.set_derivative(derivative, np.zeros(len(state)))

    @abstractmethod
    def restart_servo_set_points(self) -> None:
        """
        Command every servo to hold its joint where the world has it now, whatever the
        servo was commanded towards before.
        """

    @abstractmethod
    def stop(self) -> None:
        """
        Simulate the world no longer.
        """
