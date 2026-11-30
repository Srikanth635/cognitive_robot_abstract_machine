"""
Where the plans of a batch are tried, each in a hypothetical world of the believed world
of its own.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_reasoner.inner_world.action_trials import TriedPlan
    from llm_reasoner.inner_world.physics_settings import PhysicsSettings
    from llm_reasoner.inner_world.trial_messages import PlansToTry


# %% the simulation plans are tried in
class TrialSimulation(ABC):
    """
    Tries batches of plans side by side, each plan in a hypothetical world of its own,
    stepped by one simulator.
    """

    @property
    @abstractmethod
    def physics_settings(self) -> PhysicsSettings:
        """
        How the simulator steps the hypothetical worlds.
        """

    @abstractmethod
    def try_plans(self, *, plans_to_try: PlansToTry) -> list[TriedPlan]:
        """
        :param plans_to_try: The plans and the settings they are tried with, of the
            believed world.
        :return: How each plan went, in the order of the plans.
        :raises NotEnoughMemoryForWorkers: If not even one worker fits into the memory
            the plans are tried in.
        """
