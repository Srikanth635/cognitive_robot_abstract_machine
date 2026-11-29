"""
A hypothetical world run forward on its own and observed after each step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.mirror import HypotheticalWorld
from llm_reasoner.inner_world.monitors import SituationMonitor
from llm_reasoner.inner_world.situations import SimulatedRun


# %% running forward
@dataclass(kw_only=True)
class ForwardRunObserver:
    """
    Lets a hypothetical world run forward with nothing done in it, and observes the
    watched bodies at its start, where they rest, and after each step.
    """

    hypothetical: HypotheticalWorld
    """
    The world run forward.
    """

    watched: list[Body]
    """
    The bodies watched, of the believed world or of :attr:`hypothetical`: each stands
    for the body of the hypothetical world with its id.
    """

    step: timedelta = field(default_factory=lambda: timedelta(milliseconds=20))
    """
    The simulated time from one observation to the next.
    """

    def observed_run(self, *, duration: timedelta) -> SimulatedRun:
        """
        :param duration: How long the world is run, rounded to whole steps.
        :return: The run as it was observed.
        """
        world = self.hypothetical.world
        monitor = SituationMonitor(
            world=world,
            bodies=[
                world.get_kinematic_structure_entity_by_id(body.id)
                for body in self.watched
            ],
        )
        period = self.step.total_seconds()
        monitor.set_observation_period(period=period)
        monitor.observe_start_at_rest(time=0.0)
        for index in range(1, round(duration / self.step) + 1):
            self.hypothetical.simulation.step_simulation(self.step)
            monitor.observe(time=index * period)
        return monitor.observed_run(until=duration.total_seconds())
