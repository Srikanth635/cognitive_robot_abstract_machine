"""
Simulating a world forward in MuJoCo, in lockstep with whoever reads the world between
two steps.
"""

from __future__ import annotations

from datetime import timedelta

from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.adapters.multi_sim import MujocoSim, MujocoSynchronizer

# %% stepping


class ForwardSimulation(MujocoSim):
    """
    A MuJoCo simulation whose world is given what the physics did once per step of
    :meth:`step_simulation`, after its last physics step.

    .. note:: What begins and ends within one step is not seen in the world.
    """

    @called_positionally
    def step_simulation(self, duration: timedelta) -> None:
        """
        :meth:`MujocoSim.step_simulation`, telling the world of one change.
        """
        last_physics_step = timedelta(seconds=self.simulator.step_size)
        if duration > last_physics_step:
            self.synchronizer.sync_rate_hz = 0.0
            super().step_simulation(duration - last_physics_step)
            self.synchronizer.sync_rate_hz = MujocoSynchronizer.UNTHROTTLED_SYNC_RATE_HZ
            duration = last_physics_step
        super().step_simulation(duration)
