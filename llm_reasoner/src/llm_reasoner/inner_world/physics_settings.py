"""
How MuJoCo simulates the copies of the believed world.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import mujoco
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.forward_simulation import ForwardSimulation


# %% the settings
class Integrator(IntEnum):
    """
    The ways MuJoCo integrates a model over one step, by MuJoCo's numbers for them.
    """

    EULER = int(mujoco.mjtIntegrator.mjINT_EULER)
    """
    Semi-implicit Euler, implicit in the damping of the joints.
    """

    RUNGE_KUTTA = int(mujoco.mjtIntegrator.mjINT_RK4)
    """
    Fourth-order Runge-Kutta, explicit in everything.
    """

    IMPLICIT = int(mujoco.mjtIntegrator.mjINT_IMPLICIT)
    """
    Implicit in the velocity-dependent forces.
    """

    IMPLICIT_FAST = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    """
    Implicit in the velocity-dependent forces but the Coriolis and centrifugal ones.
    """


@dataclass(frozen=True, kw_only=True)
class PhysicsSettings:
    """
    How MuJoCo steps a copy of the believed world.
    """

    integrator: Integrator = Integrator.IMPLICIT_FAST
    """
    How each step is integrated. An explicit integrator such as
    :attr:`Integrator.RUNGE_KUTTA` lets a light, strongly damped part, such as the PR2's
    passive gripper joints, swing beyond its limits.
    """

    step_size: float = 1e-3
    """
    How many seconds one step simulates.
    """

    def create_simulation(self, *, world: World) -> ForwardSimulation:
        """
        :param world: The world to simulate, ready for physics.
        :return: The world put into MuJoCo with these settings, headless.
        """
        return ForwardSimulation(
            world=world,
            headless=True,
            step_size=self.step_size,
            integrator=mujoco.mjtIntegrator(self.integrator),
        )
