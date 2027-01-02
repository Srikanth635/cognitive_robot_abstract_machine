"""
Tries forecasts out in MuJoCo, with nothing but the thing and what acts on it, and sets
how hard a simulated hand presses and weighs what it carries.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.physics.mujoco.hand import SimulatedHand
from kr_systems.knowledge_systems.physics.mujoco.trials import GripTrial, PushTrial, Trial
from kr_systems.knowledge_systems.physics.mujoco.weighing import CarriedWeight
