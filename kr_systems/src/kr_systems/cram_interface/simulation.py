"""
The simulation with forces, MuJoCo behind the digital twin.
"""

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    MujocoGeom,
    MujocoSim,
)

__all__ = [
    "ContactCategories",
    "MujocoGeom",
    "MujocoSim",
    "MujocoSimulator",
]
