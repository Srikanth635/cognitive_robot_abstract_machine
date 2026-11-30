"""
How far the joints of a robot that no servo drives moved along a trajectory.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.neems.trajectories import Trajectory


# %% the travel of the joints
def unservoed_joint_travel(*, trajectory: Trajectory, world: World) -> dict[str, float]:
    """
    :param trajectory: The positions the degrees of freedom passed through.
    :param world: The believed world the trajectory's world was made ready from; it is
        left unchanged.
    :return: How far apart the lowest and the highest position of every robot joint no
        servo drives were, by the name of its degree of freedom.
    """
    ready = deepcopy(world)
    readiness = PhysicsReadiness(world=ready)
    readiness.make_ready()
    return {
        str(joint.raw_dof.name): float(
            np.ptp(trajectory.degree_of_freedom_positions(name=str(joint.raw_dof.name)))
        )
        for joint in readiness.unservoed_robot_joints()
    }
