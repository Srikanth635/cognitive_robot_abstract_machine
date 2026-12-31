"""
What has to be carried over from one small copy to the next.

A plan with several actions gets a new copy for each, with only what that action needs.
Poses alone are not enough then: the hand would let go of what it holds, and an open
door would swing shut.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import mujoco
import numpy as np
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF

from kr_systems.world.inner_world.trial import PutDownTrial


@dataclass(kw_only=True)
class CarriedOver:
    """
    The state of a run with the whole robot, from one copy to the next.

    The digital twin keeps the poses and joints that it knows. This adds how hard the
    motors pull, and the joints that only MuJoCo has, such as those of the fingertips.
    """

    set_points: dict[UUID, float] = field(default_factory=dict)
    """
    Where each motor was told to go, by its degree of freedom. The hand is told to close
    further than the thing in it allows, and that is what holds it.
    """

    joints: dict[str, np.ndarray] = field(default_factory=dict)
    """
    The position of every joint that MuJoCo has, by its name.
    """

    def take(self, *, simulation: MujocoSim, twin: World) -> None:
        """
        Takes over what a run has changed, before its simulation is stopped.

        :param simulation: The run in the small copy.
        :param twin: The whole digital twin, which gets the poses and joints.
        """
        model, data = simulation.simulator._mj_model, simulation.simulator._mj_data
        self.set_points |= simulation.synchronizer.servo_commands.position_set_points
        for number in range(model.njnt):
            if model.jnt_type[number] != mujoco.mjtJoint.mjJNT_FREE:
                joint = model.joint(number)
                self.joints[joint.name] = data.joint(number).qpos.copy()
        twin.state.merge_state(other=simulation.world.state)
        twin.notify_state_change()

    def give(self, *, simulation: MujocoSim) -> None:
        """
        Puts it into a new copy whose simulation was started and has not moved yet.
        """
        model, data = simulation.simulator._mj_model, simulation.simulator._mj_data
        synchronizer = simulation.synchronizer
        for number in range(model.njnt):
            known = self.joints.get(model.joint(number).name)
            if known is not None:
                data.joint(number).qpos[:] = known
        mujoco.mj_forward(model, data)
        synchronizer._position_set_points.update(
            {
                each: point
                for each, point in self.set_points.items()
                if each in simulation.world.state
            }
        )
        synchronizer._command_actuators()


def put_outcome_into(*, world: World, trial: PutDownTrial) -> None:
    """
    Puts everything loose where it was at the end of a trial, so that the next action
    can be tried from there.

    :param world: A copy of the digital twin, never the twin itself: a trial is only a
        guess at what will happen.
    """
    for thing in trial.things:
        body = world.get_body_by_name(name=thing.name)
        if not isinstance(body.parent_connection, Connection6DoF):
            continue
        body.parent_connection.origin = world.transform(
            spatial_object=_as_transformation(pose=thing.final_pose, world=world),
            target_frame=body.parent_connection.parent,
        )


def _as_transformation(
    *, pose: tuple[tuple[float, ...], ...], world: World
) -> HomogeneousTransformationMatrix3Dimensional:
    """
    :return: A 4x4 matrix as a pose in the frame of the world.
    """
    return HomogeneousTransformationMatrix3Dimensional(
        data=np.array(pose), reference_frame=world.root
    )
