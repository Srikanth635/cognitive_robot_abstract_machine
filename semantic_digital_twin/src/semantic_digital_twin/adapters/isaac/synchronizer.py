"""
Keeping a world and its simulation in Isaac Sim in step with each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import numpy as np
import omni.usd
from physics_simulators.isaac_simulator import BodyPose, IsaacSimulator
from pxr import Usd
from scipy.spatial.transform import Rotation
from typing_extensions import Any

from semantic_digital_twin.adapters.isaac.exceptions import (
    ServoWithoutJointError,
    WorldStructureChangedUnderIsaacError,
)
from semantic_digital_twin.adapters.multi_sim import (
    MujocoConnectionJoints,
    SimulatorModelNames,
    MultiSimSynchronizer,
)
from semantic_digital_twin.adapters.usd.joints import TurningOrSlidingJoint
from semantic_digital_twin.adapters.usd.stage import UsdCustomDataKey
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
)
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    WheeledDrive,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.derivatives import Derivatives
from semantic_digital_twin.world_description.world_modification import (
    AddActuatorModification,
    AddConnectionModification,
    AddKinematicStructureEntityModification,
    RemoveActuatorModification,
    RemoveConnectionModification,
    RemoveKinematicStructureEntityModification,
)
from semantic_digital_twin.world_description.world_entity import (
    Connection,
    PositionServo,
    VelocityServo,
)

# %% what the stage stands for in the world


@dataclass(frozen=True, kw_only=True)
class MeasuringJoint:
    """
    A joint of the stage whose position is a degree of freedom of the world.
    """

    path: str
    """
    The path of the joint's prim.
    """

    degree_of_freedom: DegreeOfFreedom
    """
    The degree of freedom the joint measures.
    """

    multiplier: float
    """
    How far the joint moves per unit of the degree of freedom.
    """

    offset: float
    """
    Where the joint is when the degree of freedom is at zero.
    """

    odometry: bool
    """
    Whether the joint measures a wheeled drive's odometry, which is read back whatever
    drives it and never put where the world has it.
    """


@dataclass(frozen=True, kw_only=True)
class FreeBody:
    """
    A body of the stage free to move, standing for a body on a six degree of freedom
    connection of the world.
    """

    path: str
    """
    The path of the body's prim.
    """

    connection: Connection6DoF
    """
    The connection whose degrees of freedom place the body.
    """


# %% the synchronizer


@dataclass(eq=False, kw_only=True)
class IsaacSynchronizer(MultiSimSynchronizer):
    """
    Keeps a world and its simulation in Isaac Sim in step: servos follow the world's set
    points, joints no servo drives and free bodies are put where the world has them, and
    after each step they and the wheeled drives' odometry are read back into the world.

    .. warning::
        The world's structure must not change while it is simulated.
    """

    simulator: IsaacSimulator = field(kw_only=True)
    """
    The simulator the world is kept in step with.
    """

    _measuring_joints: list[MeasuringJoint] = field(init=False, default_factory=list)
    """
    Every joint of the stage that measures a degree of freedom of the world.
    """

    _commanded_joints: dict[UUID, str] = field(init=False, default_factory=dict)
    """
    The path of the joint a servo drives, by the id of the degree of freedom the servo
    commands.
    """

    _free_bodies: list[FreeBody] = field(init=False, default_factory=list)
    """
    Every body of the stage free to move.
    """

    _known_positions: dict[UUID, float] = field(init=False, default_factory=dict)
    """
    The position of each degree of freedom the simulation last had, by its id, to tell
    which ones the world has changed since.
    """

    _sent_controls: dict[str, float] = field(init=False, default_factory=dict)
    """
    The control last sent to each servo, by its name.
    """

    _connected: bool = field(init=False, default=False)
    """
    Whether the stage has been read, which needs the simulation started.
    """

    def connect(self) -> None:
        """
        Find what the started simulation's stage stands for in the world, and put the
        simulation where the world is: PhysX starts a joint where the stage states it,
        so only the joints the world has elsewhere are put where it has them.
        """
        prims = list(omni.usd.get_context().get_stage().Traverse())
        self._measuring_joints = self._measuring_joints_on(prims=prims)
        self._commanded_joints = self._commanded_joints_on(prims=prims)
        self._free_bodies = self._free_bodies_on(prims=prims)
        self.simulator.track_bodies(
            paths=[free_body.path for free_body in self._free_bodies]
        )
        self.simulator.track_actuators(joint_paths=self._joint_path_by_actuator_name())
        self.simulator.set_joint_positions(
            positions=self._joint_positions_to_put_on(prims=prims)
        )
        self.simulator.set_body_poses(
            poses={
                free_body.path: self._body_pose_of(
                    pose=free_body.connection.child.global_pose
                )
                for free_body in self._free_bodies
            }
        )
        self._connected = True
        self.read_back()

    # %% what the stage stands for in the world

    def _measuring_joints_on(self, *, prims: list[Usd.Prim]) -> list[MeasuringJoint]:
        """
        :param prims: The prims of the stage.
        :return: Every joint among them that measures a degree of freedom of the world.
        :raises WorldEntityWithIDNotFoundError: If a joint measures a degree of freedom
            the world does not have, as on a stage written from another world.
        """
        connections = self._connections_by_name()
        odometry = self._drive_degrees_of_freedom()
        measuring_joints = []
        for prim in prims:
            measured = prim.GetCustomDataByKey(
                UsdCustomDataKey.MEASURED_DEGREE_OF_FREEDOM.value
            )
            if measured is None:
                continue
            degree_of_freedom = self._world.get_world_entity_with_id_by_id(
                UUID(measured)
            )
            connection = connections.get(
                prim.GetCustomDataByKey(UsdCustomDataKey.NAME.value)
            )
            is_axis_joint = isinstance(connection, ActiveConnection1DOF)
            measuring_joints.append(
                MeasuringJoint(
                    path=str(prim.GetPath()),
                    degree_of_freedom=degree_of_freedom,
                    multiplier=connection.multiplier if is_axis_joint else 1.0,
                    offset=connection.offset if is_axis_joint else 0.0,
                    odometry=degree_of_freedom.id in odometry,
                )
            )
        return measuring_joints

    def _commanded_joints_on(self, *, prims: list[Usd.Prim]) -> dict[UUID, str]:
        """
        :param prims: The prims of the stage.
        :return: The path of the joint among them a servo drives, by the id of the
            degree of freedom the servo commands.
        :raises WorldEntityWithIDNotFoundError: If a joint is commanded through a
            degree of freedom the world does not have.
        """
        commanded_joints = {}
        for prim in prims:
            commanded = prim.GetCustomDataByKey(
                UsdCustomDataKey.COMMANDED_DEGREE_OF_FREEDOM.value
            )
            if commanded is None:
                continue
            degree_of_freedom = self._world.get_world_entity_with_id_by_id(
                UUID(commanded)
            )
            commanded_joints[degree_of_freedom.id] = str(prim.GetPath())
        return commanded_joints

    def _joint_path_by_actuator_name(self) -> dict[str, str]:
        """
        :return: The path of the joint each servo of the world drives, by the servo's
            name; a servo whose degree of freedom no joint commands is left out.
        """
        return {
            servo.name.name: self._commanded_joints[degree_of_freedom.id]
            for servo in self._world.actuators
            for degree_of_freedom in servo.dofs
            if degree_of_freedom.id in self._commanded_joints
        }

    def _free_bodies_on(self, *, prims: list[Usd.Prim]) -> list[FreeBody]:
        """
        :param prims: The prims of the stage.
        :return: Every body among them that is free to move.
        """
        bodies = {str(body.id): body for body in self._world.bodies}
        free_bodies = []
        for prim in prims:
            body = bodies.get(prim.GetCustomDataByKey(UsdCustomDataKey.ID.value))
            if body is None or not isinstance(body.parent_connection, Connection6DoF):
                continue
            free_bodies.append(
                FreeBody(path=str(prim.GetPath()), connection=body.parent_connection)
            )
        return free_bodies

    def _joint_positions_to_put_on(self, *, prims: list[Usd.Prim]) -> dict[str, float]:
        """
        :param prims: The prims of the stage.
        :return: Where the world has each joint among them that stands for one of its
            connections or drive axes and that the stage states elsewhere, by the path
            of its prim.
        """
        connections = self._connections_by_name()
        drive_degrees_of_freedom = self._drive_degrees_of_freedom()
        drive_axes = {
            degree_of_freedom.name.name: degree_of_freedom
            for degree_of_freedom in self._world.degrees_of_freedom
            if degree_of_freedom.id in drive_degrees_of_freedom
        }
        positions = {}
        for prim in prims:
            path = str(prim.GetPath())
            if path not in self.simulator.joint_paths:
                continue
            name = prim.GetCustomDataByKey(UsdCustomDataKey.NAME.value)
            if isinstance(connections.get(name), ActiveConnection1DOF):
                position = float(connections[name].position)
            elif name in drive_axes:
                position = float(self._world.state[drive_axes[name].id].position)
            else:
                continue
            if not TurningOrSlidingJoint.from_prim(prim=prim).is_stated_at(
                stage=prim.GetStage(), position=position
            ):
                positions[path] = position
        return positions

    def _connections_by_name(self) -> dict[str, Connection]:
        """
        :return: Every connection of the world, by its name.
        """
        return {
            connection.name.name: connection for connection in self._world.connections
        }

    def _drive_degrees_of_freedom(self) -> set[UUID]:
        """
        :return: The ids of the degrees of freedom of the world's wheeled drives.
        """
        return {
            degree_of_freedom.id
            for connection in self._world.connections
            if isinstance(connection, WheeledDrive)
            for degree_of_freedom in connection.dofs
        }

    # %% world to simulation

    def _on_state_change(self) -> None:
        if not self._connected:
            return
        with self._world._world_lock:
            self._command_servos()
            self._put_where_the_world_has_them()

    def command_actuators_from_world_state(self) -> None:
        """
        Command every servo with the set point the world gives it, whether it changed or
        not.
        """
        self._sent_controls.clear()
        self._command_servos()

    def _command_servos(self) -> None:
        """
        Command every servo whose control changed: a position servo's joint is driven
        towards its set point, a velocity servo's joint at it.
        """
        connections = {
            degree_of_freedom.id: connection
            for connection in self._world.connections
            for degree_of_freedom in connection.dofs
        }
        position_targets = {}
        velocity_targets = {}
        for servo in self._world.actuators:
            if not isinstance(servo, (PositionServo, VelocityServo)):
                continue
            [degree_of_freedom] = servo.dofs
            connection = connections.get(degree_of_freedom.id)
            control = (
                servo.set_point
                if connection is None
                # the realisation is asked for the servo's control alone, never for
                # the MuJoCo names a stage written as USD does not have
                else MujocoConnectionJoints.of(
                    connection, self._world, SimulatorModelNames()
                ).control_of(servo)
            )
            if self._sent_controls.get(servo.name.name) == control:
                continue
            path = self._commanded_joints.get(degree_of_freedom.id)
            if path is None:
                raise ServoWithoutJointError(servo_name=servo.name.name)
            targets = (
                position_targets
                if isinstance(servo, PositionServo)
                else velocity_targets
            )
            targets[path] = control
            self._sent_controls[servo.name.name] = control
        self.simulator.set_joint_position_targets(targets=position_targets)
        self.simulator.set_joint_velocity_targets(targets=velocity_targets)

    def _put_where_the_world_has_them(self) -> None:
        """
        Put the joints no servo drives, other than odometry, and the free bodies the
        world has moved where the world has them.
        """
        state = self._world.state
        servoed = self._servoed_degrees_of_freedom()
        joint_positions = {}
        for joint in self._measuring_joints:
            degree_of_freedom = joint.degree_of_freedom
            position = state[degree_of_freedom.id].position
            if (
                joint.odometry
                or degree_of_freedom.id in servoed
                or self._known(degree_of_freedom=degree_of_freedom, position=position)
            ):
                continue
            joint_positions[joint.path] = joint.multiplier * position + joint.offset
            self._known_positions[degree_of_freedom.id] = position
        self.simulator.set_joint_positions(positions=joint_positions)
        body_poses = {}
        for free_body in self._free_bodies:
            moved = False
            for degree_of_freedom in free_body.connection.dofs:
                position = state[degree_of_freedom.id].position
                if not self._known(
                    degree_of_freedom=degree_of_freedom, position=position
                ):
                    moved = True
                    self._known_positions[degree_of_freedom.id] = position
            if moved:
                body_poses[free_body.path] = self._body_pose_of(
                    pose=free_body.connection.child.global_pose
                )
        self.simulator.set_body_poses(poses=body_poses)

    # %% simulation to world

    def read_back(self) -> None:
        """
        Read the joints no servo drives, wheeled drives' odometry and the free bodies
        back into the world.
        """
        servoed = self._servoed_degrees_of_freedom()
        read_joints = [
            joint
            for joint in self._measuring_joints
            if joint.odometry or joint.degree_of_freedom.id not in servoed
        ]
        positions = self.simulator.joint_positions(
            paths=[joint.path for joint in read_joints]
        )
        degrees_of_freedom = [joint.degree_of_freedom for joint in read_joints] + [
            degree_of_freedom
            for free_body in self._free_bodies
            for degree_of_freedom in free_body.connection.passive_dofs
        ]
        values = np.concatenate(
            [
                [
                    (positions[joint.path] - joint.offset) / joint.multiplier
                    for joint in read_joints
                ],
                self._connection_positions(poses=self.simulator.body_poses()).ravel(),
            ]
        )
        state = self._world.state
        with self._world._world_lock:
            self._state_callback.pause()
            try:
                positions_row = state.positions.copy()
                positions_row[state.column_indices(degrees_of_freedom)] = values
                state.set_derivative(Derivatives.position, positions_row)
                self._known_positions.update(
                    zip(
                        (
                            degree_of_freedom.id
                            for degree_of_freedom in degrees_of_freedom
                        ),
                        values.tolist(),
                    )
                )
                self._world.notify_state_change()
                self._state_callback.update_previous_world_state()
            finally:
                self._state_callback.resume()

    def _connection_positions(self, *, poses: dict[str, BodyPose]) -> np.ndarray:
        """
        :param poses: Where the simulation has each free body, by the path of its prim.
        :return: The positions of the degrees of freedom of each free body's
            connection that put the body there, one row per free body in the order of
            :attr:`~semantic_digital_twin.world_description.connections.Connection6DoF.passive_dofs`.
        """
        if not self._free_bodies:
            return np.empty((0, 0))
        body_poses = [poses[free_body.path] for free_body in self._free_bodies]
        world_T_body = np.tile(np.eye(4), (len(body_poses), 1, 1))
        world_T_body[:, :3, 3] = [pose.position for pose in body_poses]
        world_T_body[:, :3, :3] = Rotation.from_quat(
            [pose.orientation for pose in body_poses], scalar_first=True
        ).as_matrix()
        world_T_connection = np.array(
            [
                self._world.compute_forward_kinematics_np(
                    self._world.root, free_body.connection.parent
                )
                @ free_body.connection.parent_T_connection_expression.to_np()
                for free_body in self._free_bodies
            ]
        )
        connection_T_body = np.linalg.inv(world_T_connection) @ world_T_body
        return np.hstack(
            [
                connection_T_body[:, :3, 3],
                Rotation.from_matrix(connection_T_body[:, :3, :3]).as_quat(),
            ]
        )

    # %% servo positions

    def servo_positions(self, *, servo_names: list[str]) -> dict[str, float]:
        """
        :param servo_names: The names of servos of the world.
        :return: The position of the joint each servo drives, by the servo's name.
        :raises WorldEntityNotFoundError: If the world has no servo of one of the names.
        """
        servos = {servo.name.name: servo for servo in self._world.actuators}
        paths = {}
        for servo_name in servo_names:
            if servo_name not in servos:
                raise WorldEntityNotFoundError(servo_name)
            [degree_of_freedom] = servos[servo_name].dofs
            paths[servo_name] = self._commanded_joints[degree_of_freedom.id]
        positions = self.simulator.joint_positions(paths=list(paths.values()))
        return {name: positions[path] for name, path in paths.items()}

    # %% structure

    def on_model_change(self, **kwargs: Any) -> None:
        for modification in self._world.modification_history[-1]:
            if isinstance(
                modification,
                AddKinematicStructureEntityModification
                | RemoveKinematicStructureEntityModification,
            ):
                changed = modification.kinematic_structure_entity
            elif isinstance(
                modification, AddConnectionModification | RemoveConnectionModification
            ):
                changed = modification.connection
            elif isinstance(
                modification, AddActuatorModification | RemoveActuatorModification
            ):
                changed = modification.actuator
            else:
                continue
            raise WorldStructureChangedUnderIsaacError(entity_name=changed.name.name)

    def _servoed_degrees_of_freedom(self) -> set[UUID]:
        """
        :return: The ids of the degrees of freedom a servo of the world drives.
        """
        return {
            degree_of_freedom.id
            for servo in self._world.actuators
            for degree_of_freedom in servo.dofs
        }

    @staticmethod
    def _body_pose_of(*, pose: HomogeneousTransformationMatrix) -> BodyPose:
        """
        :param pose: A body's pose in the world.
        :return: The pose as Isaac Sim takes it.
        """
        x, y, z, w = pose.quaternion.to_np()
        return BodyPose(
            position=pose.position.to_np()[:3], orientation=np.array([w, x, y, z])
        )

    def _known(self, *, degree_of_freedom: DegreeOfFreedom, position: float) -> bool:
        """
        :return: Whether the simulation already has the degree of freedom at the
            position.
        """
        return self._known_positions.get(degree_of_freedom.id) == position
