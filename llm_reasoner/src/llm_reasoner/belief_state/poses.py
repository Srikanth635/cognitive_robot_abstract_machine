"""
Poses as a model states them: a position and orientation in the frame of a body of the
believed world, or in the world's own frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any

from llm_reasoner.subagents import StatementForm
from llm_reasoner.world.naming import HandleRegistry


# %% names
class PoseKey(StrEnum):
    """
    The keys of a pose a model states.
    """

    FRAME = "frame"
    """
    The handle of the body the pose is given in.
    """

    X = "x"
    """
    The position along the frame's x axis.
    """

    Y = "y"
    """
    The position along the frame's y axis.
    """

    Z = "z"
    """
    The position along the frame's z axis.
    """

    ROLL = "roll"
    """
    The rotation about the frame's x axis.
    """

    PITCH = "pitch"
    """
    The rotation about the frame's y axis.
    """

    YAW = "yaw"
    """
    The rotation about the frame's z axis.
    """


class PoseProblem(StrEnum):
    """
    Why a pose a model states cannot be read, as the model is told.
    """

    NOT_A_POSE = (
        "Expected an object of numbers under the keys x, y, z, roll, pitch and yaw as "
        "the field's form says, and optionally the handle of a body under frame."
    )
    """
    Something other than a pose is given where a pose is taken.
    """

    FRAME_NAMES_NO_BODY = "The frame is no handle of a body of the believed world."
    """
    A pose is given in a frame that names no body.
    """


# %% a pose a model states
@dataclass(frozen=True, kw_only=True)
class StatedPose:
    """
    A pose as a model states it, in the frame of a body of the believed world or in the
    world's own frame.
    """

    pose_type: type[Pose | Pose2D]
    """
    Whether the pose is one in space or one on the floor.
    """

    statement: Any
    """
    The pose in the form a model states it.
    """

    handles: HandleRegistry
    """
    The handles naming the bodies a pose may be given in.
    """

    world_frame: KinematicStructureEntity
    """
    The frame of a pose that names none.
    """

    @classmethod
    def from_pose(
        cls,
        *,
        pose: Pose | Pose2D,
        handles: HandleRegistry,
        world_frame: KinematicStructureEntity,
    ) -> StatedPose:
        """
        :param pose: A pose of the believed world.
        :param handles: The handles naming the bodies a pose may be given in.
        :param world_frame: The frame left unnamed in the statement.
        :return: The pose as a model states it, its frame named by the handle of its
            body unless it is the world's frame.
        """
        statement: dict[str, Any] = {
            PoseKey.X: float(pose.x),
            PoseKey.Y: float(pose.y),
        }
        if isinstance(pose, Pose):
            statement.update(
                {
                    PoseKey.Z: float(pose.z),
                    PoseKey.ROLL: float(pose.roll),
                    PoseKey.PITCH: float(pose.pitch),
                }
            )
        statement[PoseKey.YAW] = float(pose.yaw)
        if pose.reference_frame is not None and pose.reference_frame is not world_frame:
            statement[PoseKey.FRAME] = handles.handle_of(
                individual=pose.reference_frame
            )
        return cls(
            pose_type=type(pose),
            statement=statement,
            handles=handles,
            world_frame=world_frame,
        )

    @property
    def is_planar(self) -> bool:
        """
        Whether the pose is one on the floor.
        """
        return issubclass(self.pose_type, Pose2D)

    @property
    def required_keys(self) -> set[PoseKey]:
        """
        The keys the pose has to state.
        """
        if self.is_planar:
            return {PoseKey.X, PoseKey.Y}
        return {PoseKey.X, PoseKey.Y, PoseKey.Z}

    @property
    def known_keys(self) -> set[PoseKey]:
        """
        The keys the pose may state.
        """
        if self.is_planar:
            return {PoseKey.FRAME, PoseKey.X, PoseKey.Y, PoseKey.YAW}
        return set(PoseKey)

    def problem(self) -> PoseProblem | None:
        """
        :return: What is wrong with the pose, or ``None`` when nothing is.
        """
        if not isinstance(self.statement, Mapping):
            return PoseProblem.NOT_A_POSE
        keys = set(self.statement)
        numbers = [self.statement[key] for key in keys - {PoseKey.FRAME}]
        if not self.required_keys <= keys <= self.known_keys or not all(
            isinstance(number, (int, float)) and not isinstance(number, bool)
            for number in numbers
        ):
            return PoseProblem.NOT_A_POSE
        if PoseKey.FRAME in keys and not isinstance(
            self._named_frame(), KinematicStructureEntity
        ):
            return PoseProblem.FRAME_NAMES_NO_BODY
        return None

    def decode(self) -> Pose | Pose2D:
        """
        :return: The pose; it has to have no problem.
        """
        frame = (
            self.world_frame
            if PoseKey.FRAME not in self.statement
            else self._named_frame()
        )
        if self.is_planar:
            return Pose2D.from_xy_yaw(
                x=self.statement[PoseKey.X],
                y=self.statement[PoseKey.Y],
                yaw=self.statement.get(PoseKey.YAW, 0.0),
                reference_frame=frame,
            )
        return Pose.from_xyz_rpy(
            x=self.statement[PoseKey.X],
            y=self.statement[PoseKey.Y],
            z=self.statement[PoseKey.Z],
            roll=self.statement.get(PoseKey.ROLL, 0.0),
            pitch=self.statement.get(PoseKey.PITCH, 0.0),
            yaw=self.statement.get(PoseKey.YAW, 0.0),
            reference_frame=frame,
        )

    def _named_frame(self) -> Any:
        """
        :return: The individual the frame's handle names, or ``None`` when it names
            none.
        """
        handle = self.statement[PoseKey.FRAME]
        if not isinstance(handle, str) or self.handles.naming_error(handle=handle):
            return None
        return self.handles.individual_of(handle=handle)


# %% the form poses are stated in
@dataclass(kw_only=True)
class PoseStatementForm(StatementForm):
    """
    States poses in space and on the floor of the believed world as
    :class:`StatedPose` does.
    """

    handles: HandleRegistry
    """
    The handles naming the bodies a pose may be given in.
    """

    world_frame: KinematicStructureEntity
    """
    The frame of a pose that names none.
    """

    @property
    def stated_types(self) -> tuple[type, ...]:
        return (Pose, Pose2D)

    def state_value(self, *, value: Any) -> Any:
        if not isinstance(value, (Pose, Pose2D)):
            return None
        return StatedPose.from_pose(
            pose=value, handles=self.handles, world_frame=self.world_frame
        ).statement

    def statement_problem(self, *, value_type: type, statement: Any) -> str | None:
        return self._stated_pose(value_type=value_type, statement=statement).problem()

    def read_statement(self, *, value_type: type, statement: Any) -> Any:
        return self._stated_pose(value_type=value_type, statement=statement).decode()

    def _stated_pose(self, *, value_type: type, statement: Any) -> StatedPose:
        """
        :param value_type: One of :attr:`stated_types`.
        :param statement: A pose of that type as a model states it.
        :return: The pose as stated, in the believed world.
        """
        return StatedPose(
            pose_type=value_type,
            statement=statement,
            handles=self.handles,
            world_frame=self.world_frame,
        )
