"""
The kinds of grasp that parameters place on a thing: what each parameter is called, which
values a grasp has for them, and which ranges a grasp strategy allows them on a thing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from krrood.bounds import Bounds
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from semantic_digital_twin.grasping.axial_grasp import AxialGrasp
from semantic_digital_twin.grasping.grasp_strategies import (
    AxialGraspStrategy,
    GraspStrategy,
    GraspT,
    SurfaceGraspStrategy,
)
from semantic_digital_twin.grasping.object_relative_grasp import ObjectRelativeGrasp
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from scipy.spatial.transform import Rotation
from typing_extensions import Generic, TypeVar

from llm_reasoner.belief_state.grasp_outcomes import GraspAxis
from llm_reasoner.belief_state.exceptions import (
    GraspOfUnknownKind,
    GraspStrategyOfUnknownKind,
)

StrategyT = TypeVar("StrategyT", bound=GraspStrategy)


# %% the parameters
class GraspParameter(StrEnum):
    """
    The parameters grasps are placed on a thing by, as a model is told them.
    """

    YAW = "yaw"
    """
    The side of the thing a surface grasp lies on, as an angle about its vertical axis.
    """

    HEIGHT = "height"
    """
    How high up the thing a surface grasp lies, as a fraction of the thing's height.
    """

    DEPTH = "depth"
    """
    How far behind the thing's surface the fingers of a surface grasp close.
    """

    PITCH = "pitch"
    """
    How far the approach of a surface grasp is tilted from straight down.
    """

    ROLL = "roll"
    """
    How far the closing direction of a surface grasp is turned about its approach.
    """

    POSITION = "position"
    """
    Where along the thing's axis an axial grasp closes, as a fraction of the axis.
    """

    ANGLE = "angle"
    """
    How far the approach of an axial grasp is turned about the thing's axis.
    """


@dataclass(frozen=True, kw_only=True)
class ParameterEffect:
    """
    What raising one parameter of a grasp by one unit does to where the grasp takes
    hold, in the axes of the grasp itself and to first order.
    """

    turn: dict[GraspAxis, float]
    """
    How far the grasp turns about each of its axes, as a rotation vector in radians.
    """

    shift: dict[GraspAxis, float]
    """
    How far the grasp moves along each of its axes, in metres.
    """


# %% the kinds of grasp
@dataclass(kw_only=True)
class GraspKind(Generic[GraspT, StrategyT], SubClassSafeGeneric, ABC):
    """
    One kind of grasp that parameters place on a thing, with the strategies that say
    where grasps of the kind are allowed.
    """

    @classproperty
    def grasp_type(cls) -> type[GraspT]:
        """
        The type of the grasps of this kind.
        """
        return cls.get_type_of_generic_parameter(parameter=GraspT)

    @classproperty
    def strategy_type(cls) -> type[StrategyT]:
        """
        The type of the strategies that allow grasps of this kind.
        """
        return cls.get_type_of_generic_parameter(parameter=StrategyT)

    @classproperty
    @abstractmethod
    def parameters(cls) -> list[GraspParameter]:
        """
        The parameters a grasp of this kind is placed by.
        """

    @abstractmethod
    def parameter_values(self, *, grasp: GraspT) -> dict[GraspParameter, float]:
        """
        :param grasp: A grasp of this kind.
        :return: The value the grasp has for each of :attr:`parameters`, in their
            order.
        """

    @abstractmethod
    def placed_grasp(
        self, *, parameter_values: Mapping[GraspParameter, float]
    ) -> GraspT:
        """
        :param parameter_values: A value for each of :attr:`parameters`.
        :return: The grasp of this kind with those values.
        """

    def parameter_effects(
        self, *, grasp: GraspT, graspable: IsGraspable, parameter_step: float = 1e-4
    ) -> dict[GraspParameter, ParameterEffect]:
        """
        :param grasp: A grasp of this kind.
        :param graspable: The thing the grasp is placed on.
        :param parameter_step: How far each parameter is raised to see what it does.
        :return: What raising each of :attr:`parameters` does to the grasp where it
            lies on the thing.
        """
        values = self.parameter_values(grasp=grasp)
        thing_T_grasp = self._grasp_frame(parameter_values=values, graspable=graspable)
        effects: dict[GraspParameter, ParameterEffect] = {}
        for parameter in self.parameters:
            raised = {**values, parameter: values[parameter] + parameter_step}
            grasp_T_raised = np.linalg.inv(thing_T_grasp) @ self._grasp_frame(
                parameter_values=raised, graspable=graspable
            )
            turn = Rotation.from_matrix(grasp_T_raised[:3, :3]).as_rotvec()
            effects[parameter] = ParameterEffect(
                turn={
                    axis: float(value / parameter_step)
                    for axis, value in zip(GraspAxis, turn)
                },
                shift={
                    axis: float(value / parameter_step)
                    for axis, value in zip(GraspAxis, grasp_T_raised[:3, 3])
                },
            )
        return effects

    def parameter_values_turned(
        self, *, grasp: GraspT, graspable: IsGraspable, turn: Mapping[GraspAxis, float]
    ) -> dict[GraspParameter, float]:
        """
        :param grasp: A grasp of this kind.
        :param graspable: The thing the grasp is placed on.
        :param turn: A turn of the grasp about its own axes, as a rotation vector in
            radians.
        :return: The values of the grasp of this kind that comes nearest the given one
            turned so, changing the parameters as little as that takes.
        """
        effects = self.parameter_effects(grasp=grasp, graspable=graspable)
        turn_by_parameter = np.array(
            [
                [effects[parameter].turn[axis] for parameter in self.parameters]
                for axis in GraspAxis
            ]
        )
        changes = np.linalg.lstsq(
            turn_by_parameter, np.array([turn[axis] for axis in GraspAxis]), rcond=None
        )[0]
        values = self.parameter_values(grasp=grasp)
        return {
            parameter: values[parameter] + float(change)
            for parameter, change in zip(self.parameters, changes)
        }

    def _grasp_frame(
        self,
        *,
        parameter_values: Mapping[GraspParameter, float],
        graspable: IsGraspable,
    ) -> np.ndarray:
        """
        :return: Where the grasp with those values takes hold of the thing, as a
            transform in the frame its grasps are placed in.
        """
        placed = self.placed_grasp(parameter_values=parameter_values)
        return placed.grasp_candidate(graspable=graspable).grasp_pose.to_np()

    @abstractmethod
    def allowed_ranges(
        self, *, strategy: StrategyT, graspable: IsGraspable
    ) -> dict[GraspParameter, Bounds[float]]:
        """
        :param strategy: A strategy allowing grasps of this kind.
        :param graspable: The thing the grasps are placed on.
        :return: The range the strategy allows each parameter of the kind on the thing,
            in the unit a grasp has its value in.
        :raises NoGraspGeometry: If the thing has no shape the ranges are measured on.
        """


@dataclass(kw_only=True)
class SurfaceGraspKind(GraspKind[SurfaceGrasp, SurfaceGraspStrategy]):
    """
    The grasps placed on the surface of a thing around its vertical axis.
    """

    @classproperty
    def parameters(cls) -> list[GraspParameter]:
        return [
            GraspParameter.YAW,
            GraspParameter.HEIGHT,
            GraspParameter.DEPTH,
            GraspParameter.PITCH,
            GraspParameter.ROLL,
        ]

    def parameter_values(self, *, grasp: SurfaceGrasp) -> dict[GraspParameter, float]:
        return {
            GraspParameter.YAW: grasp.yaw,
            GraspParameter.HEIGHT: grasp.height,
            GraspParameter.DEPTH: grasp.depth,
            GraspParameter.PITCH: grasp.pitch,
            GraspParameter.ROLL: grasp.roll,
        }

    def placed_grasp(
        self, *, parameter_values: Mapping[GraspParameter, float]
    ) -> SurfaceGrasp:
        return SurfaceGrasp(
            yaw=parameter_values[GraspParameter.YAW],
            height=parameter_values[GraspParameter.HEIGHT],
            depth=parameter_values[GraspParameter.DEPTH],
            pitch=parameter_values[GraspParameter.PITCH],
            roll=parameter_values[GraspParameter.ROLL],
        )

    def allowed_ranges(
        self, *, strategy: SurfaceGraspStrategy, graspable: IsGraspable
    ) -> dict[GraspParameter, Bounds[float]]:
        surface = graspable.grasp_surface()
        depth_unit = strategy.depth_unit(graspable=graspable, surface=surface)
        return {
            GraspParameter.YAW: strategy.yaw,
            GraspParameter.HEIGHT: strategy.grasped_heights(surface),
            GraspParameter.DEPTH: Bounds(
                lower=strategy.depth.lower * depth_unit,
                upper=strategy.depth.upper * depth_unit,
            ),
            GraspParameter.PITCH: strategy.pitch,
            GraspParameter.ROLL: strategy.roll,
        }


@dataclass(kw_only=True)
class AxialGraspKind(GraspKind[AxialGrasp, AxialGraspStrategy]):
    """
    The grasps of an elongated thing that close across its axis.
    """

    @classproperty
    def parameters(cls) -> list[GraspParameter]:
        return [GraspParameter.POSITION, GraspParameter.ANGLE]

    def parameter_values(self, *, grasp: AxialGrasp) -> dict[GraspParameter, float]:
        return {
            GraspParameter.POSITION: grasp.position,
            GraspParameter.ANGLE: grasp.angle,
        }

    def placed_grasp(
        self, *, parameter_values: Mapping[GraspParameter, float]
    ) -> AxialGrasp:
        return AxialGrasp(
            position=parameter_values[GraspParameter.POSITION],
            angle=parameter_values[GraspParameter.ANGLE],
        )

    def allowed_ranges(
        self, *, strategy: AxialGraspStrategy, graspable: IsGraspable
    ) -> dict[GraspParameter, Bounds[float]]:
        return {
            GraspParameter.POSITION: strategy.position,
            GraspParameter.ANGLE: strategy.angle,
        }


# %% every kind of grasp
@dataclass(kw_only=True)
class GraspKinds:
    """
    The kinds of grasp that parameters place on a thing.
    """

    kinds: list[GraspKind] = field(
        default_factory=lambda: [SurfaceGraspKind(), AxialGraspKind()]
    )
    """
    Every kind of grasp.
    """

    def grasp_kind(self, *, grasp: ObjectRelativeGrasp) -> GraspKind:
        """
        :param grasp: A grasp placed on a thing by parameters.
        :return: The kind the grasp is of.
        :raises GraspOfUnknownKind: If the grasp is of none of :attr:`kinds`.
        """
        for kind in self.kinds:
            if isinstance(grasp, kind.grasp_type):
                return kind
        raise GraspOfUnknownKind(grasp_type_name=type(grasp).__name__)

    def strategy_kind(self, *, strategy: GraspStrategy) -> GraspKind:
        """
        :param strategy: A strategy saying where a thing may be grasped.
        :return: The kind of the grasps the strategy allows.
        :raises GraspStrategyOfUnknownKind: If the strategy allows grasps of none of
            :attr:`kinds`.
        """
        for kind in self.kinds:
            if isinstance(strategy, kind.strategy_type):
                return kind
        raise GraspStrategyOfUnknownKind(strategy_type_name=type(strategy).__name__)
