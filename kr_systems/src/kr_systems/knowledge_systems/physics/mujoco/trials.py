"""
Small scenes in MuJoCo that show whether a forecast is right.

They try out the law and not the traits: a scene is built with the same friction and
mass as the forecast, so it cannot tell whether a real thing has these. MuJoCo knows
neither breaking nor liquids, so there is no trial for a press, a landing or a spill.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np
from kr_systems import Evidence
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from semantic_digital_twin.physics.equations.projectile_motion import ProjectileMotion
from typing_extensions import Generic, TypeVar

from kr_systems.knowledge_systems.physics.forecasts import Case, Forecast, GripForecast, PushForecast

AnyForecast = TypeVar("AnyForecast", bound=Forecast)


class PartName(StrEnum):
    """
    What the parts of a scene are called.
    """

    THING = "thing"
    FLOOR = "floor"
    FINGER = "finger"


# %% what all trials have in common


@dataclass(eq=False, kw_only=True)
class Trial(Generic[AnyForecast], SubClassSafeGeneric, ABC):
    """
    Lets happen in MuJoCo what a forecast is about.
    """

    forecast: AnyForecast
    """
    What is tried out.
    """

    case: Case
    """
    Which end of the range of each trait the thing in the scene has.
    """

    timestep: float = 0.001
    """
    How far MuJoCo goes in one step, in seconds.
    """

    @abstractmethod
    def run(self) -> bool:
        """
        :return: Whether it went well.
        """

    def try_out(self) -> Evidence | None:
        """
        :return: The evidence that the forecast got from it; none if it could not tell.
        """
        # the scene has the friction and mass that were estimated, whatever they are
        said_by = self.forecast.said_by
        return self.forecast.compare(
            went_well=self.run(),
            source="MuJoCo",
            rests_on=() if said_by is None else (said_by,),
        )

    def _empty_scene(self) -> mujoco.MjSpec:
        """
        :return: A scene without anything in it, in which things do not creep.
        """
        scene = mujoco.MjSpec()
        scene.option.timestep = self.timestep
        scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        scene.option.impratio = 10
        scene.option.gravity = [0, 0, -ProjectileMotion.standard_gravity]
        return scene

    @staticmethod
    def _add_block(
        *,
        scene: mujoco.MjSpec,
        half_size: list[float],
        height: float,
        mass: float,
        friction: float,
    ) -> None:
        """
        Puts a block in the place of the thing, free to move.

        :param height: How high its middle is, in metres.
        :param friction: Its friction, which counts whatever it touches.
        """
        body = scene.worldbody.add_body(name=PartName.THING, pos=[0, 0, height])
        body.add_freejoint()
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half_size,
            mass=mass,
            friction=[friction, 0.005, 0.0001],
            priority=1,
        )


# %% the grip


@dataclass(eq=False, kw_only=True)
class GripTrial(Trial[GripForecast]):
    """
    Two fingers press on a block with a constant force and lift it.
    """

    half_width: float = 0.03
    """
    Half the width of the block, in metres.
    """

    duration: float = 1.0
    """
    For how long it has to stay in the grip, in seconds.
    """

    allowed_slip: float = 0.02
    """
    How far it may slide before it counts as lost, in metres.
    """

    def run(self) -> bool:
        return self.slip() <= self.allowed_slip

    def slip(self) -> float:
        """
        :return: How far the block slides between the fingers, in metres.
        """
        forecast, thing = self.forecast, self.forecast.thing
        scene = self._empty_scene()
        # Fingers that speed up upwards are the same as a stronger gravity.
        scene.option.gravity[2] -= forecast.acceleration
        mass = self.case.harming_value(trait=thing.mass)
        friction = self.case.helping_value(trait=thing.friction_in_hand)
        self._add_block(
            scene=scene,
            half_size=[self.half_width, 0.03, 0.06],
            height=0.0,
            mass=mass,
            friction=friction,
        )
        for side in (-1, 1):
            self._add_finger(scene=scene, side=side)
        model = scene.compile()
        data = mujoco.MjData(model)
        block = model.body(PartName.THING).id
        data.ctrl[:] = forecast.setting
        self._close(model=model, data=data, block=block)
        start = data.xpos[block].copy()
        data.xfrc_applied[block, 1] = forecast.sideways_force
        while data.time < self.duration:
            mujoco.mj_step(model, data)
        return float(np.linalg.norm(data.xpos[block] - start))

    def _add_finger(self, *, scene: mujoco.MjSpec, side: int) -> None:
        """
        :param side: -1 for the left finger, and 1 for the right one.
        """
        half_thickness = 0.005
        name = f"{PartName.FINGER} {side}"
        position = [side * (self.half_width + half_thickness), 0, 0]
        finger = scene.worldbody.add_body(name=name, pos=position)
        finger.add_joint(
            name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-side, 0, 0]
        )
        finger.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=[half_thickness, 0.5, 0.5], mass=0.1
        )
        motor = scene.add_actuator(
            name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT
        )
        motor.gainprm[0] = 1

    @staticmethod
    def _close(*, model: mujoco.MjModel, data: mujoco.MjData, block: int) -> None:
        """
        Lets the fingers take hold while something else still carries the block.
        """
        settling_time = 0.2
        weight = model.body_mass[block] * model.opt.gravity[2]
        data.xfrc_applied[block, 2] = -weight
        while data.time < settling_time:
            mujoco.mj_step(model, data)
        data.xfrc_applied[block, 2] = 0
        data.time = 0


# %% the push


@dataclass(eq=False, kw_only=True)
class PushTrial(Trial[PushForecast]):
    """
    A block on the floor is pushed harder and harder until it slides or tips.
    """

    mass: float = 0.5
    """
    How heavy the block is, in kilograms, which should make no difference.
    """

    rise_time: float = 4.0
    """
    How long it takes until the push would move the block in any case, in seconds.
    """

    sliding_distance: float = 0.005
    """
    How far it moves until it counts as sliding, in metres.
    """

    tipping_angle: float = 0.1
    """
    How far it leans until it counts as tipping, in radians.
    """

    def run(self) -> bool:
        push_height, thing = self.forecast.setting, self.forecast.thing
        base_radius = self.case.helping_value(trait=thing.base_radius)
        friction = self.case.harming_value(trait=thing.friction_on_surface)
        half_height = push_height
        scene = self._empty_scene()
        scene.worldbody.add_geom(
            name=PartName.FLOOR, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1]
        )
        self._add_block(
            scene=scene,
            half_size=[base_radius, base_radius, half_height],
            height=half_height,
            mass=self.mass,
            friction=friction,
        )
        model = scene.compile()
        data = mujoco.MjData(model)
        block = model.body(PartName.THING).id
        weight = self.mass * ProjectileMotion.standard_gravity
        force_in_any_case = 1.5 * weight * friction
        while data.time < 2 * self.rise_time:
            data.xfrc_applied[block, 0] = force_in_any_case * data.time / self.rise_time
            mujoco.mj_step(model, data)
            if data.xmat[block][8] < np.cos(self.tipping_angle):
                return False
            if self._foot_position(data=data, block=block) > self.sliding_distance:
                return True
        return True

    def _foot_position(self, *, data: mujoco.MjData, block: int) -> float:
        """
        :return: How far the middle of the base has moved along the push, in metres.
        """
        upwards = data.xmat[block].reshape(3, 3)[:, 2]
        return float(data.xpos[block][0] - self.forecast.setting * upwards[0])
