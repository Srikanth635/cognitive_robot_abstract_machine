"""
Weighs a thing in MuJoCo by what a hand has to push up to carry it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass(frozen=True, kw_only=True)
class CarriedMoment:
    """
    One moment at which nothing but the hand touched the thing.
    """

    second: float
    """
    When it was, in seconds.
    """

    push_up: float
    """
    How hard the hand pushed the thing up, in newtons.
    """

    rising_speed: float
    """
    How fast the centre of mass of the thing went up, in m/s.
    """


@dataclass(kw_only=True)
class CarriedWeight:
    r"""
    What a thing weighs, by the forces of the hand that carries it.

    A hand that pushes up with :math:`F` over a time :math:`T` and makes the thing faster
    by :math:`\Delta v` has carried the mass :math:`m = \int F\,dt\, /\, (g T + \Delta v)`.
    So the thing may move meanwhile.
    """

    model: mujoco.MjModel
    """
    What MuJoCo knows of the bodies.
    """

    data: mujoco.MjData
    """
    Where they are now, and what presses on what.
    """

    thing_name: str
    """
    The name of the body of the thing.
    """

    robot_names: frozenset[str]
    """
    The names of the bodies of the robot.
    """

    shortest: float = 0.5
    """
    How long it has to be carried at least before its weight counts, in seconds.
    """

    moments: list[CarriedMoment] = field(default_factory=list, init=False, repr=False)
    """
    What was seen since the thing was last touched by something else, in its order.
    """

    longest: list[CarriedMoment] = field(default_factory=list, init=False, repr=False)
    """
    The longest time that it was carried without a break.
    """

    def look(self) -> None:
        """
        Notes what the hand does now, or that something else has touched the thing.
        """
        push_up = self._push_up()
        if push_up is None:
            self.moments = []
            return
        self.moments.append(
            CarriedMoment(
                second=float(self.data.time),
                push_up=push_up,
                rising_speed=self._rising_speed(),
            )
        )
        if self._duration(moments=self.moments) >= self._duration(moments=self.longest):
            self.longest = self.moments

    @property
    def mass(self) -> float | None:
        """
        How much the thing weighs, in kilograms; none if it was not carried long enough.
        """
        duration = self._duration(moments=self.longest)
        if duration < self.shortest:
            return None
        seconds, pushes = (
            [each.second for each in self.longest],
            [each.push_up for each in self.longest],
        )
        gained = self.longest[-1].rising_speed - self.longest[0].rising_speed
        gravity = -float(self.model.opt.gravity[2])
        return float(np.trapezoid(pushes, seconds) / (gravity * duration + gained))

    @staticmethod
    def _duration(*, moments: list[CarriedMoment]) -> float:
        """
        :return: How long it took from the first moment to the last, in seconds.
        """
        return moments[-1].second - moments[0].second if moments else 0.0

    def _push_up(self) -> float | None:
        """
        :return: How hard the robot pushes the thing up now, in newtons; none if it does
            not touch it, or something else does.
        """
        thing = self.model.body(self.thing_name).id
        pushes, force = [], np.zeros(6)
        for number in range(self.data.ncon):
            contact = self.data.contact[number]
            first, second = (int(each) for each in self.model.geom_bodyid[contact.geom])
            if thing not in (first, second):
                continue
            mujoco.mj_contactForce(self.model, self.data, number, force)
            if force[0] <= 0:
                continue
            other = second if first == thing else first
            if self.model.body(other).name not in self.robot_names:
                return None
            # The rows of the frame are its axes, and the force acts on the second body.
            upwards = float(force[:3] @ contact.frame.reshape(3, 3)[:, 2])
            pushes.append(upwards if second == thing else -upwards)
        return sum(pushes) if pushes else None

    def _rising_speed(self) -> float:
        """
        :return: How fast the centre of mass of the thing goes up now, in m/s.
        """
        speeds = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.model.body(self.thing_name).id,
            speeds,
            0,
        )
        return float(speeds[5])
