"""
What an arm gets to from where the robot stands, worked out before it is tried.

A try moves the whole robot in a copy of the world and takes seconds. Whether the joints
allow a pose at all is known in a fraction of that, from the joints and their limits in
the digital twin alone. So it holds for every robot, and for everything that is reached.
What the arm would touch on the way there is still up to the try.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from kr_systems.cram_interface.robots import AbstractRobot, Arm, HasMobileBase
from kr_systems.cram_interface.world import ScrewAxisConnection
from scipy.spatial.transform import Rotation

Frames = np.ndarray
"""
Many frames at once, each as a matrix of 4 x 4.
"""


@dataclass(frozen=True, kw_only=True)
class Joint:
    """
    One joint between the base and the hand.
    """

    before: np.ndarray
    """
    From the joint before it to this one, as a matrix.
    """

    turns_about: np.ndarray
    """
    What it turns about, for each unit that it moves.
    """

    goes_along: np.ndarray
    """
    Where it goes, for each unit that it moves.
    """

    variable: int
    """
    The number of what moves it. Two joints can share it.
    """

    factor: float = 1.0
    """
    How far it moves for each unit of that.
    """

    offset: float = 0.0
    """
    Where it is when that is at zero.
    """


@dataclass(frozen=True, kw_only=True)
class Range:
    """
    How far something moves.
    """

    name: str
    """
    What the digital twin calls the joint.
    """

    lower: float
    """
    The least position it gets to.
    """

    upper: float
    """
    The most.
    """

    now: float
    """
    Where it is.
    """

    is_endless: bool = False
    """
    Whether it turns round and round.
    """


@dataclass(frozen=True, kw_only=True)
class Attempt:
    """
    How close the hand can come to a pose.
    """

    position_error: float
    """
    How far off it stays at best, in m.
    """

    rotation_error: float
    """
    By how much it is turned wrongly then, in radians.
    """

    at_its_limit: str | None
    """
    The joint that lets it go no further, if there is one.
    """

    positions: np.ndarray
    """
    Where the joints are then, those of the base first if it moves too.
    """

    @property
    def succeeds(self) -> bool:
        """
        Whether the hand gets there, as exactly as a motion has to.
        """
        return self.position_error < 0.004 and self.rotation_error < 0.02


@dataclass(kw_only=True, eq=False)
class ReachOfAnArm:
    """
    Works out from the joints alone whether a hand gets to a pose.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    arm: Arm
    """
    The arm that reaches.
    """

    beginnings: int = 48
    """
    From how many positions of the joints it is searched, since a search from one alone
    can end where it goes no further.
    """

    steps: int = 60
    """
    How many steps each of them takes at most.
    """

    base_leeway: float = 1.0
    """
    How far a base that moves with the arm goes from where the robot stands, in m.
    """

    is_base_free: bool = False
    """
    Whether to look as if the base went along, also for a robot that first drives and
    then reaches. What the hand does not get to then, it gets to from nowhere.

    A robot without a mobile base stays where it is.
    """

    # %% asking

    def along(
        self, *, poses: Sequence[Pose3Dimensional], standing: Pose2Dimensional
    ) -> list[Attempt]:
        """
        :param poses: Where the frame of the tool is to be, one pose after the other.
        :param standing: Where the robot stands.
        :return: How close it comes to each of them, up to the first that it does not
            get to.
        """
        world = self.robot._world
        goals = [
            world.transform(spatial_object=each, target_frame=world.root).to_np()
            for each in poses
        ]
        stands = world.transform(spatial_object=standing.pose, target_frame=world.root)
        return self.along_matrices(goals=goals, stands=stands.to_np())

    def along_matrices(
        self, *, goals: list[np.ndarray], stands: np.ndarray
    ) -> list[Attempt]:
        """
        :return: As :meth:`along`, with everything as matrices in the world.
        """
        found, beginnings = [], self._beginnings
        for goal in goals:
            reached, best = self._search(
                beginnings=beginnings, goal=np.linalg.inv(stands) @ goal
            )
            found.append(best)
            if not len(reached):
                break
            # the next pose is searched from where this one was reached
            beginnings = reached
        return found

    def which_get_along(
        self, *, ways: list[list[np.ndarray]], stands: np.ndarray
    ) -> list[bool]:
        """
        The same as :meth:`along_matrices` for many ways at once, which is much faster
        than one after the other.

        :param ways: Several ways of the hand, each one pose after the other, in the
            world.
        :param stands: Where the robot stands.
        :return: Whether the hand gets to every pose of each way.
        """
        stands_T_world = np.linalg.inv(stands)
        beginnings = {number: self._beginnings for number in range(len(ways))}
        for turn in range(max(map(len, ways), default=0)):
            goals = {
                number: stands_T_world @ ways[number][turn]
                for number in beginnings
                if turn < len(ways[number])
            }
            found = self._search_for_all(
                beginnings={number: beginnings[number] for number in goals}, goals=goals
            )
            for number in goals:
                if number in found:
                    beginnings[number] = found[number]
                else:
                    del beginnings[number]
        return [number in beginnings for number in range(len(ways))]

    # %% the joints

    @property
    def _base_moves(self) -> bool:
        """
        Whether the base moves together with the arm.
        """
        if not isinstance(self.robot, HasMobileBase):
            return False
        return self.is_base_free or self.robot.mobile_base.full_body_controlled

    @functools.cached_property
    def _moving(self) -> tuple[list[Joint], list[Range], np.ndarray]:
        """
        The joints between the base and the hand, the base first if it moves too; what
        moves them; and from the last of them to the frame of the tool.
        """
        joints, ranges, numbers, before = [], [], {}, np.eye(4)
        if self._base_moves:
            far = self.base_leeway
            for turns, goes, most in (
                ((0, 0, 0), (1, 0, 0), far),
                ((0, 0, 0), (0, 1, 0), far),
                ((0, 0, 1), (0, 0, 0), math.pi),
            ):
                joints.append(
                    Joint(
                        before=np.eye(4),
                        turns_about=np.array(turns, dtype=float),
                        goes_along=np.array(goes, dtype=float),
                        variable=len(ranges),
                    )
                )
                is_endless = most == math.pi
                ranges.append(
                    Range(
                        name="base",
                        lower=-most,
                        upper=most,
                        now=0.0,
                        is_endless=is_endless,
                    )
                )
        world = self.robot._world
        for each in world.compute_chain_of_connections(
            root=self.robot.root, tip=self.arm.end_effector.tool_frame
        ):
            if not isinstance(each, ScrewAxisConnection) or not each.is_controlled:
                before = before @ each.origin.to_np()
                continue
            moved_by = each.raw_dof
            if moved_by.id not in numbers:
                numbers[moved_by.id] = len(ranges)
                limits = moved_by.limits
                ends = limits.lower.position, limits.upper.position
                is_endless = None in ends
                ranges.append(
                    Range(
                        name=each.child.name.name,
                        lower=-math.pi if is_endless else float(ends[0]),
                        upper=math.pi if is_endless else float(ends[1]),
                        now=float(world.state[moved_by.id].position),
                        is_endless=is_endless,
                    )
                )
            axis = each.screw_axis
            joints.append(
                Joint(
                    before=before @ each.parent_T_connection_expression.to_np(),
                    turns_about=_three(axis.rotation_per_unit_position),
                    goes_along=_three(axis.translation_per_unit_position),
                    variable=numbers[moved_by.id],
                    factor=each.multiplier,
                    offset=each.offset,
                )
            )
            before = each.connection_T_child_expression.to_np()
        return joints, ranges, before

    @functools.cached_property
    def _limits(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The least and the most of everything that moves.
        """
        ranges = self._moving[1]
        return (
            np.array([-np.inf if each.is_endless else each.lower for each in ranges]),
            np.array([np.inf if each.is_endless else each.upper for each in ranges]),
        )

    @functools.cached_property
    def _beginnings(self) -> np.ndarray:
        """
        Where the joints are now, their middle, and positions drawn over all their ways,
        the same ones each time.
        """
        ranges = self._moving[1]
        lower = np.array([each.lower for each in ranges])
        upper = np.array([each.upper for each in ranges])
        now = np.clip([each.now for each in ranges], *self._limits)
        drawn = np.random.default_rng(0).uniform(
            lower, upper, size=(self.beginnings - 2, len(ranges))
        )
        return np.vstack([now, (lower + upper) / 2, drawn])

    # %% the search

    def _hand(self, *, positions: np.ndarray) -> tuple[Frames, np.ndarray]:
        """
        :param positions: Where everything is that moves, one row for each case.
        :return: Where the hand is, seen from where the robot stands, and how it goes and
            turns with each of them.
        """
        joints, ranges, last = self._moving
        cases = len(positions)
        hand = np.broadcast_to(np.eye(4), (cases, 4, 4))
        turns, goes, middles = [], [], []
        for each in joints:
            hand = hand @ each.before
            at = positions[:, each.variable] * each.factor + each.offset
            turning = hand[:, :3, :3] @ each.turns_about
            turns.append(turning * each.factor)
            goes.append(hand[:, :3, :3] @ each.goes_along * each.factor)
            middles.append(hand[:, :3, 3])
            hand = hand @ _moved(joint=each, at=at)
        hand = hand @ last
        change = np.zeros((cases, 6, len(ranges)))
        for each, turning, going, middle in zip(
            joints, turns, goes, middles, strict=True
        ):
            change[:, :3, each.variable] += going + np.cross(
                turning, hand[:, :3, 3] - middle
            )
            change[:, 3:, each.variable] += turning
        return hand, change

    def _search(
        self, *, beginnings: np.ndarray, goal: np.ndarray
    ) -> tuple[np.ndarray, Attempt]:
        """
        Goes from all beginnings at once towards the goal, step by step, and keeps every
        joint within its limits.

        :param goal: Where the hand is to be, seen from where the robot stands.
        :return: Every way of getting there that was found, and the closest one.
        """
        positions = beginnings.copy()
        for _ in range(self.steps):
            hand, change = self._hand(positions=positions)
            off = _difference(goal=goal, hand=hand)
            if _is_there(off).any():
                # the others may be close as well, but one is enough
                break
            positions = self._closer(positions=positions, change=change, off=off)
        hand, _ = self._hand(positions=positions)
        off = _difference(goal=goal, hand=hand)
        best = int(np.argmin(np.linalg.norm(off, axis=1)))
        attempt = Attempt(
            position_error=float(np.linalg.norm(off[best, :3])),
            rotation_error=float(np.linalg.norm(off[best, 3:])),
            at_its_limit=self._at_its_limit(positions=positions[best]),
            positions=positions[best],
        )
        return positions[_is_there(off)], attempt

    def _search_for_all(
        self, *, beginnings: dict[int, np.ndarray], goals: dict[int, np.ndarray]
    ) -> dict[int, np.ndarray]:
        """
        Like :meth:`_search`, for several goals together.

        :return: By the number of the goal, the ways of getting there that were found;
            nothing for a goal that the hand does not get to.
        """
        found: dict[int, np.ndarray] = {}
        if not goals:
            return found
        positions = np.vstack([*beginnings.values()])
        numbers = np.repeat([*beginnings], [len(each) for each in beginnings.values()])
        for turn in range(self.steps + 1):
            goal = np.stack([goals[number] for number in numbers])
            hand, change = self._hand(positions=positions)
            off = _difference(goal=goal, hand=hand)
            is_there = _is_there(off)
            for number in np.unique(numbers[is_there]):
                found[int(number)] = positions[is_there & (numbers == number)]
            is_open = ~np.isin(numbers, [*found])
            if turn == self.steps or not is_open.any():
                break
            numbers = numbers[is_open]
            positions = self._closer(
                positions=positions[is_open], change=change[is_open], off=off[is_open]
            )
        return found

    def _closer(
        self, *, positions: np.ndarray, change: np.ndarray, off: np.ndarray
    ) -> np.ndarray:
        """
        :param change: How each hand goes and turns with the joints.
        :param off: How far each hand has to go and to turn.
        :return: The positions one step further, within the limits of every joint.
        """
        lower, upper = self._limits
        step = np.zeros_like(positions)
        still = np.zeros(positions.shape, dtype=bool)
        for _ in range(2):
            # what is at its limit does not take part in a step out of it
            allowed = np.where(still[:, None], 0.0, change)
            transposed = allowed.transpose(0, 2, 1)
            size = np.linalg.norm(off, axis=1)[:, None, None]
            damped = allowed @ transposed + np.eye(6) * (1e-5 + 1e-2 * size**2)
            step = (transposed @ np.linalg.solve(damped, off[..., None]))[..., 0]
            still |= (positions + step > upper) & (positions > upper - 1e-6)
            still |= (positions + step < lower) & (positions < lower + 1e-6)
        most = np.abs(step).max(axis=1, keepdims=True)
        step *= np.minimum(1.0, 0.5 / np.maximum(most, 1e-9))
        return np.clip(positions + step, lower, upper)

    def _at_its_limit(self, *, positions: np.ndarray) -> str | None:
        """
        :return: The first joint that is at one of its limits.
        """
        lower, upper = self._limits
        is_at_the_end = (positions - lower < 1e-3) | (upper - positions < 1e-3)
        names = [each.name for each in self._moving[1]]
        return next((names[each] for each in np.flatnonzero(is_at_the_end)), None)


# %% many frames at once


def _three(vector) -> np.ndarray:
    """
    :return: The three numbers of a direction.
    """
    return np.asarray(vector.to_np(), dtype=float).reshape(-1)[:3]


def _crossing(vector: np.ndarray) -> np.ndarray:
    """
    :return: The matrix that does the same as the cross product with a vector.
    """
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _moved(*, joint: Joint, at: np.ndarray) -> Frames:
    """
    :param at: Where the joint is, for each case.
    :return: What the joint does to the frame behind it, as the digital twin has it.
    """
    turning = _crossing(joint.turns_about)
    sine, rest = np.sin(at)[:, None, None], (1 - np.cos(at))[:, None, None]
    frames = np.zeros((len(at), 4, 4))
    frames[:, :3, :3] = np.eye(3) + turning * sine + turning @ turning * rest
    along, across = joint.goes_along, turning @ joint.goes_along
    frames[:, :3, 3] = (
        along * at[:, None]
        + across * (1 - np.cos(at))[:, None]
        + turning @ across * (at - np.sin(at))[:, None]
    )
    frames[:, 3, 3] = 1
    return frames


def _difference(*, goal: np.ndarray, hand: Frames) -> np.ndarray:
    """
    :return: How far each hand has to go and to turn to be at the goal.
    """
    turned = goal[..., :3, :3] @ hand[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(turned).as_rotvec()
    return np.hstack([goal[..., :3, 3] - hand[:, :3, 3], rotation])


def _is_there(off: np.ndarray) -> np.ndarray:
    """
    :return: Which of the hands are where they are to be, as exactly as a motion has to.
    """
    return (np.linalg.norm(off[:, :3], axis=1) < 0.004) & (
        np.linalg.norm(off[:, 3:], axis=1) < 0.02
    )


def moved_by(*, joint: ScrewAxisConnection, at: float) -> np.ndarray:
    """
    :param joint: A joint of the digital twin.
    :param at: Where it is.
    :return: What it does to the frame behind it, as a matrix.
    """
    axis = joint.screw_axis
    own = Joint(
        before=np.eye(4),
        turns_about=_three(axis.rotation_per_unit_position),
        goes_along=_three(axis.translation_per_unit_position),
        variable=0,
    )
    return _moved(joint=own, at=np.array([at]))[0]
