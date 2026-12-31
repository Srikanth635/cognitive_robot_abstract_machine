"""
The movement of a robot, as it was seen while an action was tried without forces.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from cramph.executor import StatechartExecutor, TickingExecutorExtension
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    AbstractRobotPart,
    Sensor,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Callable, Self


@dataclass(frozen=True, kw_only=True)
class RecordedMotion:
    """
    Where the parts of a robot and the thing that it puts down were at each moment.
    """

    part_names: tuple[str, ...]
    """
    The names of the parts of the robot that have a shape.
    """

    placed_name: str
    """
    The name of the thing that is put down.
    """

    times: np.ndarray
    """
    The moments, in seconds.
    """

    part_poses: np.ndarray
    """
    The pose of each part at each moment, as 4x4 matrices in the frame of the world.
    """

    placed_poses: np.ndarray
    """
    The same for the thing.
    """

    holders: np.ndarray
    """
    The number of the part that holds the thing at each moment, or -1.
    """

    @property
    def release(self) -> int | None:
        """
        The first moment at which the hand has let go, if it ever does.
        """
        held = np.flatnonzero(self.holders >= 0)
        if not len(held) or held[-1] + 1 >= len(self.holders):
            return None
        return int(held[-1] + 1)

    def from_last_approach(
        self,
        *,
        approach: float = 0.15,
        longest: float = 8.0,
        is_clear: Callable[[int], bool] = lambda moment: True,
    ) -> Self:
        """
        Only the end of an action can knock something over beside the goal.

        :param approach: How far before the goal the thing is at the start, in metres.
        :param longest: How long it may go on at most once the hand has let go, in
            seconds. How long the way there takes depends on the speed that was chosen,
            so nothing is cut off before.
        :param is_clear: Whether nothing overlaps at a moment. If something does at the
            start, the part begins earlier, as far as the robot really moved there: a
            trial puts its base somewhere else from one moment to the next.
        :return: The part from there on, as long as the hand is near the goal.
        """
        release = self.release
        if release is None:
            return self
        goal = self.placed_poses[release - 1, :3, 3]
        away = np.linalg.norm(self.placed_poses[:, :3, 3] - goal, axis=1)
        before = np.flatnonzero(away[:release] > approach)
        first = int(before[-1]) + 1 if len(before) else 0
        first = self._clear_start(first=first, is_clear=is_clear)
        hand = self.part_poses[:, self.holders[release - 1], :3, 3]
        leaves = np.linalg.norm(hand - hand[release], axis=1)[release:] > approach
        last = release + int(np.argmax(leaves)) if leaves.any() else len(self.times) - 1
        last = min(
            last,
            int(np.searchsorted(self.times, self.times[release] + longest)),
            len(self.times) - 1,
        )
        span = slice(first, last + 1)
        return replace(
            self,
            times=self.times[span] - self.times[first],
            part_poses=self.part_poses[span],
            placed_poses=self.placed_poses[span],
            holders=self.holders[span],
        )

    def _clear_start(
        self, *, first: int, is_clear: Callable[[int], bool], leap: float = 0.1
    ) -> int:
        """
        :param leap: How far a thing cannot get from one moment to the next, in metres.
        :return: The last moment up to `first` at which nothing overlaps, or `first`
            itself if there is none.
        """
        position = self.placed_poses[:, :3, 3]
        for moment in range(first, -1, -1):
            if is_clear(moment):
                return moment
            if (
                moment
                and np.linalg.norm(position[moment] - position[moment - 1]) > leap
            ):
                break
        return first


@dataclass(kw_only=True)
class MotionRecorder(TickingExecutorExtension):
    """
    Watches an executor and writes down where everything is after each tick.
    """

    robot_bodies: list[Body]
    """
    The bodies of the robot that have a shape, in any copy of the world.
    """

    things: list[Body]
    """
    What the robot could put down, in any copy of the world.
    """

    _rows: list[tuple] = field(default_factory=list, init=False, repr=False)
    """
    What was seen so far.
    """

    @classmethod
    def for_robot(cls, *, robot: AbstractRobot) -> Self:
        """
        :return: A recorder for a robot with everything loose around it and whatever it
            holds.
        """
        world = robot._world
        annotated = {
            each.root.id
            for each in world.semantic_annotations
            if isinstance(each, HasRootBody)
            and not isinstance(each, (AbstractRobot, AbstractRobotPart, Sensor))
        }
        # What is in the hand counts as a part of the robot in the digital twin.
        own = [each for each in robot.bodies if each.id not in annotated]
        numbers = {each.id for each in own}
        things = [
            each
            for each in world.bodies_with_collision
            if each.id not in numbers
            and (
                isinstance(each.parent_connection, Connection6DoF)
                or each in robot.bodies
            )
        ]
        return cls(
            robot_bodies=[each for each in own if each.has_collision()], things=things
        )

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        self.look(world=executor.context.world, time=executor.time)

    def look(self, *, world: World, time: float) -> None:
        """
        Writes down where everything is now.
        """
        parts, things = (
            [
                world.get_kinematic_structure_entity_by_id(entity_id=each.id)
                for each in some
            ]
            for some in (self.robot_bodies, self.things)
        )
        numbers = {part.id: number for number, part in enumerate(parts)}

        def pose(body: Body) -> np.ndarray:
            return world.compute_forward_kinematics_np(root=world.root, tip=body).copy()

        def holder(thing: Body) -> int:
            above = thing.parent_kinematic_structure_entity
            while above is not None and above.id not in numbers:
                above = above.parent_kinematic_structure_entity
            return -1 if above is None else numbers[above.id]

        self._rows.append(
            (
                time,
                [pose(each) for each in parts],
                [pose(each) for each in things],
                [holder(each) for each in things],
            )
        )

    @property
    def put_down(self) -> list[Body]:
        """
        Everything that the hand let go of, the first one first.
        """
        if len(self._rows) < 2:
            return []
        held = np.array([row[3] for row in self._rows]) >= 0
        found = []
        for number, thing in enumerate(self.things):
            releases = np.flatnonzero(held[:-1, number] & ~held[1:, number])
            if len(releases):
                found.append((releases[-1], number))
        return [self.things[number] for _, number in sorted(found)]

    def motion(self, *, thing: Body) -> RecordedMotion:
        """
        :param thing: One of :attr:`things`.
        :return: How the robot moved it.
        """
        number = next(
            number for number, each in enumerate(self.things) if each.id == thing.id
        )
        times, parts, things, holders = map(np.array, zip(*self._rows))
        return RecordedMotion(
            part_names=tuple(str(each.name.name) for each in self.robot_bodies),
            placed_name=str(thing.name.name),
            times=times,
            part_poses=parts,
            placed_poses=things[:, number],
            holders=holders[:, number],
        )
