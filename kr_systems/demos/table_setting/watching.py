"""
Watches how carefully a robot handles things, from the world alone.

It knows nothing of the coordinator, so that both ways can be measured alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from cramph.executor import Executor, TickingExecutorExtension
from scipy.spatial import cKDTree
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(kw_only=True)
class Handling:
    """
    How one thing was handled, from the moment it was in a hand.
    """

    name: str
    """
    The name of the thing.
    """

    most_tilted: float = 0.0
    """
    How far it was from upright at most, in degrees.
    """

    fastest: float = 0.0
    """
    How fast it moved at most while the base stood still, in m/s.
    """

    set_down_at: float = 0.0
    """
    How fast it went down at most in the last two centimetres, in m/s.
    """

    closest: float = np.inf
    """
    How close it or the hand came to any other thing, in metres.
    """

    closest_to: str = ""
    """
    The name of that other thing.
    """

    descent: list[tuple[float, float]] = field(default_factory=list)
    """
    The time and the height at each moment in the hand.
    """


@dataclass(frozen=True, kw_only=True)
class Moment:
    """
    Where a thing and the robot are at one moment.
    """

    time: float
    """
    The time, in seconds.
    """

    position: np.ndarray
    """
    Where the thing is.
    """

    base: np.ndarray
    """
    Where the base of the robot is.
    """

    def speed_since(self, *, before: Moment) -> float:
        """
        :return: How fast the thing moved, in m/s, or nothing while the robot drives,
            since the simulation does not drive at a real speed.
        """
        is_driving = np.linalg.norm(self.base - before.base) > 1e-6
        if is_driving or self.time <= before.time:
            return 0.0
        way = np.linalg.norm(self.position - before.position)
        return float(way / (self.time - before.time))


@dataclass(kw_only=True)
class Watcher(TickingExecutorExtension):
    """
    Sees each thing that is in a hand.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    things: list[IsGraspable]
    """
    Everything that stands around or is carried.
    """

    ticks_between_distances: int = 10
    """
    How seldom distances are worked out, since that takes long.
    """

    last_bit: float = 0.02
    """
    What counts as the end of the way down, in metres.
    """

    last_ticks: int = 400
    """
    How many ticks before letting go are looked at for the speed on the way down.
    """

    handled: list[Handling] = field(default_factory=list)
    """
    How each thing was handled, in this order.
    """

    _held: dict[IsGraspable, Handling] = field(default_factory=dict)
    """
    What was in a hand a tick ago.
    """

    _last: dict[IsGraspable, Moment] = field(default_factory=dict)
    """
    Where each of these things was then.
    """

    _ticks: int = 0
    """
    How many ticks were seen.
    """

    _points: dict[Body, np.ndarray] = field(default_factory=dict)
    """
    Points on the surface of each body, in its own frame.
    """

    def after_tick(self, *, executor: Executor) -> None:
        self._ticks += 1
        in_hands = self._things_in_hands()
        for thing in [each for each in self._held if each not in in_hands]:
            self._let_go(thing=thing)
        for thing, arm in in_hands.items():
            if thing not in self._held:
                self._held[thing] = Handling(name=thing.root.name.name)
                self.handled.append(self._held[thing])
            self._look_at(thing=thing, time=float(executor.time))
            if self._ticks % self.ticks_between_distances == 0:
                self._measure_distances(thing=thing, arm=arm)

    def _things_in_hands(self) -> dict[IsGraspable, Arm]:
        """
        :return: What is in the hands, each with its arm.
        """
        return {
            thing: arm
            for arm in self.robot.all_arms
            for thing in self.things
            if thing.root
            in arm.end_effector.tool_frame.child_kinematic_structure_entities
        }

    def _look_at(self, *, thing: IsGraspable, time: float) -> None:
        """
        Note the tilt and the speed.
        """
        pose, handling = thing.root.global_transform.to_np(), self._held[thing]
        tilt = np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1)))
        handling.most_tilted = max(handling.most_tilted, float(tilt))
        handling.descent.append((time, float(pose[2, 3])))
        now = Moment(
            time=time,
            position=pose[:3, 3].copy(),
            base=self.robot.root.global_transform.to_np()[:3, 3].copy(),
        )
        before = self._last.get(thing)
        if before is not None:
            handling.fastest = max(handling.fastest, now.speed_since(before=before))
        self._last[thing] = now

    def _let_go(self, *, thing: IsGraspable) -> None:
        """
        Work out how a thing was set down, once it is.
        """
        handling = self._held.pop(thing)
        del self._last[thing]
        _, end = handling.descent[-1]
        low = [each for each in handling.descent if each[1] - end < self.last_bit]
        steps = list(zip(low, low[1:]))[-self.last_ticks :]
        handling.set_down_at = max(
            (
                (high - lower) / (later - before)
                for (before, high), (later, lower) in steps
                if later > before
            ),
            default=0.0,
        )
        handling.descent.clear()

    # %% distances

    def _measure_distances(self, *, thing: IsGraspable, arm: Arm) -> None:
        """
        Note how close the thing and the hand are to everything else.
        """
        now = self._held[thing]
        moving = [thing.root, *arm.end_effector.bodies_with_collision]
        tree = cKDTree(np.vstack([self._points_in_world(body=each) for each in moving]))
        here = thing.root.global_transform.to_np()[:3, 3]
        for other in self.things:
            there = other.root.global_transform.to_np()[:3, 3]
            if other is thing or np.linalg.norm(there - here) > 0.45:
                continue
            distances, _ = tree.query(self._points_in_world(body=other.root))
            if distances.min() < now.closest:
                now.closest = float(distances.min())
                now.closest_to = other.root.name.name

    def _points_in_world(self, *, body: Body) -> np.ndarray:
        """
        :return: Points on the surface of a body, where it is now.
        """
        if body not in self._points:
            mesh = body.collision.combined_mesh
            sampled, _ = trimesh.sample.sample_surface(mesh, 400, seed=0)
            self._points[body] = np.asarray(sampled)
        return trimesh.transform_points(
            self._points[body], body.global_transform.to_np()
        )
