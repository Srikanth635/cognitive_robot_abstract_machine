"""
Sees from the world alone whether a task is done, and what was damaged on the way.

It asks neither our systems nor the plan. The limits were set before the test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from cramph.executor import Executor, TickingExecutorExtension
from scipy.spatial import cKDTree
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.world_entity import Body

INTO_LOOSE = 0.005
"""
How deep a hand, an arm or what it holds may be in a loose thing, in metres.
"""

INTO_FURNITURE = 0.015
"""
The same for furniture, whose shapes are rougher.
"""

TOO_TILTED = 45.0
"""
How far something that has contents may lean, in degrees.
"""

TOO_HARD = 0.25
"""
How fast something may be set down, in m/s.
"""

WITH_CONTENTS = ("Bowl", "Bottle", "MustardBottle", "Cereal")


@dataclass(kw_only=True)
class Judge(TickingExecutorExtension):
    """
    Looks on while the robot moves.
    """

    robot: AbstractRobot
    things: dict[str, Body]
    furniture: list[Body]
    own: tuple[str, ...] = ()
    """
    What the task is about, which a hand has to touch.
    """
    tool: str | None = None
    worked_on: Body | None = None
    every: int = 20

    deepest: dict[str, float] = field(default_factory=dict)
    strokes: float = 0.0
    held: set[str] = field(default_factory=set)
    _ticks: int = 0
    _points: dict = field(default_factory=dict)
    _last_tip: np.ndarray | None = None

    # %% while it moves

    def after_tick(self, *, executor: Executor) -> None:
        self._ticks += 1
        if self._ticks % self.every:
            return
        in_hand = self.in_hands()
        self.held |= set(in_hand)
        self._look_for_strokes(in_hand=in_hand)
        moving = [each for arm in self.robot.all_arms for each in arm.bodies_with_collision]
        moving += [self.things[name] for name in in_hand]
        moving = list(dict.fromkeys(moving))
        points = np.vstack([self._in_world(body=each) for each in moving])
        low, high = points.min(axis=0), points.max(axis=0)
        for name, body in self.things.items():
            if name in in_hand or name in self.own or body is self.worked_on:
                continue
            self._look_at(body=body, name=name, points=points, low=low, high=high)
        for body in self.furniture:
            if body is self.worked_on:
                continue
            self._look_at(
                body=body, name=body.name.name, points=points, low=low, high=high
            )

    def in_hands(self) -> list[str]:
        """
        :return: The names of what is in a hand.
        """
        held = [
            child
            for arm in self.robot.all_arms
            for child in arm.end_effector.tool_frame.child_kinematic_structure_entities
        ]
        return [name for name, body in self.things.items() if body in held]

    def _in_world(self, *, body: Body) -> np.ndarray:
        if body not in self._points:
            sampled, _ = trimesh.sample.sample_surface(
                body.collision.combined_mesh, 150, seed=0
            )
            self._points[body] = np.asarray(sampled)
        return trimesh.transform_points(
            self._points[body], body.global_transform.to_np()
        )

    def _look_at(self, *, body: Body, name: str, points, low, high) -> None:
        """
        Note how deep points are in the shapes of a body, each taken as filled only
        where its own surface closes it.
        """
        pose = np.linalg.inv(body.global_transform.to_np())
        for shape in body.collision:
            key = id(shape)
            if key not in self._points:
                mesh = shape.mesh.copy()
                mesh.apply_transform(shape.origin.to_np())
                self._points[key] = mesh
            mesh = self._points[key]
            own = trimesh.transform_points(points, pose)
            inside = ((own > mesh.bounds[0]) & (own < mesh.bounds[1])).all(axis=1)
            if not inside.any():
                continue
            near = own[inside]
            if not mesh.is_watertight:
                continue
            is_in = mesh.contains(near)
            if not is_in.any():
                continue
            _, away, _ = trimesh.proximity.closest_point(mesh, near[is_in])
            self.deepest[name] = max(self.deepest.get(name, 0.0), float(away.max()))

    def _look_for_strokes(self, *, in_hand: list[str]) -> None:
        """
        Add up how far a tool went along what it works on.
        """
        if self.worked_on is None or self.tool not in in_hand:
            self._last_tip = None
            return
        tool = self._in_world(body=self.things[self.tool])
        mesh = self.worked_on.collision.combined_mesh
        own = trimesh.transform_points(
            tool, np.linalg.inv(self.worked_on.global_transform.to_np())
        )
        outside = np.maximum(mesh.bounds[0] - own, own - mesh.bounds[1])
        distance = np.linalg.norm(np.maximum(outside, 0), axis=1)
        middle = tool.mean(axis=0)
        if distance.min() < 0.02:
            if self._last_tip is not None:
                self.strokes += float(np.linalg.norm(middle - self._last_tip))
            self._last_tip = middle
        else:
            self._last_tip = None

    # %% afterwards

    def carried_by(self, *, name: str, carrier: Body) -> bool:
        """
        :return: Whether a thing rests on or in a body and is in no hand.
        """
        if name in self.in_hands():
            return False
        thing = self._dense(body=self.things[name])
        tree = cKDTree(self._dense(body=carrier))
        lowest = thing[thing[:, 2] < thing[:, 2].min() + 0.005]
        mesh = carrier.collision.combined_mesh.copy()
        mesh.apply_transform(carrier.global_transform.to_np())
        x, y = thing[:, :2].mean(axis=0)
        beneath = (
            (mesh.bounds[0][:2] < (x, y)) & (mesh.bounds[1][:2] > (x, y))
        ).all()
        distance, _ = tree.query(lowest)
        return bool(beneath and distance.min() < 0.03)

    def _dense(self, *, body: Body) -> np.ndarray:
        sampled, _ = trimesh.sample.sample_surface(
            body.collision.combined_mesh, 20000, seed=0
        )
        return trimesh.transform_points(sampled, body.global_transform.to_np())

    def damage(self, *, handled: list[dict], kinds: dict[str, str]) -> list[str]:
        """
        :return: Everything that went too far, in words.
        """
        found = [
            f"{1000 * deep:.0f} mm into {name}"
            for name, deep in self.deepest.items()
            if deep > (INTO_LOOSE if name in self.things else INTO_FURNITURE)
        ]
        for each in handled:
            if (
                kinds[each["thing"]] in WITH_CONTENTS
                and each["most tilted, degrees"] > TOO_TILTED
            ):
                found.append(
                    f"{each['thing']} tilted by {each['most tilted, degrees']} degrees"
                )
            if each["set down at, m/s"] > TOO_HARD:
                found.append(f"{each['thing']} set down at {each['set down at, m/s']}")
        for name, body in self.things.items():
            if body.global_transform.to_np()[2, 3] < 0.08:
                found.append(f"{name} on the floor")
        return found
