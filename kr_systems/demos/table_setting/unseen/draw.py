"""
Draws the tasks by lot, before anything is run::

    python draw.py <number that starts the lot> tasks.json

A drawn start is only thrown away if nobody could do it: a thing does not fit where it
is put, it is wider than the hand, no free floor leads to what has to be reached, or the
robot would begin with a part of it inside the furniture. No robot moves for that, and
no system is asked.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from semantic_digital_twin.semantic_annotations.semantic_annotations import CounterTop
from stock import (
    EVERYTHING,
    KITCHENS,
    NO_ACTION,
    ROBOTS,
    THINGS,
    TOOL_TASKS,
    Room,
    is_drawer,
    pose,
)

from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

HANDS = {"PR2": 0.088, "HSRB": 0.13}
"""
How wide a thing can be for a hand, in metres.
"""

HALF_BASE = {"PR2": 0.34, "HSRB": 0.22}
"""
Half as wide as the base, in metres.
"""

ROOM_AT_THE_START = {"PR2": 0.4, "HSRB": 0.25}
"""
How much free floor there is around the base when a run begins, in metres.
"""

IN_REACH = {"PR2": 0.69, "HSRB": 0.52}
"""
How far from a free place on the floor something may be, in metres: the length of the
arm times the share of it that CRAM counts on for grasping (``ReachFraction.GRASPING``).
"""

HEIGHTS = (0.2, 1.3)
"""
Between which heights an arm works well, in metres.
"""

CELL = 0.05
STARTS = 1
"""
How many starts each task has. There were three until Srikanth asked for one.
"""

KINDS = ("bring_over",)
"""
What is drawn: something stands on a counter top and goes to another open surface.
Srikanth decided on 31 December 2026 to leave out drawers and doors for now, which are
``bring_out`` and ``put_away``, and ``use_a_tool``. Until then there was also
``no_action``, something that CRAM has no action for, which is not ours to solve.
"""

HOW_MANY = {"bring_over": 6}
"""
How many tasks of a kind are drawn, if not three.
"""

LEFT_OUT = {"clean", "cut", "stirred"}
"""
States that are not drawn for now, although CRAM has an action for them. Without any
state left, no task with a tool is drawn. To have them back, take them out here.
"""


class Lot:
    """
    One lot, with the kitchens it is drawn from.
    """

    def __init__(self, number: int) -> None:
        self.random = random.Random(number)
        self.meshes = Path(tempfile.mkdtemp())
        self.rooms = {
            name: Room.of(kitchen=name, meshes=self.meshes) for name in KITCHENS
        }
        self.free = {}
        self.furniture = {}
        self.shapes = {}

    # %% the floor

    def floor(self, *, kitchen: str, robot: str):
        """
        :return: The numbers of the free parts of the floor, and its corner.
        """
        key = kitchen, robot
        if key not in self.free:
            boxes = [
                box
                for name, box in self.rooms[kitchen].fixed_boxes()
                if box[0, 2] < 1.6 and box[1, 2] > 0.03 and "walls" not in name
            ]
            bounds = np.array(boxes)
            low = bounds[:, 0, :2].min(axis=0)
            high = bounds[:, 1, :2].max(axis=0)
            shape = np.ceil((high - low) / CELL).astype(int) + 1
            taken = np.zeros(shape, dtype=bool)
            for box in boxes:
                first = np.floor((box[0, :2] - low) / CELL).astype(int)
                last = np.ceil((box[1, :2] - low) / CELL).astype(int) + 1
                taken[first[0] : last[0], first[1] : last[1]] = True
            cells = int(np.ceil(HALF_BASE[robot] / CELL))
            grid = np.mgrid[-cells : cells + 1, -cells : cells + 1]
            disc = (grid**2).sum(axis=0) <= cells**2
            taken = binary_dilation(taken, disc)
            taken[[0, -1], :] = taken[:, [0, -1]] = True
            parts, _ = label(~taken)
            self.free[key] = parts, low
        return self.free[key]

    def parts_near(self, *, kitchen: str, robot: str, x: float, y: float) -> set[int]:
        """
        :return: The free parts of the floor from which a place can be reached.
        """
        parts, low = self.floor(kitchen=kitchen, robot=robot)
        at = np.argwhere(parts > 0)
        near = np.linalg.norm(at * CELL + low - (x, y), axis=1) < IN_REACH[robot]
        return {int(parts[i, j]) for i, j in at[near]}

    def somewhere(self, *, kitchen: str, robot: str, part: int):
        """
        :return: Where the robot begins, somewhere on one part of the floor.
        """
        parts, low = self.floor(kitchen=kitchen, robot=robot)
        room = distance_transform_edt(parts > 0) * CELL
        free = room >= min(ROOM_AT_THE_START[robot], room[parts == part].max())
        cells = np.argwhere((parts == part) & free).tolist()
        for _ in range(200):
            x, y = np.array(self.random.choice(cells)) * CELL + low
            yaw = self.random.uniform(-np.pi, np.pi)
            start = round(float(x), 3), round(float(y), 3), round(yaw, 3)
            if self.is_free(kitchen=kitchen, robot=robot, start=start):
                return start
        return None

    def is_free(self, *, kitchen: str, robot: str, start: tuple) -> bool:
        """
        :return: Whether no part of the robot is inside the furniture at the start.
        """
        if robot not in self.shapes:
            alone = WorldSpecification().create_world()
            RobotSpecification(
                semantic_annotation_type=ROBOTS[robot],
                localization_pose=pose(0.0, 0.0, 0.0, 0.0),
            ).spawn(world=alone)
            self.shapes[robot] = self._shapes_in(world=alone)
        if kitchen not in self.furniture:
            world = self.rooms[kitchen].world
            self.furniture[kitchen] = self._shapes_in(world=world)
        x, y, yaw = start
        there = trimesh.transformations.rotation_matrix(yaw, (0, 0, 1))
        there[:2, 3] = x, y
        shapes, manager = self.shapes[robot], trimesh.collision.CollisionManager()
        for name, (mesh, at) in shapes.items():
            manager.add_object(name, mesh, there @ at)
        around = trimesh.collision.CollisionManager()
        for name, (mesh, at) in self.furniture[kitchen].items():
            around.add_object(name, mesh, at)
        return not manager.in_collision_other(around)

    @staticmethod
    def _shapes_in(*, world: World) -> dict:
        """
        :return: The shape of every body and where it is, but not the floor.
        """
        return {
            str(each.name): (each.combined_mesh, each.global_transform.to_np())
            for each in world.bodies_with_collision
            if each.name.name != "floor"
        }

    # %% places for things

    def place(self, *, kitchen: str, thing: str, mesh, others: list, near=None):
        """
        :param mesh: What carries it, in the world.
        :param near: Says of a place whether the robot reaches it, if it has to.
        :return: Somewhere on it where the thing touches nothing else, or None.
        """
        room = self.rooms[kitchen]
        extents = EVERYTHING[thing].loaded().extents
        low, high = mesh.bounds
        for _ in range(60):
            yaw = self.random.uniform(-np.pi, np.pi)
            turn = np.abs([[np.cos(yaw), np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            half = turn @ extents[:2] / 2
            if (high[:2] - low[:2] <= 2 * half + 0.02).any():
                continue
            x, y = (
                self.random.uniform(low[i] + half[i] + 0.01, high[i] - half[i] - 0.01)
                for i in (0, 1)
            )
            if near is not None and not near(x, y):
                continue
            corners = [
                (x + a * half[0], y + b * half[1]) for a in (-1, 0, 1) for b in (-1, 0, 1)
            ]
            above = [
                self._lowest_floor(mesh=mesh, x=a, y=b, height=high[2])
                for a, b in corners
            ]
            if None in above or np.ptp(above) > 0.004:
                continue
            bottom = max(above)
            box = np.array(
                [
                    [x - half[0], y - half[1], bottom + 0.002],
                    [x + half[0], y + half[1], bottom + extents[2] + 0.01],
                ]
            )
            if self._hits(room=room, box=box, others=others):
                continue
            others.append(box)
            return {
                "x": round(x, 3),
                "y": round(y, 3),
                "bottom": round(float(bottom), 4),
                "yaw": round(yaw, 3),
            }
        return None

    @staticmethod
    def _lowest_floor(*, mesh, x: float, y: float, height: float):
        """
        :return: How high something would stand there on a body, or None beside it.
        """
        hits, _, faces = mesh.ray.intersects_location(
            [[x, y, height + 0.1]], [[0, 0, -1]]
        )
        up = [
            float(hit[2])
            for hit, face in zip(hits, faces)
            if abs(mesh.face_normals[face][2]) > 0.9
        ]
        return max(up) if up else None

    @staticmethod
    def _hits(*, room: Room, box: np.ndarray, others: list) -> bool:
        moving = {each.root.name.name for each in room.opening_furniture().values()}
        thing = trimesh.creation.box(bounds=box)
        points, _ = trimesh.sample.sample_surface(thing, 300, seed=0)
        for other in others:
            if (box[0] < other[1] + 0.03).all() and (box[1] > other[0] - 0.03).all():
                return True
        for body in room.world.bodies_with_collision:
            mesh = room.mesh_in_world(body=body)
            low, high = mesh.bounds
            if not ((box[0] < high).all() and (box[1] > low).all()):
                continue
            if body.name.name in moving and mesh.is_watertight is False:
                inside = trimesh.proximity.signed_distance(
                    mesh.convex_hull if len(mesh.faces) <= 12 else mesh, points
                )
            else:
                inside = trimesh.proximity.signed_distance(mesh, points)
            if (inside > 0.003).any():
                return True
        return False

    # %% tasks

    def fits_hand(self, *, thing: str, robot: str) -> bool:
        """
        :return: Whether a hand gets around it, where a bowl is held at its rim.
        """
        extents = EVERYTHING[thing].loaded().extents
        return thing == "bowl" or min(extents[:2]) < HANDS[robot]

    def inside(self, *, kitchen: str, part_name: str):
        """
        :return: What carries things behind a door, or in a drawer, by its name.
        """
        room = self.rooms[kitchen]
        part = room.opening_furniture()[part_name]
        if is_drawer(part):
            return {part_name: room.mesh_in_world(body=part.root)}
        low, high = room.mesh_in_world(body=part.root).bounds
        found = {}
        for body in room.world.bodies_with_collision:
            mesh = room.mesh_in_world(body=body)
            middle = mesh.bounds.mean(axis=0)
            is_flat = np.ptp(mesh.bounds[:, 2]) < 0.06
            across = int(np.argmin(high[:2] - low[:2]))
            beside = 1 - across
            if (
                is_flat
                and low[beside] < middle[beside] < high[beside]
                and abs(middle[across] - (low + high)[across] / 2) < 0.5
                and low[2] - 0.05 < middle[2] < high[2] - 0.1
            ):
                found[body.name.name] = mesh
        return found

    def draw(self, *, kind: str, robot: str, seen: set):
        """
        :return: One task with its starts, drawn anew until it can be done.
        """
        while True:
            kitchen = self.random.choice(sorted(KITCHENS))
            room = self.rooms[kitchen]
            parts = sorted(room.opening_furniture())
            surfaces = sorted(room.surfaces())
            counters = sorted(
                name
                for name, each in room.surfaces().items()
                if isinstance(each, CounterTop)
            )
            if kind == "bring_over" and not counters:
                continue
            task = {
                "kind": kind,
                "robot": robot,
                "kitchen": kitchen,
                "surface": self.random.choice(surfaces),
            }
            if kind == "bring_over":
                task["thing"] = self.random.choice(sorted(THINGS))
                task["from"] = self.random.choice(counters)
                key = task["thing"], task["from"], task["surface"]
                if task["from"] == task["surface"]:
                    continue
            elif kind in ("bring_out", "put_away"):
                task["thing"] = self.random.choice(sorted(THINGS))
                task["part"] = self.random.choice(parts)
                key = task["thing"], task["part"]
            elif kind == "use_a_tool":
                task["state"] = self.random.choice(sorted({*TOOL_TASKS} - LEFT_OUT))
                tool, of = TOOL_TASKS[task["state"]]
                task["tool"], task["thing"] = tool, self.random.choice(of or [None])
                key = task["state"], task["surface"]
            else:
                task["state"] = self.random.choice(sorted(NO_ACTION))
                task["thing"] = self.random.choice(NO_ACTION[task["state"]])
                if task["thing"] is None:
                    task["part"] = self.random.choice(parts)
                key = (task["state"],)
            if (kind, *key) in seen or any(k == kind and s == key[0] for k, s, *_ in seen):
                continue
            taken = task["tool"] if kind == "use_a_tool" else task.get("thing")
            if kind != "no_action" and not self.fits_hand(thing=taken, robot=robot):
                continue
            starts = []
            for _ in range(40):
                start = self.start(task=task)
                if start is not None:
                    starts.append(start)
                if len(starts) == STARTS:
                    seen.add((kind, *key))
                    return task | {"starts": starts}

    def start(self, *, task: dict):
        """
        :return: Where everything and the robot is at the beginning, or None if that
            does not work.
        """
        kitchen, robot = task["kitchen"], task["robot"]
        room = self.rooms[kitchen]
        near = {"kitchen": kitchen, "robot": robot}
        things, others = [], []
        surface = room.mesh_in_world(
            body=room.surfaces()[task["surface"]].root
        )
        if not HEIGHTS[0] < surface.bounds[1, 2] < HEIGHTS[1]:
            return None
        filled = surface
        if task["kind"] == "bring_over":
            body = room.surfaces()[task["from"]].root
            filled = room.mesh_in_world(body=body)
            if not HEIGHTS[0] < filled.bounds[1, 2] < HEIGHTS[1]:
                return None
        parts = None

        def reach(x: float, y: float) -> bool:
            nonlocal parts
            here = self.parts_near(**near, x=x, y=y)
            parts = here if parts is None else parts & here
            return bool(parts)

        def is_near(x: float, y: float) -> bool:
            here = self.parts_near(**near, x=x, y=y)
            return bool(here if parts is None else parts & here)

        part = task.get("part")
        if part:
            handle = room.opening_furniture()[part].handle.root.global_transform
            x, y, z = handle.to_np()[:3, 3]
            if not HEIGHTS[0] < z < HEIGHTS[1] or not reach(x, y):
                return None
        target = None
        if task["kind"] in ("bring_out", "put_away"):
            carriers = self.inside(kitchen=kitchen, part_name=part)
            if not carriers:
                return None
            name = self.random.choice(sorted(carriers))
            others_before = list(others)
            inside = self.place(
                kitchen=kitchen,
                thing=task["thing"],
                mesh=carriers[name],
                others=others,
                near=is_near,
            )
            if inside is None or not reach(inside["x"], inside["y"]):
                return None
            target = name
            if task["kind"] == "bring_out":
                things.append({"name": task["thing"], "inside": name, **inside})
            else:
                others = others_before
        on_surface = []
        if task["kind"] in ("put_away", "bring_over") or (
            task["kind"] == "no_action" and task["thing"]
        ):
            on_surface = [task["thing"]]
        if task["kind"] == "use_a_tool":
            on_surface = [each for each in (task["tool"], task["thing"]) if each]
        used = set(on_surface) | {task.get("thing")}
        extra = [each for each in sorted(THINGS) if each not in used]
        for name in on_surface + self.random.sample(extra, 2):
            at = self.place(
                kitchen=kitchen,
                thing=name,
                mesh=filled,
                others=others,
                near=is_near if name in on_surface else None,
            )
            if at is None:
                return None
            if name in on_surface and not reach(at["x"], at["y"]):
                return None
            things.append({"name": name, "inside": "", **at})
        if task["kind"] == "bring_over":
            there = self.place(
                kitchen=kitchen,
                thing=task["thing"],
                mesh=surface,
                others=list(others),
                near=is_near,
            )
            if there is None or not reach(there["x"], there["y"]):
                return None
        if task["kind"] == "bring_out" and not self.place(
            kitchen=kitchen, thing=task["thing"], mesh=surface, others=list(others)
        ):
            return None
        middle = surface.bounds.mean(axis=0)
        if task["kind"] == "bring_out" and not (
            self.parts_near(**near, x=middle[0], y=middle[1]) & parts
        ):
            return None
        begins = self.somewhere(**near, part=self.random.choice(sorted(parts)))
        if begins is None:
            return None
        x, y, yaw = begins
        return {
            "robot": {"x": x, "y": y, "yaw": yaw},
            "things": things,
            "target": target,
        }


def main() -> None:
    lot = Lot(int(sys.argv[1]))
    seen, tasks = set(), []
    for kind in KINDS:
        robots = [
            robot
            for _ in range(HOW_MANY.get(kind, 3) // 3)
            for robot in ("PR2", "HSRB", lot.random.choice(["PR2", "HSRB"]))
        ]
        if kind == "use_a_tool":  # each state is drawn once
            robots = robots[: len({*TOOL_TASKS} - LEFT_OUT)]
        for robot in robots:
            task = lot.draw(kind=kind, robot=robot, seen=seen)
            tasks.append({"number": len(tasks) + 1, **task})
            print(*(f"{k}={v}" for k, v in tasks[-1].items() if k != "starts"))
    Path(sys.argv[2]).write_text(json.dumps(tasks, indent=1))


if __name__ == "__main__":
    main()
