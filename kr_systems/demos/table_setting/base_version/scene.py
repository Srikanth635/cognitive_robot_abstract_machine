"""
The environment for the base version: everything that the two tables need stands spread
over open surfaces, mostly on the counter top of the kitchen island, with things in
between that nobody asks for. Nothing is in a drawer or a cupboard.

    python scene.py 1 scene.png      draws the environment of lot 1 from above
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path[:0] = [
    str(Path(__file__).parents[1]),
    str(Path(__file__).parents[1] / "unseen"),
]

from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.knowledge_systems.frames.digital_twin import (  # noqa: E402
    BreadBasket,
    Glass,
    JamJar,
    Jug,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Cup,
    Fork,
    Knife,
    MilkCarton,
    Plate,
    Spoon,
)
from set_table_with_pr2 import Kitchen, Vessel, outline_from_above  # noqa: E402
from stock import EVERYTHING, Room  # noqa: E402

FOR_BOTH_TABLES: dict[type[HasRootBody], int] = {
    Plate: 2,
    Knife: 2,
    Fork: 2,
    Spoon: 2,
    Glass: 2,
    Cup: 2,
    Jug: 1,
    MilkCarton: 1,
    BreadBasket: 1,
    JamJar: 1,
}
"""
What dinner and breakfast for two need together, so that both start from the same
environment and each finds things that only the other one needs.
"""

NOBODY_ASKS_FOR = ("cereal", "mustard", "tomato_soup", "cola_bottle", "crackers")
"""
Other things, with their real shapes. They stand where they are not in the way.
"""


@dataclass(frozen=True, kw_only=True)
class Strip:
    """
    The part of a surface along one edge, as far in as an arm reaches easily.
    """

    surface: str
    """
    The name of the body.
    """

    edge: float
    """
    Where the edge is, as x in the world.
    """

    inwards: int
    """
    1 if the surface goes on with a larger x, and -1 if with a smaller one.
    """

    low: float
    """
    Where it begins, as y in the world.
    """

    high: float
    """
    Where it ends, as y in the world.
    """

    top: float
    """
    How high it is.
    """


ISLAND = Strip(
    surface="island_countertop", edge=3.2, inwards=-1, low=1.2, high=4.2, top=0.9465
)
ISLAND_BEHIND = Strip(
    surface="island_countertop", edge=2.32, inwards=1, low=1.5, high=2.6, top=0.9465
)
COUNTER = Strip(
    surface="countertop", edge=0.6, inwards=-1, low=2.85, high=3.4, top=0.92
)
"""
The counter up to the coffee machine, which begins at y = 3.42.
"""
BEDSIDE = Strip(
    surface="bedside_table", edge=15.905, inwards=1, low=1.76, high=2.0, top=0.46
)
COFFEE = Strip(
    surface="coffee_table", edge=16.05, inwards=1, low=2.5, high=3.05, top=0.4
)


@dataclass(kw_only=True)
class SpreadOut:
    """
    Puts everything into the kitchen by lot.
    """

    kitchen: Kitchen
    """
    The kitchen with the robot.
    """

    number: int
    """
    What the lot starts from. The same number gives the same environment.
    """

    gap: float = 0.08
    """
    How much room there is at least between two things for a finger, in m.
    """

    stands_where: dict[str, str] = field(default_factory=dict)
    """
    The surface of each thing, for the report.
    """

    def __post_init__(self) -> None:
        self.lot = random.Random(self.number)

    def fill(self) -> None:
        """
        Put everything there.
        """
        needed = [
            (f"{kind.__name__} {number + 1}", kind)
            for kind, many in FOR_BOTH_TABLES.items()
            for number in range(many)
        ]
        self.lot.shuffle(needed)
        # Two things that stand upright are somewhere else in the apartment.
        upright = [
            each
            for each in needed
            if isinstance(shape := self.kitchen.shapes[each[1]], Vessel)
            and shape.height > shape.radius * 2
        ]
        away = self.lot.sample(upright, 2)
        self._put(strip=BEDSIDE, things=away[:1])
        self._put(strip=COFFEE, things=away[1:])
        self._put(strip=ISLAND, things=[each for each in needed if each not in away])
        others = [(name, None) for name in NOBODY_ASKS_FOR]
        self.lot.shuffle(others)
        self._put(strip=ISLAND_BEHIND, things=others[:3])
        self._put(strip=COUNTER, things=others[3:])

    def _put(self, *, strip: Strip, things: list) -> None:
        """
        Put things on a strip next to each other, with gaps and turns by lot.
        """
        yaws = [np.radians(self.lot.uniform(-30, 30)) for _ in things]
        sizes = [
            self._size(name=name, kind=kind, yaw=yaw)
            for (name, kind), yaw in zip(things, yaws)
        ]
        left = strip.high - strip.low - sum(each[1] + self.gap for each in sizes)
        if left < 0:
            raise ValueError(f"{len(things)} things do not fit on {strip.surface}")
        shares = np.array([self.lot.random() for _ in range(len(things) + 1)])
        shares *= left / shares.sum()
        y = strip.low + self.gap / 2
        for (name, kind), yaw, size, share in zip(things, yaws, sizes, shares):
            y += share + size[1] / 2
            depth = size[0] / 2 + self.lot.uniform(0.02, 0.08)
            x = strip.edge + strip.inwards * depth
            self._add(name=name, kind=kind, x=x, y=y, top=strip.top, yaw=yaw)
            self.stands_where[name] = strip.surface
            y += size[1] / 2 + self.gap

    def _size(self, *, name: str, kind, yaw: float) -> tuple[float, float]:
        """
        :return: How much room a thing takes along x and y.
        """
        if kind is None:
            x, y = EVERYTHING[name].loaded().extents[:2]
        else:
            shape = self.kitchen.shapes[kind]
            if isinstance(shape, Vessel):
                return 2 * shape.radius, 2 * shape.radius
            x, y = shape.length, shape.width
        cos, sin = abs(np.cos(yaw)), abs(np.sin(yaw))
        return float(cos * x + sin * y), float(sin * x + cos * y)

    def _add(self, *, name: str, kind, x: float, y: float, top: float, yaw: float):
        """
        Add one thing to the digital twin.
        """
        if kind is not None:
            self.kitchen.add(
                name=name,
                annotation_type=kind,
                surface_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=x, y=y, z=top, yaw=yaw
                ),
            )
            return
        room = Room(
            kitchen="apartment",
            world=self.kitchen.world,
            meshes=self.kitchen.mesh_folder,
        )
        room.add(name=name, x=x, y=y, bottom=top, yaw=yaw, inside="")

    def things(self) -> dict[str, HasRootBody]:
        """
        :return: Everything that was put there, by name.
        """
        return {
            each.root.name.name: each
            for each in self.kitchen.world.semantic_annotations
            if isinstance(each, HasRootBody)
            and each.root.name.name in self.stands_where
        }

    def draw(self, *, path: Path) -> None:
        """
        Draw the kitchen from above, and beside it the two small tables.
        """
        import matplotlib.pyplot as plt

        figure, (left, right) = plt.subplots(
            1, 2, figsize=(15, 11), width_ratios=(5.6, 2)
        )
        things = self.things()
        for body in self.kitchen.world.bodies_with_collision:
            name = body.name.name
            if name == "floor" or "wall" in name:
                continue
            outline = outline_from_above(
                points=body.collision.combined_mesh.vertices,
                world_T_points=body.global_transform.to_np(),
            )
            is_thing = name in things
            for axes in (left, right):
                axes.fill(
                    *outline.T,
                    facecolor="#f2b56b" if is_thing else "#eef1f5",
                    edgecolor="black" if is_thing else "#9aa5b1",
                    linewidth=0.7,
                    zorder=3 if is_thing else 1,
                )
                if is_thing:
                    axes.annotate(
                        name,
                        outline.mean(axis=0),
                        ha="center",
                        fontsize=7,
                        zorder=4,
                        clip_on=True,
                        annotation_clip=True,
                    )
        left.set(xlim=(0, 5.6), ylim=(0.9, 5), title="Kitchen")
        right.set(xlim=(15.7, 17.4), ylim=(1.5, 3.4), title="Living room")
        for axes in (left, right):
            axes.set_aspect("equal")
            axes.set_xlabel("x in metres")
        figure.savefig(path, dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    import os

    made = SpreadOut(kitchen=Kitchen.create_apartment(), number=int(sys.argv[1]))
    made.fill()
    made.draw(path=Path(sys.argv[2]))
    print(made.stands_where)
    sys.stdout.flush()
    os._exit(0)
