"""
A world model giving physical facts of some of its bodies and not of others, with the
facts it gives, for the tests of the facts asked about a world.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.world.facts import (
    PhysicalFactMethods,
    PhysicalFacts,
    Point,
    Pose,
    Rotation,
    Shape,
    Triangle,
)


# %% a world model giving facts per body
@dataclass(kw_only=True)
class FactsGivenPerBody(PhysicalFacts):
    """
    A world model that knows the facts of exactly the bodies they are given for.
    """

    shapes: dict[Any, Shape] = field(default_factory=dict)
    """
    The shape of each body that has one.
    """

    poses: dict[Any, Pose] = field(default_factory=dict)
    """
    The pose of each body that has one.
    """

    masses: dict[Any, float] = field(default_factory=dict)
    """
    The mass of each body that has one, in kilograms.
    """

    hands: dict[Any, Pose] = field(default_factory=dict)
    """
    The pose of the hand holding each body that is held.
    """

    @property
    def methods(self) -> PhysicalFactMethods:
        return PhysicalFactMethods(
            shape="the shape given for the body",
            pose="the pose given for the body",
            mass="the mass given for the body",
            held_at="the pose given for the hand holding the body",
        )

    def shape(self, *, individual: Any) -> Shape | None:
        return self.shapes.get(individual)

    def pose(self, *, individual: Any) -> Pose | None:
        return self.poses.get(individual)

    def mass(self, *, individual: Any) -> float | None:
        return self.masses.get(individual)

    def holding_pose(self, *, individual: Any) -> Pose | None:
        return self.hands.get(individual)


# %% facts a world model may give
def single_triangle() -> Shape:
    """
    :return: A surface of one triangle, reaching 0.2 m, 0.1 m and nothing along its axes.
    """
    return Shape(
        vertices=(
            Point(x=0.0, y=0.0, z=0.0),
            Point(x=0.2, y=0.0, z=0.0),
            Point(x=0.0, y=0.1, z=0.0),
        ),
        triangles=(Triangle(first=0, second=1, third=2),),
    )


def pose_on_table() -> Pose:
    """
    :return: A pose standing upright at table height.
    """
    return Pose(
        position=Point(x=1.0, y=2.0, z=0.8),
        rotation=Rotation(x=0.0, y=0.0, z=0.0, w=1.0),
    )
