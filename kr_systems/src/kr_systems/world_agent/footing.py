"""
What can be asked about whether a thing has room for its whole foot, which CRAM does not
ask: there, a thing stands on a surface as soon as its middle does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kr_systems.knowledge_core import YesOrNo
from scipy.spatial import ConvexHull, QhullError
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody

FOOT = 0.005
"""
What is at most this far above the lowest point of a thing belongs to its foot, in m.
"""

LEVEL = 0.02
"""
How uneven the surface may be under the foot, and how far below it, in m.
"""

TURNS = tuple(np.radians(range(0, 180, 45)))
"""
How a thing is turned to find out whether it can stand somewhere at all.
"""


def foot_of(*, thing: HasRootBody) -> np.ndarray:
    """
    :return: The corners of what a thing stands on, and its middle, in its own frame.
    """
    corners = thing.root.combined_mesh.vertices
    lowest = corners[corners[:, 2] < corners[:, 2].min() + FOOT]
    try:
        lowest = lowest[ConvexHull(lowest[:, :2]).vertices]
    except (QhullError, ValueError):
        pass  # It stands on a point or on an edge, which has no outline.
    middle = lowest.mean(axis=0)
    # A thing that ends exactly where the surface ends still stands on it.
    inwards = middle + 0.99 * (lowest - middle)
    return np.vstack([middle, inwards])


@dataclass(eq=False, kw_only=True)
class HasWholeFootOn(YesOrNo):
    """
    Whether the surface is under the whole foot of a thing, and not only its middle.
    """

    thing: HasRootBody
    """
    What stands there, or is to.
    """

    furniture: HasRootBody
    """
    What it stands on.
    """

    at: np.ndarray | None = None
    """
    The pose in the world that the thing is to be put down from, as a matrix.

    How high it is does not count, since CRAM's surfaces can be some centimetres too
    high and the hand goes down until the thing stands. None asks about where it is now.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        world_T_thing = self.at
        if world_T_thing is None:
            world_T_thing = self.thing.root.global_transform.to_np()
        surface = self.furniture.root
        surface_T_thing = (
            np.linalg.inv(surface.global_transform.to_np()) @ world_T_thing
        )
        foot = foot_of(thing=self.thing)
        above = foot @ surface_T_thing[:3, :3].T + surface_T_thing[:3, 3]
        above[:, 2] += LEVEL
        met, rays, _ = surface.combined_mesh.ray.intersects_location(
            above, np.tile([0.0, 0.0, -1.0], (len(above), 1))
        )
        highest = np.full(len(above), -np.inf)
        np.maximum.at(highest, rays, met[:, 2])
        if not np.isfinite(highest).all() or np.ptp(highest) > LEVEL:
            return False
        is_low_enough = above[:, 2].max() - highest.max() <= 2 * LEVEL
        return self.at is not None or bool(is_low_enough)


def can_stand(*, thing: HasRootBody, furniture: HasRootBody, middle: np.ndarray) -> bool:
    """
    :param middle: Where the middle of the thing would be in the world.
    :return: Whether there is room for its whole foot, turned one way or another.
    """
    bounds = thing.root.combined_mesh.bounds
    to_the_middle = np.eye(4)
    to_the_middle[:3, 3] = -bounds.mean(axis=0)
    for turn in TURNS:
        there = np.eye(4)
        there[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
        there[:3, 3] = middle
        at = there @ to_the_middle
        if HasWholeFootOn(thing=thing, furniture=furniture, at=at)():
            return True
    return False
