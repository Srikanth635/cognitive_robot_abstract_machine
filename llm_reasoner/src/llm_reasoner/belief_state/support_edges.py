"""
Where a thing stands on what supports it: the top of the support, and the edge of that
top nearest the thing, which a thing dragged over it comes to stand over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.exceptions import NothingSupportsTheBody


# %% the edge of a support
@dataclass(frozen=True, kw_only=True)
class EdgeOfSupport:
    """
    The edge of a support's top nearest a body resting on it, as seen from above.
    """

    support: Body
    """
    The body the body rests on.
    """

    top_height: float
    """
    The height of the support's top in the world, in metres.
    """

    edge_point: np.ndarray
    """
    The point of the top's outline nearest the body's origin, x and y in the world.
    """

    direction: np.ndarray
    """
    The unit direction from the body's origin to :attr:`edge_point`, x and y in the
    world.
    """

    gap: float
    """
    How far the body's outermost point lies from the edge along :attr:`direction`, in
    metres; negative where it already stands over the edge.
    """

    def overhang_after_drag(self, *, drag_distance: float) -> float:
        """
        :param drag_distance: How far the body is dragged along :attr:`direction`.
        :return: How far its outermost point would then stand over the edge, in metres;
            negative where it would still lie inside.
        """
        return drag_distance - self.gap


@dataclass(kw_only=True)
class SupportEdgeFinder:
    """
    Finds the support a body rests on and the edge of its top nearest the body, on the
    collision shapes of a world.
    """

    world: World
    """
    The world the body and its support are in.
    """

    top_depth: float = 0.005
    """
    How far below the highest point of a support its top still reaches, in metres.
    """

    def edge_nearest(self, *, body: Body) -> EdgeOfSupport:
        """
        :param body: A body resting on another, with collision shapes.
        :return: The edge of the top of what supports it nearest its origin.
        :raises NothingSupportsTheBody: When the body rests on nothing.
        """
        support = self.support(body=body)
        if support is None:
            raise NothingSupportsTheBody(body_name=body.name.name)
        top_vertices = self._top_vertices(body=support)
        top_height = float(top_vertices[:, 2].max())
        origin = body.global_transform.to_np()[:2, 3]
        edge_point = self._nearest_outline_point(
            outline=top_vertices[:, :2], point=origin
        )
        direction = (edge_point - origin) / np.linalg.norm(edge_point - origin)
        reach = float(
            (
                (self._shape_in_world(body=body).vertices[:, :2] - origin) @ direction
            ).max()
        )
        return EdgeOfSupport(
            support=support,
            top_height=top_height,
            edge_point=edge_point,
            direction=direction,
            gap=float(np.linalg.norm(edge_point - origin)) - reach,
        )

    def support(self, *, body: Body) -> Body | None:
        """
        :return: Of the bodies the body rests on, the one whose top is highest; ``None``
            when it rests on none.
        """
        supports = [
            other
            for other in self.world.bodies_with_collision
            if other is not body and SupportedBy(supported=body, supporting=other)()
        ]
        if not supports:
            return None
        return max(
            supports,
            key=lambda support: float(self._shape_in_world(body=support).bounds[1][2]),
        )

    def _top_vertices(self, *, body: Body) -> np.ndarray:
        """
        :return: The vertices of the body's collision shape that lie within
            :attr:`top_depth` of its highest point, in the world.
        """
        vertices = self._shape_in_world(body=body).vertices
        return vertices[vertices[:, 2] >= vertices[:, 2].max() - self.top_depth]

    @staticmethod
    def _nearest_outline_point(*, outline: np.ndarray, point: np.ndarray) -> np.ndarray:
        """
        :param outline: Points whose convex outline is meant, x and y.
        :param point: A point inside the outline, x and y.
        :return: The point of the outline nearest the point.
        """
        corners = outline[ConvexHull(outline).vertices]
        nearest = [
            start
            + np.clip(
                (point - start) @ (end - start) / ((end - start) @ (end - start)),
                0.0,
                1.0,
            )
            * (end - start)
            for start, end in zip(corners, np.roll(corners, -1, axis=0))
        ]
        return min(
            nearest, key=lambda candidate: float(np.linalg.norm(candidate - point))
        )

    @staticmethod
    def _shape_in_world(*, body: Body) -> trimesh.Trimesh:
        """
        :return: The body's collision shape where it lies, in the world.
        """
        return body.collision.combined_mesh.copy().apply_transform(
            body.global_transform.to_np()
        )
