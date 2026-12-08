"""
The questions deciding where a thing lies relative to another as seen from a viewpoint:
left of it, right of it or beyond it, and whether it lies in front of the viewpoint,
each asked of the semantic digital twin's own predicates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point3
from semantic_digital_twin.reasoning.predicates import InFrontOf, LeftOf, RightOf
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

from llm_reasoner.belief_state.exceptions import BodyWithoutCollisionShape


# %% the outermost points of a thing
@dataclass(frozen=True, kw_only=True)
class OutermostPoints:
    """
    The points of a body's collision shape that lie farthest each way as seen from a
    viewpoint, in the frame of the world.
    """

    leftmost: Point3
    """
    The point lying farthest to the viewpoint's left.
    """

    rightmost: Point3
    """
    The point lying farthest to the viewpoint's right.
    """

    nearest: Point3
    """
    The point lying least far the way the viewpoint faces.
    """

    farthest: Point3
    """
    The point lying farthest the way the viewpoint faces.
    """

    @classmethod
    def from_body(
        cls,
        *,
        body: Body,
        viewpoint: KinematicStructureEntity,
        world: World,
        world_T_body: HomogeneousTransformationMatrix | None = None,
    ) -> OutermostPoints:
        """
        :param body: A body of the world.
        :param viewpoint: The entity the body is seen from, whose x axis points the
            way it faces and whose y axis points to its left.
        :param world: The world both are of.
        :param world_T_body: Where the body is supposed to lie, when not where it is.
        :return: The outermost points of the body's collision shape as seen from the
            viewpoint.
        :raises BodyWithoutCollisionShape: When the body has no collision shape.
        """
        if not body.has_collision():
            raise BodyWithoutCollisionShape(body_name=str(body.name))
        shape = body.collision.combined_mesh.copy()
        lying_at = body.global_transform if world_T_body is None else world_T_body
        in_world = shape.apply_transform(lying_at.to_np()).vertices
        seen = (
            np.linalg.inv(viewpoint.global_transform.to_np())
            @ np.column_stack([in_world, np.ones(len(in_world))]).T
        ).T
        ahead, to_the_left = seen[:, 0], seen[:, 1]
        return cls(
            leftmost=Point3(
                *in_world[to_the_left.argmax()], reference_frame=world.root
            ),
            rightmost=Point3(
                *in_world[to_the_left.argmin()], reference_frame=world.root
            ),
            nearest=Point3(*in_world[ahead.argmin()], reference_frame=world.root),
            farthest=Point3(*in_world[ahead.argmax()], reference_frame=world.root),
        )


# %% the queries
@dataclass(kw_only=True)
class PositionQueries:
    """
    One question per relation of position the belief state computes about now.

    A thing stands for the collision shape of its body, and it lies to a side of
    another only when the whole of it does: no distance decides, only the outermost
    points of the two.
    """

    world: World
    """
    The world the things and the viewpoints are of.
    """

    supposed_places: Mapping[Body, HomogeneousTransformationMatrix] = field(
        default_factory=dict
    )
    """
    Where a body is supposed to lie instead of where it is, in the frame of the world.
    """

    def supposing(
        self, *, body: Body, world_T_body: HomogeneousTransformationMatrix
    ) -> PositionQueries:
        """
        :param body: A body of the world.
        :param world_T_body: Where the body is supposed to lie.
        :return: The same questions, answered as if the body lay there; the world is
            left as it is.
        """
        return replace(
            self, supposed_places={**self.supposed_places, body: world_T_body}
        )

    def is_left_of(
        self, *, located: Body, reference: Body, viewpoint: KinematicStructureEntity
    ) -> bool:
        """
        :param located: The thing whose position is asked about.
        :param reference: The thing it is located by.
        :param viewpoint: Where the two are seen from.
        :return: Whether the whole of the located thing lies to the left of the whole
            of the reference, as seen from the viewpoint.
        """
        return bool(
            LeftOf(
                point=self._outermost(body=located, viewpoint=viewpoint).rightmost,
                other=self._outermost(body=reference, viewpoint=viewpoint).leftmost,
                point_of_view=viewpoint.global_transform,
            )().all()
        )

    def is_right_of(
        self, *, located: Body, reference: Body, viewpoint: KinematicStructureEntity
    ) -> bool:
        """
        :param located: The thing whose position is asked about.
        :param reference: The thing it is located by.
        :param viewpoint: Where the two are seen from.
        :return: Whether the whole of the located thing lies to the right of the whole
            of the reference, as seen from the viewpoint.
        """
        return bool(
            RightOf(
                point=self._outermost(body=located, viewpoint=viewpoint).leftmost,
                other=self._outermost(body=reference, viewpoint=viewpoint).rightmost,
                point_of_view=viewpoint.global_transform,
            )().all()
        )

    def is_beyond(
        self, *, located: Body, reference: Body, viewpoint: KinematicStructureEntity
    ) -> bool:
        """
        :param located: The thing whose position is asked about.
        :param reference: The thing it is located by.
        :param viewpoint: Where the two are seen from.
        :return: Whether the whole of the located thing lies farther the way the
            viewpoint faces than the whole of the reference.

        .. note:: The semantic digital twin calls lying farther that way being in front
            of the other thing.
        """
        return bool(
            InFrontOf(
                point=self._outermost(body=located, viewpoint=viewpoint).nearest,
                other=self._outermost(body=reference, viewpoint=viewpoint).farthest,
                point_of_view=viewpoint.global_transform,
            )().all()
        )

    def is_in_front_of(
        self, *, located: Body, viewpoint: KinematicStructureEntity
    ) -> bool:
        """
        :param located: The thing whose position is asked about.
        :param viewpoint: Where it is seen from.
        :return: Whether the thing lies ahead of the viewpoint and the line straight
            ahead of the viewpoint passes through it.
        """
        outermost = self._outermost(body=located, viewpoint=viewpoint)
        seen_from = viewpoint.global_transform
        where_seen_from = Point3(
            *seen_from.to_np()[:3, 3], reference_frame=self.world.root
        )
        return all(
            bool(
                relation(
                    point=point, other=where_seen_from, point_of_view=seen_from
                )().all()
            )
            for relation, point in (
                (InFrontOf, outermost.nearest),
                (LeftOf, outermost.leftmost),
                (RightOf, outermost.rightmost),
            )
        )

    def _outermost(
        self, *, body: Body, viewpoint: KinematicStructureEntity
    ) -> OutermostPoints:
        """
        :return: The outermost points of the body as seen from the viewpoint.
        """
        return OutermostPoints.from_body(
            body=body,
            viewpoint=viewpoint,
            world=self.world,
            world_T_body=self.supposed_places.get(body),
        )
