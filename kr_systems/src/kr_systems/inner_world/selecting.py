"""
Which things an action needs around it.

Only these are copied into the inner world, so that a trial takes a second and not a
minute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import trimesh
from kr_systems.knowledge_core import YesOrNo
from krrood.entity_query_language.factories import entity, or_, variable
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.inner_world.motion import RecordedMotion

# %% where something passes


def mesh_in_world(*, body: Body) -> trimesh.Trimesh:
    """
    :return: The shape of a body where it is now, in the frame of the world.
    """
    mesh = body.combined_mesh.copy()
    mesh.apply_transform(body.global_transform.to_np())
    return mesh


@dataclass(eq=False, kw_only=True)
class Way:
    """
    The space that moving things pass through, with some room to spare.
    """

    motion: RecordedMotion
    """
    The movement.
    """

    shapes: dict[str, trimesh.Trimesh]
    """
    The shape of each moving body in its own frame, by its name.
    """

    spare_room: float = 0.03
    """
    How much wider the space is on each side, in metres.
    """

    step: float = 0.02
    """
    How far something moves before the space is worked out anew, in metres.
    """

    @cached_property
    def corners(self) -> list[np.ndarray]:
        """
        The corners of each piece of the space, which is convex between two moments.
        """
        room = self.spare_room * np.array(
            np.meshgrid([-1, 1], [-1, 1], [-1, 1])
        ).T.reshape(-1, 3)
        pieces = []
        paths = {
            **{
                name: self.motion.part_poses[:, number]
                for number, name in enumerate(self.motion.part_names)
            },
            self.motion.placed_name: self.motion.placed_poses,
        }
        for name, poses in paths.items():
            if name not in self.shapes:
                continue
            box = self.shapes[name].bounding_box_oriented.vertices
            at = np.einsum("tij,kj->tki", poses[:, :3, :3], box) + poses[:, None, :3, 3]
            chosen = [0]
            for moment in range(1, len(at)):
                gone = np.linalg.norm(at[moment] - at[chosen[-1]], axis=1).max()
                if gone > self.step or moment == len(at) - 1:
                    chosen.append(moment)
            for first, second in zip(chosen, chosen[1:] or chosen):
                both = np.concatenate([at[first], at[second]])
                pieces.append((both[:, None] + room[None]).reshape(-1, 3))
        return pieces

    @cached_property
    def boxes(self) -> np.ndarray:
        """
        The lowest and the highest corner of each piece, for a quick look first.
        """
        return np.array([(each.min(axis=0), each.max(axis=0)) for each in self.corners])

    def reaches(self, *, mesh: trimesh.Trimesh) -> bool:
        """
        :param mesh: A shape in the frame of the world.
        :return: Whether anything passes through it or close to it.
        """
        low, high = mesh.bounds
        close = np.flatnonzero(
            (self.boxes[:, 0] <= high).all(axis=1)
            & (self.boxes[:, 1] >= low).all(axis=1)
        )
        if not len(close):
            return False
        body = trimesh.collision.CollisionManager()
        body.add_object("body", mesh)
        return any(
            body.in_collision_single(trimesh.convex.convex_hull(self.corners[each]))
            for each in close
        )


# %% what can be asked


@dataclass(eq=False, kw_only=True)
class IsNearTheWay(YesOrNo):
    """
    Whether something that moves passes through a body or close to it.
    """

    body: Body
    """
    The body.
    """

    way: Way
    """
    Where the movement goes.
    """

    @classproperty
    def about(cls) -> str:
        return "body"

    @property
    def said(self) -> bool:
        return self.way.reaches(mesh=mesh_in_world(body=self.body))


# %% the choice


@dataclass(kw_only=True)
class Selection:
    """
    Chooses the bodies that a trial needs.
    """

    world: World
    """
    The digital twin.
    """

    moving_names: frozenset[str]
    """
    The robot and the thing in its hand, which are there in any case.
    """

    contact_tolerance: float = 0.005
    """
    How far apart two bodies may be and still count as standing on each other, in m.
    """

    candidates: list[Body] = field(init=False)
    """
    Everything else that has a shape.
    """

    def __post_init__(self) -> None:
        self.candidates = [
            each
            for each in self.world.bodies_with_collision
            if str(each.name.name) not in self.moving_names
        ]

    def needed(self, *, way: Way) -> list[Body]:
        """
        :return: What is near the way, and whatever stands on it or carries it.
        """
        body = variable(Body, domain=self.candidates)
        near = entity(body).where(IsNearTheWay(body=body, way=way)).tolist()
        return self.with_what_belongs(bodies=near)

    def with_what_belongs(self, *, bodies: list[Body]) -> list[Body]:
        """
        Something fixed is needed only for what it carries itself: not everything that
        stands on a long worktop belongs to a trial.

        :return: The bodies, what carries the loose ones, and what stands on those.
        """
        found = [*dict.fromkeys(bodies)]
        while True:
            rest = [each for each in self.candidates if each not in found]
            loose = [each for each in found if is_loose(body=each)]
            if not rest or not loose:
                return found
            other = variable(Body, domain=rest)
            copied = variable(Body, domain=loose)
            more = (
                entity(other)
                .where(
                    or_(
                        self._stands_on(supported=other, supporting=copied),
                        self._stands_on(supported=copied, supporting=other),
                    )
                )
                .tolist()
            )
            if not more:
                return found
            found += [*dict.fromkeys(more)]

    def _stands_on(self, *, supported: Body, supporting: Body) -> SupportedBy:
        """
        :return: CRAM's own predicate, with the tolerance from here.
        """
        return SupportedBy(
            supported=supported,
            supporting=supporting,
            contact_tolerance=self.contact_tolerance,
        )


def is_loose(*, body: Body) -> bool:
    """
    :return: Whether nothing but its weight keeps a body where it is.
    """
    return isinstance(body.parent_connection, Connection6DoF)
