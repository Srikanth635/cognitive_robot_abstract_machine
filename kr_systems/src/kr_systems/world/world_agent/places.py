"""
What can be asked about where things are, for which CRAM has no predicate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, NotKnown, ValueOf, YesOrNo
from krrood.patterns.classproperty import classproperty
from kr_systems.cram_interface.filling import PouringLip
from kr_systems.cram_interface.relations import Above, InContactWith
from kr_systems.cram_interface.things import (
    HasContainerOpening,
    HasDoors,
    HasMovableJoint,
    HasRootBody,
    Room,
)
from kr_systems.cram_interface.world import Body, KinematicStructureEntity

from kr_systems.world.world_agent.predicates import IsOpen, RestsOn
from kr_systems.world.world_agent.things import (
    AnnotationsOf,
    BoxAround,
    HangsFrom,
    body_of,
)

# %% where something is


@dataclass(eq=False, kw_only=True)
class PositionOf(ValueOf):
    """
    Where something is in the world, in metres.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> np.ndarray:
        return body_of(self.thing).global_transform.to_np()[:3, 3].copy()


@dataclass(eq=False, kw_only=True)
class DistanceBeside(ValueOf):
    """
    How far a point is from the box around something, seen from above and in metres.

    It is 0 if the point is over, in or under it.
    """

    point: np.ndarray
    """
    Where the point is in the world.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    What the point may be beside of, or its body.
    """

    def __call__(self) -> float:
        body, x_and_y = body_of(self.thing), self.point[:2]
        box = BoxAround(thing=body)()
        if box is NOT_KNOWN:
            return float(np.linalg.norm(x_and_y - PositionOf(thing=body)()[:2]))
        world_T_body = body.global_transform.to_np()
        inside = np.linalg.inv(world_T_body) @ np.append(x_and_y, [0.0, 1.0])
        beyond = np.maximum(box.low[:2] - inside[:2], inside[:2] - box.high[:2])
        return float(np.linalg.norm(np.maximum(beyond, 0.0)))


@dataclass(eq=False, kw_only=True)
class GapBelow(ValueOf):
    """
    How far a point is above the top of something, in metres, and 0 if it is in it.

    It does not apply to a point that is beside or below it.
    """

    point: np.ndarray
    """
    Where the point is in the world.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    What may be below the point, or its body.
    """

    tolerance: float = 0.05
    """
    How far below it a point may be and still count as in it, in metres.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "point"

    def __call__(self) -> float:
        body = body_of(self.thing)
        box = BoxAround(thing=body)()
        if box is NOT_KNOWN or DistanceBeside(point=self.point, thing=body)() > 0:
            return DOES_NOT_APPLY
        world_T_body = body.global_transform.to_np()
        height = (np.linalg.inv(world_T_body) @ np.append(self.point[:3], 1.0))[2]
        if height < box.low[2] - self.tolerance:
            return DOES_NOT_APPLY
        return float(max(height - box.high[2], 0.0))


@dataclass(eq=False, kw_only=True)
class RoomOf(ValueOf):
    """
    The room that something is in, as far as rooms are annotated.
    """

    thing: HasRootBody | KinematicStructureEntity
    """
    The thing, or its body.
    """

    def __call__(self) -> Room:
        body = body_of(self.thing)
        point = PositionOf(thing=body)()
        for each in body._world.get_semantic_annotations_by_type(
            semantic_annotation_type=Room
        ):
            if DistanceBeside(point=point, thing=each.floor)() == 0:
                return each
        return NOT_KNOWN


# %% what is on or over what


@dataclass(eq=False, kw_only=True)
class CarrierOf(ValueOf):
    """
    Which of several surfaces something is on or in, or None if it is on none of them.

    A thing that hangs from a surface in the world is on it, such as whatever CRAM put
    there. For everything else, CRAM's ``SupportedBy`` tells.
    """

    thing: HasRootBody
    """
    The thing.
    """

    among: list[HasRootBody]
    """
    The surfaces that count.
    """

    def __call__(self) -> HasRootBody | None:
        by_body = {each.root: each for each in self.among}
        for each in HangsFrom(thing=self.thing)():
            if each.root in by_body:
                return by_body[each.root]
        carriers = (
            each
            for body, each in by_body.items()
            if RestsOn(thing=self.thing, carrier=body).said
        )
        return next(carriers, None)


@dataclass(eq=False, kw_only=True)
class IsStraightAbove(YesOrNo):
    """
    Whether something is above another thing without touching it, and would land there
    if it fell, or what is in it if it ran out.
    """

    upper: HasRootBody | Body
    """
    What may be above, or its body.
    """

    lower: HasRootBody | Body
    """
    What may be below, or its body.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "upper"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        upper, lower = body_of(self.upper), body_of(self.lower)
        here, there = upper.global_transform, lower.global_transform
        is_above = Above(
            point=here.position,
            other=there.position,
            point_of_view=upper._world.root.global_transform,
        )
        if not is_above():
            return False
        is_over = self._is_over(point=here.to_np()[:2, 3], body=lower) or any(
            self._is_over(point=PouringLip(vessel=each).position[:2], body=lower)
            for each in AnnotationsOf(thing=upper)()
            if isinstance(each, HasContainerOpening)
        )
        return is_over and not InContactWith(body1=upper, body2=lower)()

    @staticmethod
    def _is_over(*, point: np.ndarray, body: Body) -> bool:
        """
        :return: Whether a point is over the box around a body, along the axes of the
            world.
        """
        mesh = body.combined_mesh
        if mesh is None or mesh.is_empty:
            return False
        world_T_body = body.global_transform.to_np()
        corners = mesh.vertices @ world_T_body[:3, :3].T + world_T_body[:3, 3]
        low, high = corners.min(axis=0)[:2], corners.max(axis=0)[:2]
        return bool(np.all(low <= point) and np.all(point <= high))


@dataclass(eq=False, kw_only=True)
class MovesWith(YesOrNo):
    """
    Whether something moves along with another thing, such as what a robot has taken.

    Which hand holds it is told by Coraplex's ``GripperHolds``.
    """

    thing: HasRootBody
    """
    What may be carried along.
    """

    carrier: HasRootBody
    """
    What it may move with, such as the robot.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        branch = self.carrier._world.get_kinematic_structure_entities_of_branch(
            root=self.carrier.root
        )
        return self.thing.root in branch


# %% whether one can get into something


@dataclass(eq=False, kw_only=True)
class StandsOpen(YesOrNo):
    """
    Whether one can get into a piece of furniture: it is open itself, as a drawer is, or
    one of its doors is.

    It does not apply to furniture without anything to open.
    """

    furniture: HasRootBody
    """
    The piece of furniture.
    """

    at_least: float = IsOpen.at_least
    """
    From which share on something counts as open.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "furniture"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or that it does not apply.
        """
        furniture = self.furniture
        doors = furniture.doors if isinstance(furniture, HasDoors) else []
        itself = [furniture] if isinstance(furniture, HasMovableJoint) else []
        answers = [
            answer
            for each in (*itself, *doors)
            if (answer := IsOpen(part=each, at_least=self.at_least).said)
            is not DOES_NOT_APPLY
        ]
        return any(answers) if answers else DOES_NOT_APPLY


@dataclass(eq=False, kw_only=True)
class IsShutAway(YesOrNo):
    """
    Whether one has to open something before one can see what is in a piece of
    furniture, such as a shelf behind a shut door.
    """

    furniture: HasRootBody
    """
    The piece of furniture, a shelf or a drawer.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "furniture"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        if StandsOpen(furniture=self.furniture).said is False:
            return True
        parent = self.furniture.root.parent_kinematic_structure_entity
        if parent is None:
            return False
        return any(
            isinstance(each, HasDoors) and IsShutAway(furniture=each).said
            for each in AnnotationsOf(thing=parent)()
        )
