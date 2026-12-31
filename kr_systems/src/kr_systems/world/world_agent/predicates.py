"""
What can be asked about furniture and what stands on it that CRAM has no predicate for.

Where CRAM has one, that one is asked, such as ``SupportedBy`` for what stands on what
and ``GripperHolds`` for what is held. The ones in here operate in the same way: they
are given objects of the digital twin, and read the answer from their world.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, fields

import numpy as np
from kr_systems import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    FactSource,
    NotKnown,
    TellsItsSource,
    ValueOf,
    YesOrNo,
)
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasDoors,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship import HasParts
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    ShelfLayer,
)
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.world.world_agent.footing import can_stand
from kr_systems.world.world_agent.snapshot import Snapshot
from kr_systems.world.world_agent.things import AnnotationsOf, body_of


# %% open and shut


@dataclass(eq=False, kw_only=True)
class OpeningOf(ValueOf):
    """
    How far something stands open, from 0 to 1.

    CRAM's ``opening_ratio`` takes the lower limit of the joint for shut. A door with
    its hinge on the other side turns to a negative angle, and would count as open while
    it is shut. So the limit that is closer to 0 counts as shut here.
    """

    part: HasMovableJoint
    """
    The door, drawer or whatever else moves.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "part"

    def __call__(self) -> float:
        joint = self.part.movable_joint
        if joint is None:
            return DOES_NOT_APPLY
        limits = joint.dof.limits
        shut, wide_open = sorted(
            (limits.lower.position, limits.upper.position), key=abs
        )
        if shut == wide_open:
            return 0.0
        return float((joint.position - shut) / (wide_open - shut))


@dataclass(eq=False, kw_only=True)
class IsOpen(YesOrNo):
    """
    Whether something stands open.
    """

    part: HasMovableJoint
    """
    The door, drawer or whatever else moves.
    """

    at_least: float = 0.5
    """
    From which share on it counts as open.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "part"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or that it does not apply to what cannot move.
        """
        opening = OpeningOf(part=self.part)()
        return opening if opening is DOES_NOT_APPLY else opening >= self.at_least


# %% how something stands


@dataclass(eq=False, kw_only=True)
class TiltOf(ValueOf):
    """
    By how much something is tilted, in radians.
    """

    thing: HasRootBody | Body
    """
    What may be tilted, or its body.
    """

    def __call__(self) -> float:
        upwards = body_of(self.thing).global_transform.to_np()[2, 2]
        return float(np.arccos(np.clip(upwards, -1, 1)))


@dataclass(eq=False, kw_only=True)
class IsUpright(YesOrNo):
    """
    Whether something stands upright.
    """

    thing: HasRootBody | Body
    """
    What may be tilted, or its body.
    """

    at_most: float = SupportedBy.maximum_slope
    """
    Up to which angle it counts as upright, in radians, by default the slope on which
    CRAM still lets something rest.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        return TiltOf(thing=self.thing)() <= self.at_most


@dataclass(eq=False, kw_only=True)
class RestsOn(YesOrNo):
    """
    CRAM's ``SupportedBy``, also for what has no shape that anything could rest on.
    """

    thing: HasRootBody | Body
    """
    What may rest there, or its body.
    """

    carrier: HasRootBody | Body
    """
    What may carry it, or its body.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        thing, carrier = body_of(self.thing), body_of(self.carrier)
        if not (carrier.has_collision() and thing.has_collision()):
            return False
        return SupportedBy(supported=thing, supporting=carrier)()


@dataclass(eq=False, kw_only=True)
class StandsOn(YesOrNo):
    """
    Whether something stands on a piece of furniture, or on or in one of its parts, such
    as a shelf or a drawer.

    For the surface alone, ask CRAM's ``SupportedBy``.
    """

    thing: HasRootBody | Body
    """
    What may stand there, or its body.
    """

    furniture: HasRootBody | Body
    """
    What may carry it, or its body.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        furniture = body_of(self.furniture)
        parts = [
            part.root
            for each in AnnotationsOf(thing=furniture)()
            if isinstance(each, HasParts)
            for part in each.parts
            if isinstance(part.root, Body)
        ]
        shelves = [each.root for each in ShelvesOf(furniture=furniture)()]
        thing = body_of(self.thing)
        return any(
            RestsOn(thing=thing, carrier=each).said
            for each in dict.fromkeys([furniture, *shelves, *parts])
            if each is not thing
        )


# %% furniture


@dataclass(eq=False, kw_only=True)
class ShelvesOf(ValueOf):
    """
    The shelves in a piece of furniture.
    """

    furniture: HasRootBody | Body
    """
    The piece of furniture, or its body.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "furniture"

    def __call__(self) -> list[ShelfLayer]:
        return [
            each
            for each in self.furniture._world.get_semantic_annotations_by_type(
                semantic_annotation_type=ShelfLayer
            )
            if each.root.parent_kinematic_structure_entity is body_of(self.furniture)
        ]


@dataclass(eq=False, kw_only=True)
class DoorsOf(ValueOf):
    """
    The doors of a piece of furniture, or of the one that a shelf is in.
    """

    furniture: HasRootBody
    """
    The piece of furniture, or a shelf.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "furniture"

    def __call__(self) -> list[Door]:
        root = self.furniture.root
        bodies = (root, root.parent_kinematic_structure_entity)
        return [
            door
            for each in self.furniture._world.get_semantic_annotations_by_type(
                semantic_annotation_type=HasDoors
            )
            if each.root in bodies
            for door in each.doors
        ]


@dataclass(eq=False, kw_only=True)
class IsHousingOf(YesOrNo):
    """
    Whether one piece of furniture is only what another is built into, such as the rack
    around a fridge.

    The digital twin goes by names, and calls both a fridge then. What can be opened is
    the thing itself.
    """

    outer: HasRootBody
    """
    What may be only the housing.
    """

    inner: HasRootBody
    """
    What may be built into it.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "outer"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        outer, inner = self.outer, self.inner
        if type(outer) is not type(inner) or outer.root is inner.root:
            return False
        if self._has_door(thing=outer) or not self._has_door(thing=inner):
            return False
        branch = outer._world.get_kinematic_structure_entities_of_branch(
            root=outer.root
        )
        return inner.root in branch

    @staticmethod
    def _has_door(*, thing: HasRootBody) -> bool:
        """
        :return: Whether a thing has a door of its own.
        """
        return isinstance(thing, HasDoors) and bool(thing.doors)


# %% room


@dataclass(eq=False, kw_only=True)
class AsksForRoom:
    """
    A question for which the surfaces have to be worked out beforehand.
    """

    furniture: HasSupportingSurface
    """
    The surface, or the furniture with its shelves.
    """

    thing: HasRootBody
    """
    What is to go there.
    """

    amount: int = 20
    """
    How many places are looked for on each surface at most.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "furniture"


@dataclass(eq=False, kw_only=True)
class FreePlacesOn(AsksForRoom, ValueOf):
    """
    Free places for something, as CRAM samples them, those that CRAM prefers first.

    They keep away from what stands there. CRAM only asks that the middle of the thing is
    on the surface, so places without room for its whole foot are left out here.
    """

    around: HasRootBody | None = None
    """
    What the places are to be close to, if anything.
    """

    def __call__(self) -> list[Point3Dimensional]:
        shelves = ShelvesOf(furniture=self.furniture)()
        has_only_shelves = shelves and DoorsOf(furniture=self.furniture)()
        levels = shelves if has_only_shelves else [self.furniture, *shelves]
        return [place for each in levels for place in self._places(surface=each)]

    def _places(self, *, surface: HasSupportingSurface) -> list[Point3Dimensional]:
        """
        CRAM samples around the objects that it has noted on a surface, and noting them
        hangs them under it. That is wrong for parts of furniture, so they are only lent
        to it.

        :return: The free places on one surface, in the world.
        """
        there = [
            each
            for each in self._things_on(surface=surface)
            if each.root is not self.thing.root
        ]
        around = self.around
        is_missing = around is not None and around.root not in {
            each.root for each in there
        }
        if surface.supporting_surface is None or is_missing:
            return []
        noted, surface.objects = surface.objects, there
        try:
            places = surface.sample_points_from_surface(
                body_to_sample_for=self.thing,
                category_of_interest=None if around is None else type(around),
                amount=self.amount,
            )
        finally:
            surface.objects = noted
        world = surface._world
        in_world = [
            world.transform(spatial_object=each, target_frame=world.root)
            for each in places
        ]
        return [
            each
            for each in in_world
            if can_stand(
                thing=self.thing, furniture=surface, middle=each.to_np()[:3]
            )
        ]

    @staticmethod
    def _things_on(*, surface: HasSupportingSurface) -> list[HasRootBody]:
        """
        :return: Everything that a surface carries now.
        """
        return [
            each
            for each in surface._world.semantic_annotations
            if isinstance(each, HasRootBody)
            and each.root.has_collision()
            and SupportedBy(supported=each.root, supporting=surface.root)()
        ]


@dataclass(eq=False, kw_only=True)
class HasRoomFor(AsksForRoom, YesOrNo, TellsItsSource):
    """
    Whether there is room for something on a surface, or in a piece of furniture.

    Nobody has looked into a drawer that is shut. What is behind the shut door of other
    furniture is told by :class:`ShutDoorBefore`.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or that nobody has looked.
        """
        if self._is_shut:
            return NOT_KNOWN
        places = FreePlacesOn(
            furniture=self.furniture, thing=self.thing, amount=self.amount
        )
        return bool(places())

    @property
    def source(self) -> FactSource:
        return FactSource.NOT_SEEN if self._is_shut else FactSource.MEASURED

    @property
    def _is_shut(self) -> bool:
        """
        Whether it moves itself, such as a drawer, and is shut.
        """
        furniture = self.furniture
        can_move = isinstance(furniture, HasMovableJoint)
        return can_move and IsOpen(part=furniture).said is False


@dataclass(eq=False, kw_only=True)
class ShutDoorBefore(AsksForRoom, ValueOf):
    """
    The shut door that most of the free places for something are behind.

    None if there is a place that is behind no shut door, or no place at all. A place is
    behind the door that covers it when all doors are shut.
    """

    places: list[Point3Dimensional] | None = None
    """
    The places that count, if not all free ones do.
    """

    def __call__(self) -> Door | None:
        places = self.places
        if places is None:
            places = FreePlacesOn(
                furniture=self.furniture, thing=self.thing, amount=self.amount
            )()
        doors = Counter(self._door_before(place=each) for each in places)
        if not doors or None in doors:
            return None
        return max(doors, key=lambda each: (doors[each], str(each.root.name)))

    def _door_before(self, *, place: Point3Dimensional) -> Door | None:
        """
        Where the doors are when they are shut tells which of them covers a place.

        The world gives them in no order, and the same place has to have the same door
        each time.

        :return: The door as high as the place is, and of two side by side the one that
            is closer to it, if it is shut.
        """
        x, y, z = place.to_np()[:3]
        covering = {}
        for door in DoorsOf(furniture=self.furniture)():
            low, high = self._box_when_shut(door=door)
            if low[2] <= z <= high[2]:
                middle = (low + high)[:2] / 2
                distance = round(float(np.linalg.norm(middle - (x, y))), 3)
                covering[distance, str(door.root.name)] = door
        if not covering:
            return None
        closest = covering[min(covering)]
        return closest if IsOpen(part=closest).said is False else None

    @staticmethod
    def _box_when_shut(*, door: Door) -> tuple[np.ndarray, np.ndarray]:
        """
        :return: The lowest and the highest corner of the box around a door in the
            world, as it is mounted.
        """
        connection = door.root.parent_connection
        root_T_door = (
            connection.parent.global_transform.to_np()
            @ connection.reference_origin_expression.to_np()
        )
        corners = door.root.combined_mesh.vertices @ root_T_door[:3, :3].T
        corners = corners + root_T_door[:3, 3]
        return corners.min(axis=0), corners.max(axis=0)


# %% what has changed


@dataclass(eq=False, kw_only=True)
class HasMovedSince(YesOrNo):
    """
    Whether something is somewhere else than before.
    """

    thing: HasRootBody
    """
    What may have moved.
    """

    before: Snapshot
    """
    The moment that it is compared with.
    """

    further_than: float = field(default=0.01)
    """
    How far it has to have moved to count, in metres.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        now = Snapshot.position_of(body=self.thing.root)
        way = now - self.before.position_then(thing=self.thing)
        return bool(np.linalg.norm(way) > self.further_than)


@dataclass(eq=False, kw_only=True)
class RiseSince(ValueOf):
    """
    By how much something is higher than before, in metres.

    It is negative if it is lower.
    """

    thing: HasRootBody
    """
    What may be higher.
    """

    before: Snapshot
    """
    The moment that it is compared with.
    """

    def __call__(self) -> float:
        now = Snapshot.position_of(body=self.thing.root)
        return float(now[2] - self.before.position_then(thing=self.thing)[2])


@dataclass(eq=False, kw_only=True)
class FillLevelGainSince(ValueOf):
    """
    By how much something is fuller than before, as a share of what goes into it.

    It is negative if it is less full, and only known if the level is measured.
    """

    thing: HasRootBody
    """
    The vessel.
    """

    before: Snapshot
    """
    The moment that it is compared with.
    """

    def __call__(self) -> float:
        now = Snapshot.measured_level_of(thing=self.thing)
        before = self.before.levels.get(self.thing.root)
        return NOT_KNOWN if now is None or before is None else now - before
