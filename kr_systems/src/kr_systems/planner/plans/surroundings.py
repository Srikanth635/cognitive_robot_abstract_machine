"""
What there is for a plan: the things, the hands, and what stands before what.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from krrood.entity_query_language.factories import ConditionType, entity, not_, variable
from kr_systems.knowledge_systems.frames.digital_twin import Frames, NamedSpot
from semantic_digital_twin.robots.robot_parts import Arm, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from typing_extensions import Any
from kr_systems.world.world_agent import RestsOn, StandsOn

from kr_systems.planner.goals.needs import IsInSpot, SpotOn
from kr_systems.planner.plans.shut_away import PartsBefore


@dataclass(kw_only=True)
class Surroundings:
    """
    A look at the digital twin as it is now.
    """

    world: World
    """
    The digital twin.
    """

    frames: Frames
    """
    What is known of such things.
    """

    before: PartsBefore
    """
    Knows which doors and drawers are in front of things.
    """

    _carriers: dict[HasRootBody, tuple[HasRootBody, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found to carry each thing.
    """

    _kinds: dict[int, frozenset[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found of what things are.
    """

    _not_inside: dict[tuple[int, int], list[ConditionType]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    That things are not in spots, in EQL, since the same is said again and again.
    """

    # %% what there is

    @cached_property
    def things(self) -> tuple[IsGraspable, ...]:
        """
        Everything that can be taken.
        """
        thing = variable(IsGraspable, domain=self.world.semantic_annotations)
        return tuple(each for each in entity(thing).tolist() if self.is_thing(each))

    def is_thing(self, filler: Any) -> bool:
        """
        :return: Whether something can be taken away. A door and its handle can be
            grasped as well, and are parts of furniture.
        """
        if not isinstance(filler, IsGraspable) or isinstance(filler, HasMovableJoint):
            return False
        return "Item" in self._lineage(annotation=filler)

    @cached_property
    def surfaces(self) -> tuple[HasSupportingSurface, ...]:
        """
        Everything that things can stand on, apart from what can be taken itself.
        """
        surfaces = self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=HasSupportingSurface
        )
        return tuple(each for each in surfaces if not self.is_thing(each))

    @cached_property
    def furniture(self) -> tuple[HasRootBody, ...]:
        """
        Everything that the frames call a surface, which can be something that the
        digital twin has no top for, such as a sink.
        """
        others = [
            each
            for each in self.world.semantic_annotations
            if isinstance(each, HasRootBody)
            and not isinstance(each, HasSupportingSurface)
            and not self.is_thing(each)
            and self.frames.catalogue.meant_by(each) is not None
            and "Surface" in self._lineage(annotation=each)
        ]
        return (*self.surfaces, *others)

    @cached_property
    def hands(self) -> tuple[EndEffector, ...]:
        """
        The hands of the robots.
        """
        arms = self.world.get_semantic_annotations_by_type(semantic_annotation_type=Arm)
        return tuple(arm.end_effector for arm in arms if arm.end_effector is not None)

    def annotation_of(self, *, body: KinematicStructureEntity) -> HasRootBody | None:
        """
        :return: What a body or region is, a thing that can be taken first.
        """
        found = [
            each
            for each in self.world.semantic_annotations
            if getattr(each, "root", None) is body
        ]
        found.sort(key=lambda each: not self.is_thing(each))
        return next(iter(found), None)

    # %% what is where

    def carriers_of(self, *, thing: HasRootBody) -> tuple[HasRootBody, ...]:
        """
        :return: The surfaces that a thing rests on now.
        """
        if thing not in self._carriers:
            self._carriers[thing] = tuple(
                each
                for each in self.surfaces
                if RestsOn(thing=thing, carrier=each).said
            )
        return self._carriers[thing]

    def furniture_around(self, *, thing: HasRootBody) -> list[HasRootBody]:
        """
        :return: The furniture that a thing is on or in now, what it rests on first.
        """
        carriers = self.carriers_of(thing=thing)
        others = [
            each
            for each in self.surfaces_and_housings
            if not any(each is other for other in carriers)
            and StandsOn(thing=thing, furniture=each).said
        ]
        return [*carriers, *others]

    @cached_property
    def surfaces_and_housings(self) -> tuple[HasRootBody, ...]:
        """
        The surfaces, and the furniture that has some.
        """
        parents = {
            id(each.root.parent_kinematic_structure_entity) for each in self.surfaces
        }
        housings = [
            each
            for each in self.world.semantic_annotations
            if isinstance(each, HasRootBody)
            and not isinstance(each, HasSupportingSurface)
            and not self.is_thing(each)
            and id(each.root) in parents
            and each.root is not self.world.root
        ]
        return (*self.surfaces, *housings)

    def not_inside(self, *, thing: HasRootBody, spot: NamedSpot) -> list[ConditionType]:
        """
        :return: That a thing is not in a spot.
        """
        key = (id(thing), id(spot))
        if key not in self._not_inside:
            inside = IsInSpot(thing=thing, spot=spot, carrier=thing).facts()[1:]
            self._not_inside[key] = [not_(each) for each in inside]
        return self._not_inside[key]

    # %% what things are

    def kinds_of(self, *, filler: Any) -> frozenset[str]:
        """
        :return: The names of all frames for something, the general ones included, and
            of the furniture that it is a part of.
        """
        annotation = filler.carrier if isinstance(filler, SpotOn) else filler
        if id(annotation) not in self._kinds:
            kinds = set(self._lineage(annotation=annotation))
            if not self.is_thing(annotation):
                whole = self.whole_of(surface=annotation)
                if whole is not None:
                    kinds.update(self._lineage(annotation=whole))
            self._kinds[id(annotation)] = frozenset(kinds)
        return self._kinds[id(annotation)]

    def whole_of(self, *, surface: HasRootBody) -> HasRootBody | None:
        """
        :return: The furniture that something is a part of, such as the fridge of a
            shelf, or None if it stands for itself.
        """
        parent = surface.root.parent_kinematic_structure_entity
        if parent is None or parent is self.world.root:
            return None
        found = (
            each
            for each in self.world.semantic_annotations
            if isinstance(each, HasRootBody) and each.root is parent
        )
        return next(found, None)

    def _lineage(self, *, annotation: HasRootBody) -> tuple[str, ...]:
        """
        What can be taken is an item, even if people call it by what is in it, such as
        a box of cereal.

        :return: The names of the frames for something, by its own class.
        """
        known = self.frames.catalogue.meant_by(annotation)
        is_item = isinstance(annotation, IsGraspable)
        if known is not None:
            is_packed = is_item and "Substance" in known.lineage
            return (*known.lineage, "Item") if is_packed else known.lineage
        return ("Item" if is_item else "Surface", "Entity")

    def can_be(self, *, filler: Any, state: str) -> bool:
        """
        :return: Whether a state applies to such a thing, such as ``cut`` to bread.
        """
        known = self.frames.catalogue.meant_by(filler)
        return known is not None and state in known.applicable_slots
