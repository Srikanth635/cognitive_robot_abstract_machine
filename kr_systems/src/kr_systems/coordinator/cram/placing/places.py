"""
The options for where something can go, and what the world says of each.

The world agent is asked each time that somebody looks. In here it is decided which
surface it is to be. Where the robot stands and which arm it takes are left to CRAM, see
:mod:`kr_systems.coordinator.cram.action.left_to_coraplex`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
from kr_systems import NOT_KNOWN
from krrood.entity_query_language.factories import entity, variable
from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    ShelfLayer,
)
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any, Iterable, Iterator, Sequence
from kr_systems.world.world_agent import FreePlacesOn, IsHousingOf, IsOpen, ShutDoorBefore, WorldAgent

from kr_systems.coordinator import By, Decision, Fact, Grade, OpenChoice, Option, Step
from kr_systems.coordinator.cram.placing.spots import SpotInWords
from kr_systems.coordinator.cram.systems.structures import HasRoom
from kr_systems.coordinator.cram.systems.structures import IsOpen as IsOpenNow


def free_places(
    *,
    world: WorldAgent,
    furniture: HasSupportingSurface,
    thing: HasRootBody,
    amount: int = 20,
    spot: SpotInWords | None = None,
) -> list[Point3Dimensional]:
    """
    :param amount: How many places there are at most, on each surface of the furniture.
    :param spot: Where on it, in words, if anybody said so.
    :return: Free places for a thing, in the world, those first that CRAM prefers.
    """
    if spot is None:
        question = FreePlacesOn(furniture=furniture, thing=thing, amount=amount)
        return world.ask(question, asked_by="coordinator").holds
    around = FreePlacesOn(
        furniture=furniture, thing=thing, amount=10 * amount, around=spot.other
    )
    places = world.ask(around, asked_by="coordinator").holds
    fitting = spot.fitting(points=places)
    return world.ask(fitting, asked_by="coordinator").holds[:amount]


@dataclass(frozen=True, eq=False, kw_only=True)
class OfferedPlace:
    """
    A place that Coraplex was given to try.
    """

    point: np.ndarray
    """
    Where it is in the world.
    """

    decision: Decision
    """
    The decision behind it.
    """


@dataclass(kw_only=True, eq=False)
class PlacesFromCoordinator(Iterable[Pose3Dimensional]):
    """
    The places for one step in the order in which Coraplex is to try them.

    It offers those of the option that was decided on, and only once all of them have
    failed asks the coordinator what comes next.
    """

    world: WorldAgent
    """
    Whoever is asked about the world.
    """

    graspable: IsGraspable
    """
    What is put away.
    """

    step: Step | None = None
    """
    The step that decides.

    It is made with the options, and so set after them.
    """

    goal: str = "goal_pose"
    """
    The field of the action.
    """

    places_per_surface: int = 20
    """
    How many places the digital twin samples on each, all of which are tried.
    """

    spot: SpotInWords | None = None
    """
    Where on a surface, in words, if anybody said so.
    """

    listed: Sequence[Pose3Dimensional] | None = None
    """
    The only poses that come into question, if the plan lists some.
    """

    offered: dict[str, int] = field(default_factory=dict, init=False)
    """
    By option, how many places were offered.
    """

    near_a_surface: float = 0.05
    """
    How far off a surface a listed pose may be and still count as on it, in m.
    """

    skipped: dict[str, str] = field(default_factory=dict, init=False)
    """
    By option, why nothing could be put there although it was decided on.
    """

    offered_places: list[OfferedPlace] = field(default_factory=list, init=False)
    """
    Every place that was offered so far.
    """

    _sorted: dict[Body, list[Pose3Dimensional]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    By the body of a surface, the listed poses on it.
    """

    _sorted_at: tuple[int, int] | None = field(default=None, init=False, repr=False)
    """
    The version of the world that they were sorted in.
    """

    # %% the options

    def open_goal(self, *, words: str) -> OpenChoice:
        """
        :param words: What the field means.
        :return: The field as a choice between the options.
        """
        return OpenChoice(name=self.goal, words=words, options=self.options())

    def options(self) -> list[Option]:
        """
        A shelf inside of furniture that is an option itself is part of that, and what
        only houses a thing of its own sort is left out for that thing.

        :return: Everything in the world that something can be put on or into, whatever
            it is.
        """
        surfaces = self._surfaces()
        roots = {each.root for each in surfaces}
        found: dict[Body, Option] = {}
        for each in sorted(surfaces, key=lambda each: str(each.root.name)):
            parent = each.root.parent_kinematic_structure_entity
            is_part = isinstance(each, ShelfLayer) and parent in roots
            if is_part or each.root in found:
                continue
            if self.listed is not None and not self._listed_on(surface=each):
                continue
            kind = type(each).__name__
            name = f"{kind} {each.root.name.name}"
            found[each.root] = Option(
                name=name,
                sort=kind,
                built_in=self._built_into(surface=each),
                thing=each,
                look=partial(self.look, surface=each, name=name),
            )
        return [*found.values()]

    def _surfaces(self) -> list[HasSupportingSurface]:
        """
        What stands on or in the thing itself is no place for it.

        :return: Everything that carries something, without what only houses another.
        """
        root = self.graspable.root
        own = (root, *root.child_kinematic_structure_entities)
        surfaces = [
            each
            for each in self.world.world.semantic_annotations
            if isinstance(each, HasSupportingSurface) and each.root not in own
        ]
        outer = variable(HasSupportingSurface, domain=surfaces)
        inner = variable(HasSupportingSurface, domain=surfaces)
        housing = entity(outer).where(IsHousingOf(outer=outer, inner=inner))
        housings = {*self._ask(question=housing)}
        return [each for each in surfaces if each not in housings]

    def _built_into(self, *, surface: HasRootBody) -> tuple[str, ...]:
        """
        What somebody can take away is not part of it.

        :return: The sorts of what is mounted on a surface for good.
        """
        for_good = [
            each
            for each in self.world.world.semantic_annotations
            if isinstance(each, HasRootBody) and not isinstance(each, IsGraspable)
        ]
        part = variable(HasRootBody, domain=for_good)
        holder = part.root.parent_kinematic_structure_entity
        mounted = entity(part).where(holder == surface.root)
        kinds = {type(each).__name__ for each in self._ask(question=mounted)}
        return tuple(sorted(kinds))

    def look(self, *, surface: HasRootBody, name: str) -> list[Fact]:
        """
        :param name: The name of the option.
        :return: What the world says of a surface now.
        """
        thing = self.graspable.root.name.name
        spot = "" if self.spot is None else f", {self.spot},"
        if self._is_shut_itself(surface=surface):
            return [
                Fact(
                    words=f"{name} is shut, and nobody has looked into it",
                    holds=NOT_KNOWN,
                    grade=Grade.NOT_SEEN,
                    option=name,
                    needs=f"open {surface.root.name.name}",
                    what=IsOpenNow(),
                )
            ]
        places = self._places_on(surface=surface)
        if not places:
            words = f"there is no room for {thing}{spot} on {name}"
            return [Fact(words=words, holds=False, option=name, what=HasRoom())]
        door = self._shut_door_before(surface=surface, places=places)
        if door is None:
            words = f"there is room for {thing}{spot} on {name}"
            return [Fact(words=words, option=name, what=HasRoom())]
        door_name = door.root.name.name
        return [
            Fact(
                words=f"there is room for {thing}{spot} in {name}, behind {door_name}, "
                "which is shut",
                holds=False,
                option=name,
                needs=f"open {door_name}",
                what=HasRoom(behind=type(door).__name__),
            )
        ]

    # %% doors

    def _is_shut_itself(self, *, surface: HasRootBody) -> bool:
        """
        :return: Whether it is something that moves itself, such as a drawer, and is
            shut.
        """
        can_move = isinstance(surface, HasMovableJoint)
        return can_move and self._ask(question=IsOpen(part=surface)) is False

    def _shut_door_before(
        self, *, surface: HasRootBody, places: list[Point3Dimensional]
    ) -> Door | None:
        """
        :param places: Places on the surface.
        :return: The shut door that most of the places are behind; none if there is one
            that is behind no shut door.
        """
        question = ShutDoorBefore(
            furniture=surface, thing=self.graspable, places=places
        )
        return self._ask(question=question)

    def door_to_open(self) -> Door | None:
        """
        :return: What has to be opened before what was decided can be done.
        """
        chosen = self.step.decisions[self.goal].chosen
        if chosen is None:
            return None
        places = self._places_on(surface=chosen.thing)
        return self._shut_door_before(surface=chosen.thing, places=places)

    # %% the places, one after the other

    def _places_on(self, *, surface: HasRootBody) -> list[Point3Dimensional]:
        """
        :return: The free places on a surface, or those that the plan lists there.
        """
        if self.listed is not None:
            return [
                Point3Dimensional(*pose, reference_frame=self.world.world.root)
                for pose in map(self._position_of, self._listed_on(surface=surface))
            ]
        return free_places(
            world=self.world,
            furniture=surface,
            thing=self.graspable,
            amount=self.places_per_surface,
            spot=self.spot,
        )

    def _ask(self, *, question: Any) -> Any:
        """
        :return: What the world agent answers.
        """
        return self.world.ask(question, asked_by="coordinator").holds

    def __iter__(self) -> Iterator[Pose3Dimensional]:
        """
        Coraplex draws from this while the robot stands still, and tries each in a copy
        of the world. Whatever it comes back from has failed.

        :return: The places, those of the best option first.
        """
        self.offered.clear()
        self.skipped.clear()
        coordinator = self.step.coordinator
        # Coraplex draws the first only once the step before is over
        with coordinator.moving(is_moving=False):
            self.world.prepare()
            self.step.recheck()
            if not self.step.is_ready:
                return
        while (decision := self.step.decisions[self.goal]).chosen is not None:
            yield from self.offer(decision=decision)
            if decision.settled_by is By.A_TRY:
                return
            with coordinator.moving(is_moving=False):
                self.step.next_best(field_name=self.goal)

    def offer(self, *, decision: Decision) -> Iterator[Pose3Dimensional]:
        """
        :return: The places of the option that was decided on, or the poses that the
            plan lists there, as they are.
        """
        option = decision.chosen
        places = self._places_on(surface=option.thing)
        door = self._shut_door_before(surface=option.thing, places=places)
        if door is not None:
            door_name = door.root.name.name
            self.skipped[option.name] = f"{door_name} is shut"
            why = f"it is behind {door_name}, which is shut"
            self.step.did_not_work(option=option, why=why)
            return
        if self.listed is not None:
            for pose in self._listed_on(surface=option.thing):
                place = self._position_of(pose)
                self.offered_places.append(OfferedPlace(point=place, decision=decision))
                yield pose
            return
        for place in (each.to_np()[:3] for each in places):
            self.offered[option.name] = self.offered.get(option.name, 0) + 1
            self.offered_places.append(OfferedPlace(point=place, decision=decision))
            x, y, z = place
            root = self.world.world.root
            yield Pose3Dimensional.from_xyz_rpy(x=x, y=y, z=z, reference_frame=root)
            why = f"the place at {x:.2f}, {y:.2f}, {z:.2f}: Coraplex found no way to do it"
            self.step.did_not_work(option=option, why=why)

    # %% what the plan lists

    def _position_of(self, pose: Pose3Dimensional) -> np.ndarray:
        """
        :return: Where a pose is in the world.
        """
        root = self.world.world.root
        in_world = self.world.world.transform(spatial_object=pose, target_frame=root)
        return in_world.to_np()[:3, 3]

    def _listed_on(self, *, surface: HasRootBody) -> list[Pose3Dimensional]:
        """
        :return: The listed poses at which the thing would stand on or in a surface, and
            not on something else that is closer around them.
        """
        world = self.world.world
        version = world.get_world_model_manager().version, world.state.version
        if self._sorted_at != version:
            self._sorted, self._sorted_at = self._listed_by_surface(), version
        return self._sorted.get(surface.root, [])

    def _listed_by_surface(self) -> dict[Body, list[Pose3Dimensional]]:
        """
        A shelf counts as the furniture that it is part of, as in :meth:`options`.

        :return: By the body of a surface, the listed poses that it is closest around.
        """
        surfaces = self._surfaces()
        roots = {each.root for each in surfaces}
        bounds = {}
        for each in surfaces:
            mesh = each.root.combined_mesh.copy()
            mesh.apply_transform(each.root.global_transform.to_np())
            parent = each.root.parent_kinematic_structure_entity
            is_part = isinstance(each, ShelfLayer) and parent in roots
            bounds[each.root] = parent if is_part else each.root, *mesh.bounds
        bottom = self.graspable.root.combined_mesh.bounds[0][2]
        found: dict[Body, list[Pose3Dimensional]] = {}
        for pose in self.listed:
            place = self._position_of(pose)
            place[2] += bottom
            around = [
                ((round(off, 2), float(np.prod(high - low))), carrier)
                for carrier, low, high in bounds.values()
                if (off := max(0.0, (low - place).max(), (place - high).max()))
                <= self.near_a_surface
            ]
            if around:
                closest = min(around, key=lambda each: each[0])[1]
                found.setdefault(closest, []).append(pose)
        return found

    # %% which option a place belongs to

    def take(self, *, pose: Pose3Dimensional) -> Option | None:
        """
        Coraplex may have looked further ahead than it went, so what holds from now on
        is what it took.

        :param pose: The goal that Coraplex went to.
        :return: The option that it belongs to.
        """
        decision = self._decision_behind(pose=pose)
        if decision is None:
            return None
        self.step.decisions[self.goal] = decision
        return decision.chosen

    def option_behind(self, *, pose: Pose3Dimensional) -> Option | None:
        """
        :return: The option that a goal belongs to. Nothing is changed by asking.
        """
        decision = self._decision_behind(pose=pose)
        return None if decision is None else decision.chosen

    def _decision_behind(self, *, pose: Pose3Dimensional) -> Decision | None:
        """
        :param pose: A goal, which can also be in a copy of the world.
        :return: The decision that it was offered for.
        """
        frame = pose.reference_frame
        world = self.world.world if frame is None else frame._world
        in_world = world.transform(spatial_object=pose, target_frame=world.root)
        there = in_world.to_np()[:3, 3]
        return next(
            (
                each.decision
                for each in self.offered_places
                if np.linalg.norm(each.point - there) < 1e-3
            ),
            None,
        )
