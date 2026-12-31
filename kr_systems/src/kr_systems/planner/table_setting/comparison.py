"""
Compares a goal with the digital twin, as it is now or as a plan expects it to be.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.factories import (
    and_,
    entity,
    exists,
    not_,
    variable,
)
from krrood.entity_query_language.predicate import HasType
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.digital_twin import Frames, NamedSpot
from semantic_digital_twin.reasoning.predicates import (
    InsideRegion,
    SupportedBy,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.world import World

from kr_systems.planner.goals.aims import GoalInWorld, Option
from kr_systems.planner.table_setting.goals import NotKnownHere, SetTable, Wanted
from kr_systems.planner.goals.needs import IsInSpot, PartIsOpen, SpotOn
from kr_systems.planner.table_setting.settings import SettingItem, SettingsFromFrames, TableSetting
from kr_systems.planner.plans.surroundings import Surroundings
from kr_systems.planner.table_setting.table_areas import TableLayout


@dataclass(kw_only=True)
class Comparison(GoalInWorld):
    """
    A table that is to be set, written as one condition for each thing that belongs on it
    (:meth:`is_there`), and what of it is there.

    Something is in its place if most of it is inside its area and the table carries it.
    """

    goal: SetTable
    """
    How the table should be.
    """

    settings: SettingsFromFrames
    """
    What the frames say about a table that is set.
    """

    @property
    def world(self) -> World:
        """
        The digital twin that the table is in.
        """
        return self.goal.table._world

    @property
    def frames(self) -> Frames:
        return self.settings.frames

    @cached_property
    def setting(self) -> TableSetting:
        """
        What belongs to the meal.
        """
        return self.settings.setting_for_meal(meal=self.goal.meal)

    @cached_property
    def layout(self) -> TableLayout:
        """
        Where on the table everything belongs.
        """
        return TableLayout(goal=self.goal, setting=self.setting)

    def look_again(self) -> Comparison:
        """
        :return: The same for the world as it is now. The table stays where it is, so
            its areas are not worked out again.
        """
        fresh = Comparison(goal=self.goal, settings=self.settings)
        fresh.setting, fresh.layout = self.setting, self.layout
        return fresh

    # %% what the goal asks for

    @cached_property
    def wanted(self) -> tuple[Wanted, ...]:
        """
        Every single thing that should be there: seat by seat, and then what everybody
        shares.
        """
        at_seats = [
            Wanted(
                frame_name=item.frame_name,
                usual_type=item.annotation_type,
                accepted_type=item.accepted_type,
                table=self.goal.table,
                spot=self.layout.spots_at_seats[seat, item.position],
                seat=seat,
            )
            for seat in range(1, self.goal.people + 1)
            for item in self._known(items=self.setting.at_each_seat)
        ]
        shared = [
            Wanted(
                frame_name=item.frame_name,
                usual_type=item.annotation_type,
                accepted_type=item.accepted_type,
                table=self.goal.table,
                spot=self.layout.shared_spot,
            )
            for item in self._known(items=self.setting.shared)
        ]
        return (*at_seats, *shared)

    @property
    def aims(self) -> tuple[Wanted, ...]:
        """
        The same in the order in which it is best put there: what is further in on the
        table comes first, since an arm gets there over what lies in front of it, and a
        hand that sets something down behind a knife would touch the knife.
        """
        return tuple(
            sorted(
                self.wanted,
                key=lambda want: -self.layout.metres_in(spot=want.spot),
            )
        )

    @cached_property
    def not_known_here(self) -> tuple[NotKnownHere, ...]:
        """
        What belongs to the meal although the digital twin has no class for it, or
        nobody can tell its place.
        """
        at_seats = [
            NotKnownHere(frame_name=item.frame_name, seat=seat)
            for seat in range(1, self.goal.people + 1)
            for item in self.setting.at_each_seat
            if item.annotation_type is None
        ]
        at_seats += [
            NotKnownHere(frame_name=item.frame_name, seat=seat, position=words)
            for seat in range(1, self.goal.people + 1)
            for item, words in self.setting.without_place
        ]
        shared = [
            NotKnownHere(frame_name=item.frame_name)
            for item in self.setting.shared
            if item.annotation_type is None
        ]
        return (*at_seats, *shared)

    @staticmethod
    def _known(*, items: tuple[SettingItem, ...]) -> list[SettingItem]:
        """
        :return: The items that the digital twin has a class for.
        """
        return [item for item in items if item.annotation_type is not None]

    # %% what of it is there

    @cached_property
    def graspable_things(self) -> tuple[IsGraspable, ...]:
        """
        Everything in the world that can be taken.
        """
        thing = variable(IsGraspable, domain=self.world.semantic_annotations)
        return tuple(entity(thing).tolist())

    @staticmethod
    def is_there(*, want: Wanted, thing: HasRootBody) -> SymbolicExpression:
        """
        :param want: What should be there, as a variable or as an object.
        :param thing: What may be it, as a variable or as an object.
        :return: The condition that the thing is what is wanted, and in its place.
        """
        return and_(
            HasType(variable=thing, types_=want.accepted_type),
            SupportedBy(supported=thing.root, supporting=want.table.root),
            InsideRegion(body=thing.root, region=want.spot.root),
        )

    def fulfilled(self, *, state: State | None = None) -> list[Wanted]:
        """
        :param state: What a plan expects.

            None for the world as it is now.
        :return: What is there and in its place.
        """
        want = variable(Wanted, domain=self.wanted)
        thing = variable(IsGraspable, domain=self.graspable_things)
        there = exists(thing, self.is_there(want=want, thing=thing))
        return entity(want).where(there).tolist(state=state)

    def missing(self, *, state: State | None = None) -> list[Wanted]:
        """
        :param state: What a plan expects.

            None for the world as it is now.
        :return: What is not there or not in its place, in the order in which it is best
            put there.
        """
        want = variable(Wanted, domain=self.aims)
        thing = variable(IsGraspable, domain=self.graspable_things)
        there = exists(thing, self.is_there(want=want, thing=thing))
        return entity(want).where(not_(there)).tolist(state=state)

    def things_in_place(self, *, state: State | None = None) -> list[IsGraspable]:
        """
        :param state: What a plan expects.

            None for the world as it is now.
        :return: Each thing that is where the goal wants something like it.
        """
        want = variable(Wanted, domain=self.wanted)
        thing = variable(IsGraspable, domain=self.graspable_things)
        there = exists(want, self.is_there(want=want, thing=thing))
        return entity(thing).where(there).tolist(state=state)

    def things_on_table(self, *, state: State | None = None) -> list[IsGraspable]:
        """
        :param state: What a plan expects.

            None for the world as it is now.
        :return: Everything that can be taken from the table.
        """
        thing = variable(IsGraspable, domain=self.graspable_things)
        carried = SupportedBy(supported=thing.root, supporting=self.goal.table.root)
        return entity(thing).where(carried).tolist(state=state)

    def is_in_spot(self, *, thing: IsGraspable, spot: NamedSpot) -> bool:
        """
        :return: Whether a thing stands in a spot of the table now.
        """
        stands = SupportedBy(supported=thing.root, supporting=self.goal.table.root)
        return bool(stands() and InsideRegion(body=thing.root, region=spot.root)())

    # %% what a plan can do about it

    def place_of(self, *, spot: NamedSpot) -> SpotOn:
        """
        :return: A spot with the table that it is on.
        """
        return SpotOn(
            carrier=self.goal.table,
            spot=spot,
            has_room_for_several=spot is self.layout.shared_spot,
        )

    @cached_property
    def places(self) -> tuple[SpotOn, ...]:
        """
        All spots of the table.
        """
        return tuple(self.place_of(spot=each) for each in self.layout.spots)

    def asides(self, *, room: Surroundings) -> tuple[SpotOn, ...]:
        """
        :return: The middle of the table, for what is only in the way.
        """
        return (self.place_of(spot=self.layout.shared_spot),)

    def options(self, *, aim: Wanted, state: State, room: Surroundings) -> list[Option]:
        """
        :return: Each thing that will do in its spot, the best first: the usual thing
            rather than one that will do, something on the table rather than something
            from elsewhere, and something in the open rather than something behind a shut
            door. What belongs where it is stays there.
        """
        in_place = self.things_in_place(state=state)
        on_table = self.things_on_table(state=state)
        thing = variable(IsGraspable, domain=self.graspable_things)
        will_do = entity(thing).where(HasType(variable=thing, types_=aim.accepted_type))

        def shut_parts(thing: IsGraspable) -> int:
            needs = [PartIsOpen(part=each) for each in room.before.of(thing=thing)]
            return sum(not need.is_met(state=state) for need in needs)

        candidates = sorted(
            (each for each in will_do.tolist() if each not in in_place),
            key=lambda each: (
                not isinstance(each, aim.usual_type),
                each not in on_table,
                shut_parts(each),
            ),
        )
        place = self.place_of(spot=aim.spot)
        return [
            Option(
                needs=(
                    IsInSpot(
                        thing=each,
                        carrier=place.carrier,
                        spot=place.spot,
                        has_room_for_several=place.has_room_for_several,
                    ),
                )
            )
            for each in candidates
        ]
