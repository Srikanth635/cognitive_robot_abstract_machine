"""
What a slot of the frames means in the digital twin.

This is the only place where that is written down, once for each slot, and it is about
what is true of any thing: whether it is held, where it is, whether it is open. A slot
that is not in here still counts in a plan, as a note that nobody can check
(:class:`~kr_systems.planner.goals.needs.IsInState`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from coraplex.querying.predicates import GripperHolds
from krrood.entity_query_language.factories import ConditionType, not_
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from typing_extensions import Any
from kr_systems.world.world_agent import DoorsOf, IsOpen, StandsOn

from kr_systems.planner.goals.needs import (
    HandIsFree,
    IsHeld,
    IsHeldByAny,
    IsInSpot,
    IsInState,
    IsNotSo,
    IsOn,
    Need,
    PartIsOpen,
    PartIsShut,
    SlotValue,
    SpotIsFree,
    SpotOn,
    symbolic,
)
from kr_systems.planner.plans.surroundings import Surroundings


@dataclass(kw_only=True)
class Casting:
    """
    Who plays which role in an action, before that is made.
    """

    hand: EndEffector
    """
    The hand that does it.
    """

    fillers: dict[str, Any]
    """
    What plays each role.
    """

    in_hand: Any | None = None
    """
    What the hand holds for it.

    If a second thing has to be held, it is in another hand.
    """

    room: Surroundings
    """
    The room it is in.
    """

    places: tuple[SpotOn, ...] = field(default=())
    """
    The spots that the plan is about.
    """


# %% meanings


class Meaning(ABC):
    """
    What one slot means.
    """

    @abstractmethod
    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        """
        :return: What has to be so if the slot has to hold a value.
        """

    @abstractmethod
    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        """
        :return: What is so once the slot has come to hold a value.
        """

    def shown(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        """
        :return: How one sees afterwards that the slot has come to hold a value,
            whichever hand was used in the end.
        """
        return self.needs(state=state, casting=casting)


class Noted(Meaning):
    """
    A slot that the digital twin has no predicate for.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        if not isinstance(state.owner, HasRootBody):
            return []
        return [IsInState(thing=state.owner, slot=state.slot, value=state.value)]

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        return [each.condition() for each in self.needs(state=state, casting=casting)]


class Present(Meaning):
    """
    Whether a thing is there. Whatever plays a role comes from the digital twin, so it is.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        return []

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        return []


class Held(Meaning):
    """
    Whether a hand holds a thing. What is held stands on nothing and in no spot.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        thing, room = state.owner, casting.room
        if not state.value:
            return [IsNotSo(opposite=IsHeldByAny(thing=thing, hands=room.hands))]
        if casting.in_hand is thing:
            return [IsHeld(thing=thing, hand=casting.hand)]
        others = tuple(each for each in room.hands if each is not casting.hand)
        return [IsHeldByAny(thing=thing, hands=others)] if others else []

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        thing = symbolic(state.owner)
        held = GripperHolds(end_effector=symbolic(casting.hand), body=thing.root)
        if not state.value:
            return [not_(held)]
        return [held, *self.left_behind(thing=state.owner, casting=casting)]

    def shown(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        held = IsHeldByAny(thing=state.owner, hands=casting.room.hands)
        return [held if state.value else IsNotSo(opposite=held)]

    @staticmethod
    def left_behind(
        *, thing: HasRootBody, casting: Casting, but: Any = None
    ) -> list[ConditionType]:
        """
        :param but: Where it still is.
        :return: That a thing is not any more where it was, or where the plan has put
            it.
        """
        carriers = [
            *casting.room.carriers_of(thing=thing),
            *(each.carrier for each in casting.places),
        ]
        gone = [
            not_(
                SupportedBy(
                    supported=symbolic(thing).root, supporting=symbolic(each).root
                )
            )
            for each in dict.fromkeys(carriers)
            if each is not but
        ]
        spots = dict.fromkeys(each.spot for each in casting.places)
        for spot in spots:
            gone += casting.room.not_inside(thing=thing, spot=spot)
        return gone


class HandEmpty(Meaning):
    """
    Whether the hand holds nothing.

    That follows from what becomes of the thing in it.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        is_free = HandIsFree(hand=casting.hand, things=casting.room.things)
        return [is_free if state.value else IsNotSo(opposite=is_free)]

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        return []

    def shown(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        return []


class Open(Meaning):
    """
    Whether something is open: a door or a drawer itself, or the ones that matter of a
    piece of furniture. Everything else that opens, such as a bottle, is only noted.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        kind = PartIsOpen if state.value else PartIsShut
        parts = self._parts(owner=state.owner, casting=casting)
        if parts is None:
            return Noted().needs(state=state, casting=casting)
        return [kind(part=each) for each in parts]

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        parts = self._parts(owner=state.owner, casting=casting)
        if parts is None:
            return Noted().changes(state=state, casting=casting)
        are_open = [IsOpen(part=symbolic(each)) for each in parts]
        return are_open if state.value else [not_(each) for each in are_open]

    @staticmethod
    def _parts(*, owner: Any, casting: Casting) -> tuple[HasMovableJoint, ...] | None:
        """
        :return: The doors and drawers that matter: those in front of a thing of the
            action that is in there, or else all of them. None if it is no furniture.
        """
        owner = owner.carrier if isinstance(owner, SpotOn) else owner
        if isinstance(owner, HasMovableJoint):
            return (owner,)
        if casting.room.is_thing(owner):
            return None
        inside = [
            each
            for each in casting.fillers.values()
            if casting.room.is_thing(each)
            and StandsOn(thing=each, furniture=owner).said
        ]
        if inside:
            before = casting.room.before
            return tuple(
                dict.fromkeys(part for each in inside for part in before.of(thing=each))
            )
        return tuple(DoorsOf(furniture=owner)())


class Location(Meaning):
    """
    What carries a thing, or in which spot it is.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        thing, place = state.owner, state.value
        if isinstance(place, SpotOn):
            return [
                IsInSpot(
                    thing=thing,
                    carrier=place.carrier,
                    spot=place.spot,
                    has_room_for_several=place.has_room_for_several,
                )
            ]
        if StandsOn(thing=thing, furniture=place).said:
            return []
        return [IsOn(thing=thing, carrier=place)]

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        thing, place = state.owner, state.value
        carrier = place.carrier if isinstance(place, SpotOn) else place
        needs = self.needs(state=state, casting=casting)
        gone = Held.left_behind(thing=thing, casting=casting, but=carrier)
        there = [fact for need in needs for fact in need.facts()]
        if not needs:
            there = IsOn(thing=thing, carrier=carrier).facts()
        return [*gone, *there]


class Clear(Noted):
    """
    Whether nothing is in the way.

    Only of a spot that is said for one thing, the digital twin can tell.
    """

    def needs(self, *, state: SlotValue, casting: Casting) -> list[Need]:
        place = state.owner
        if not isinstance(place, SpotOn):
            return []
        if place.has_room_for_several:
            return []
        moved = casting.fillers.values()
        others = tuple(
            each
            for each in casting.room.things
            if not any(each is other for other in moved)
        )
        return [SpotIsFree(spot=place.spot, carrier=place.carrier, others=others)]

    def changes(self, *, state: SlotValue, casting: Casting) -> list[ConditionType]:
        return Noted().changes(state=state, casting=casting)


MEANINGS: dict[str, Meaning] = {
    "present": Present(),
    "held": Held(),
    "hand_empty": HandEmpty(),
    "open": Open(),
    "location": Location(),
    "clear": Clear(),
}
"""
The meaning of each slot that the digital twin has a predicate for.
"""


def meaning_of(*, slot: str) -> Meaning:
    """
    :return: What a slot means.
    """
    return MEANINGS.get(slot, Noted())


# %% what is so whatever the frames say


def physical_needs(
    *, results: tuple[SlotValue, ...], needed: list[SlotValue], casting: Casting
) -> list[Need]:
    """
    :param results: What the action changes.
    :param needed: What the frame says that it needs.
    :return: What an action needs in any case, since hands and things are solid: nobody
        reaches through a shut door, a handle is taken with a free hand, a drawer does
        not go through the door before it, and two things are not in one spot.
    """
    found: list[Need] = []
    held = [each.owner for each in needed if each.slot == "held" and each.value]
    in_reach = [
        each
        for each in casting.fillers.values()
        if casting.room.is_thing(each) and not any(each is other for other in held)
    ]
    for thing in in_reach:
        found += [PartIsOpen(part=each) for each in casting.room.before.of(thing=thing)]
    for each in results:
        if each.slot == "location" and isinstance(each.value, SpotOn):
            clear = SlotValue(slot="clear", owner=each.value, value=True)
            found = [*Clear().needs(state=clear, casting=casting), *found]
        elif each.slot == "location" and isinstance(each.value, HasRootBody):
            shut_away = casting.room.before.of_place(furniture=each.value)
            found += [PartIsOpen(part=part) for part in shut_away]
        elif each.slot == "open" and isinstance(each.owner, HasMovableJoint):
            found.append(HandIsFree(hand=casting.hand, things=casting.room.things))
            before = casting.room.before
            if each.value:
                in_front = before.that_cover(part=each.owner)
                found += [PartIsOpen(part=part) for part in in_front]
            else:
                further_in = before.covered_by(part=each.owner)
                found += [PartIsShut(part=part) for part in further_in]
    return found
