"""
What the robot could do about something that is not so: every action of the frames that
changes it, with whatever is here in its roles.

No action, thing or order is named in here. What an action is for is what its frame says
that it changes, and what can play a role is what its frame says of the role.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from itertools import product

from coraplex.querying.predicates import GripperHolds
from kr_systems import Standing
from krrood.entity_query_language.factories import entity, variable
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.asking.known import KnownAction, KnownRole
from kr_systems.knowledge_systems.frames.frame_classes.expressions import SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.generated import Goal
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    IsGraspable,
)
from typing_extensions import Any
from kr_systems.world.world_agent import DoorsOf

from kr_systems.planner.plans.frame_actions import FrameAction, name_of
from kr_systems.planner.goals.meanings import Casting, meaning_of, physical_needs
from kr_systems.planner.goals.needs import (
    HandIsFree,
    IsHeld,
    IsHeldByAny,
    IsNotSo,
    Need,
    SlotValue,
    SpotOn,
    symbolic,
)
from kr_systems.planner.goals.needs_from_frames import NeedsFromFrames, RoleState, WhatItDoes
from kr_systems.planner.plans.surroundings import Surroundings


@dataclass(kw_only=True, eq=False)
class SomethingServes(Need):
    """
    Something is here that can play a role in an action, such as something to cut with.
    """

    role: KnownRole
    """
    The role.
    """

    def condition(self) -> bool:
        """
        It was looked for, and is not here.
        """
        return False

    def is_met(self, *, state: State) -> bool:
        return False

    def __str__(self) -> str:
        """
        :return: The need in words.
        """
        usual = self.role.usual or next(iter(self.role.fits), None)
        example = "" if usual is None else f", such as {usual}"
        return f"there is a {self.role.name} for {self.role.of.name}{example}"


@dataclass(kw_only=True)
class Repertoire:
    """
    Finds the actions that would bring something about.
    """

    room: Surroundings
    """
    What there is.
    """

    from_frames: NeedsFromFrames
    """
    What the frames say of actions.
    """

    asides: tuple[SpotOn | HasRootBody, ...] = ()
    """
    Where a thing can be put that is only in the way.
    """

    places: tuple[SpotOn, ...] = ()
    """
    The spots that the plan is about.
    """

    is_ruled_out: Callable[[FrameAction], bool] = field(default=lambda action: False)
    """
    Says of an action that it is not to be tried, such as after it has failed.
    """

    goes_without: Callable[[KnownAction, str], bool] = field(
        default=lambda frame, role: False
    )
    """
    Says whether the robot carries an action out without anything in a role.
    """

    with_hypotheses: bool = True
    """
    Whether what only a language model says that an action needs is seen to as well.
    """

    most_fillers: int = 3
    """
    How many things are tried for a role that several would suit.
    """

    lacking: dict[str, Need] = field(default_factory=dict, init=False)
    """
    What nothing here can play the role of, by its words.
    """

    _made: dict[tuple[Any, ...], FrameAction] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The actions that were made so far, so that the same one is the same object.
    """

    def without_hypotheses(self) -> Repertoire:
        """
        :return: The same without what only a language model says that an action needs.
        """
        return replace(self, with_hypotheses=False)

    @property
    def has_hypotheses(self) -> bool:
        """
        Whether anything that was found so far needs something only as a model says.
        """
        return any(
            need.is_hypothesis for made in self._made.values() for need in made.needed
        )

    def as_said(self, *, action: FrameAction) -> FrameAction:
        """
        :return: The same action with everything that it is said to need.
        """
        return self._made.get(action.key, action)

    # %% what is asked

    def bringing_about(self, *, need: Need, state: State) -> list[FrameAction]:
        """
        :param state: What is expected of the world.
        :return: The actions after which it could be so, those first of which the frames
            say most precisely that they suit.
        """
        wanted = self._wanted(need=need)
        found = []
        for each in wanted:
            found += self._changing(wanted=each, need=need, state=state)
        if not found and wanted and self._ask(wanted=wanted[0]):
            return self.bringing_about(need=need, state=state)
        ranked = sorted(found, key=lambda each: each[0])
        hands = {id(hand): number for number, hand in enumerate(self.room.hands)}
        ranked.sort(key=lambda each: hands[id(each[1].hand)])
        return self._that_differ(
            actions=[each for _, each in ranked if not self.is_ruled_out(each)]
        )

    @staticmethod
    def _that_differ(*, actions: list[FrameAction]) -> list[FrameAction]:
        """
        :return: The actions without those that need and change the same as one before
            them, such as when the frames know two words for it.
        """
        kept = {}
        for each in actions:
            needed = frozenset(str(need) for need in each.needed)
            results = each.deed[0]
            kept.setdefault((id(each.hand), results, needed), each)
        return list(kept.values())

    def _wanted(self, *, need: Need) -> list[SlotValue]:
        """
        :return: The slots of which one has to change for it.
        """
        about = need.about
        if isinstance(need, IsNotSo) and about is None:
            about = need.opposite.about
            if about is None or about.slot != "location":
                return []
            away = [SlotValue(slot="held", owner=about.owner, value=True)]
            elsewhere = [
                SlotValue(slot="location", owner=about.owner, value=each)
                for each in self.asides
            ]
            return [*elsewhere, *away]
        return [] if about is None else [about]

    # %% from a slot to actions

    def _changing(
        self, *, wanted: SlotValue, need: Need, state: State
    ) -> list[tuple[tuple[int, int], FrameAction]]:
        """
        :return: The actions that change a slot to what is wanted, each with a number
            that is lower the more its frame says of the things in it.
        """
        found = []
        for action in self.from_frames.by_slot.get(wanted.slot, []):
            if action.said_by is not None and not self._is_plausible(action=action):
                continue
            for change in action.changes:
                given = self._given(action=action, change=change, wanted=wanted)
                if given is None:
                    continue
                for hand in self._hands_for(need=need):
                    for casting in self._castings(
                        action=action, given=given, hand=hand, state=state
                    ):
                        made = self._make(action=action, casting=casting)
                        found.append((self._rank(action=action, made=made), made))
        return found

    @staticmethod
    def _is_plausible(*, action: WhatItDoes) -> bool:
        """
        :return: Whether a language model said enough of an action to plan with it.
        """
        return bool(action.changes)

    def _given(
        self, *, action: WhatItDoes, change: RoleState, wanted: SlotValue
    ) -> dict[str, Any] | None:
        """
        :return: Who plays the roles that the change is about, or None if it is another
            change than the one wanted.
        """
        if change.slot != wanted.slot:
            return None
        given = {}
        if isinstance(wanted.owner, EndEffector):
            if change.role != "robot":
                return None
        else:
            owner = self._stands_for(action=action, role=change.role)
            if not self._suits(action=action, role=owner, filler=wanted.owner):
                return None
            given[owner] = wanted.owner
        if isinstance(change.value, SlotOf):
            role = change.value.role
            if change.value.slot or isinstance(wanted.value, bool):
                return None
            if not self._suits(action=action, role=role, filler=wanted.value):
                return None
            return given | {role: wanted.value}
        return given if change.value is wanted.value else None

    @staticmethod
    def _stands_for(*, action: WhatItDoes, role: str) -> str:
        """
        The digital twin has no objects for substances, so what is said of one is said
        of the vessel that it is in.

        :return: The role that stands for a role in the digital twin.
        """
        roles = {each.name: each for each in action.frame.roles}
        if role not in roles or not _is_a(role=roles[role], kind="Substance"):
            return role
        vessels = [
            each.name for each in roles.values() if _is_a(role=each, kind="Vessel")
        ]
        return vessels[0] if len(vessels) == 1 else role

    def _hands_for(self, *, need: Need) -> tuple[EndEffector, ...]:
        """
        :return: The hands that can do something about it.
        """
        while isinstance(need, IsNotSo):
            need = need.opposite
        if isinstance(need, (IsHeld, HandIsFree)):
            return (need.hand,)
        return need.hands if isinstance(need, IsHeldByAny) else self.room.hands

    # %% who plays the other roles

    def _castings(
        self,
        *,
        action: WhatItDoes,
        given: dict[str, Any],
        hand: EndEffector,
        state: State,
    ) -> Iterator[Casting]:
        """
        :param given: Who plays some of the roles already.
        :return: Every way to fill the other roles with what is here.
        """
        held_roles = [
            each.role
            for each in action.needs
            if each.slot == "held" and each.value is True
        ]
        empties_hand = any(
            each.slot == "hand_empty" and each.value is True for each in action.changes
        )
        choices: dict[str, list[Any]] = {}
        for role in action.frame.roles:
            if role.name == "robot" or role.name in given or role.part_of:
                continue
            if role.name in held_roles and empties_hand and not given:
                fillers = self._held_by(hand=hand, state=state)
            else:
                fillers = self._fillers(action=action, role=role, given=given)
            if fillers is None or (
                not fillers and self._is_only_usual(action=action, role=role)
            ):
                continue
            choices[role.name] = [
                each
                for each in fillers
                if not any(each is other for other in given.values())
            ]
        if empties_hand and not given and not held_roles:
            return
        for chosen in product(*choices.values()):
            fillers = given | dict(zip(choices, chosen))
            if len({id(each) for each in fillers.values()}) < len(fillers):
                continue
            in_hand = next(
                (fillers[each] for each in held_roles if each in fillers), None
            )
            yield Casting(
                hand=hand,
                fillers=fillers,
                in_hand=in_hand,
                room=self.room,
                places=self.places,
            )

    def _held_by(self, *, hand: EndEffector, state: State) -> list[IsGraspable]:
        """
        :return: What is expected to be in a hand.
        """
        thing = variable(IsGraspable, domain=self.room.things)
        holds = GripperHolds(end_effector=symbolic(hand), body=thing.root)
        return entity(thing).where(holds).tolist(state=state)

    def _fillers(
        self, *, action: WhatItDoes, role: KnownRole, given: dict[str, Any]
    ) -> list[Any] | None:
        """
        :return: What can play a role, what is best first, or None if the role is for
            something that the digital twin has no objects for, such as a substance.
        """
        around = self._where_something_is(action=action, role=role, given=given)
        if around is not None:
            return [
                each
                for each in around
                if self._suits(action=action, role=role.name, filler=each)
            ]
        kind = role.kind.name if role.kind is not None else "Item"
        lineage = role.kind.lineage if role.kind is not None else ("Item",)
        if "Item" not in lineage and "Surface" not in lineage:
            return None
        is_about_items = "Item" in lineage
        if not role.families and not role.state:
            return [] if is_about_items else self._free_surfaces(kind=kind)
        candidates = self.room.things if is_about_items else self.room.surfaces
        suitable = [
            each
            for each in candidates
            if self._suits(action=action, role=role.name, filler=each)
        ]
        if not suitable and not self._is_only_usual(action=action, role=role):
            missing = SomethingServes(role=role, found_in=action.frame.name)
            self.lacking[str(missing)] = missing
        usual = role.usual.name if role.usual is not None else kind
        suitable.sort(
            key=lambda each: (
                usual not in self.room.kinds_of(filler=each),
                len(self.room.before.of(thing=each)),
            )
        )
        return suitable[: self.most_fillers]

    def _is_only_usual(self, *, action: WhatItDoes, role: KnownRole) -> bool:
        """
        :return: Whether a role is just how it is usually done: the action neither needs
            nor changes anything about it, and the robot does it without.
        """
        said = [*action.needs, *action.changes]
        mentioned = {each.role for each in said} | {
            each.value.role for each in said if isinstance(each.value, SlotOf)
        }
        return role.name not in mentioned and self.goes_without(action.frame, role.name)

    def _free_surfaces(self, *, kind: str) -> list[Any]:
        """
        :return: Where something can go if the frame does not say where: to one side.
        """
        return [
            each for each in self.asides if kind in self.room.kinds_of(filler=each)
        ][: self.most_fillers]

    def _where_something_is(
        self, *, action: WhatItDoes, role: KnownRole, given: dict[str, Any]
    ) -> list[HasRootBody] | None:
        """
        :return: If a role is for where something else is, as in ``target.location ==
            origin``, the furniture that this is on or in. Otherwise None.
        """
        for each in action.needs:
            if each.slot != "location" or each.role not in given:
                continue
            value = each.value
            if isinstance(value, SlotOf) and not value.slot and value.role == role.name:
                return self.room.furniture_around(thing=given[each.role])
        return None

    def _suits(self, *, action: WhatItDoes, role: str, filler: Any) -> bool:
        """
        :return: Whether something can play a role, by its kind and by what people use
            for it.
        """
        known = next((each for each in action.frame.roles if each.name == role), None)
        if known is None:
            return False
        kinds = self.room.kinds_of(filler=filler)
        if known.kind is not None and known.kind.name not in kinds:
            return False
        if known.state and self.room.is_thing(filler):
            return self.room.can_be(filler=filler, state=known.state)
        return not known.families or any(each in kinds for each in known.families)

    # %% from roles to an action

    def _make(self, *, action: WhatItDoes, casting: Casting) -> FrameAction:
        """
        :return: The action with what it needs and changes in the digital twin.
        """
        key = (
            action.frame.name,
            id(casting.hand),
            *sorted(
                (name, id(each.spot if isinstance(each, SpotOn) else each))
                for name, each in casting.fillers.items()
            ),
        )
        if key in self._made:
            return self._made[key]
        needed, unchecked = [], list(action.other_needs)
        slots = []
        for each in action.needs:
            found = self._translated(action=action, state=each, casting=casting)
            if found is None or not all(need.can_be_checked for need in found[1]):
                unchecked.append(each.condition)
            if found is not None:
                slots.append(found[0])
                needed += found[1]
        results = tuple(
            slot
            for each in action.changes
            if (slot := self._slot_value(action=action, state=each, casting=casting)) is not None
        )
        needed += physical_needs(results=results, needed=slots, casting=casting)
        changes = [
            fact
            for each in results
            for fact in meaning_of(slot=each.slot).changes(state=each, casting=casting)
        ]
        made = FrameAction(
            frame=action.frame,
            hand=casting.hand,
            fillers=casting.fillers,
            needed=self._each_once(needs=needed),
            results=results,
            changes=tuple(changes),
            shown=tuple(
                need
                for each in results
                for need in meaning_of(slot=each.slot).shown(
                    state=each, casting=casting
                )
            ),
            not_checked=tuple(unchecked),
            said_by=action.said_by,
        )
        self._made[key] = made
        return made

    def _translated(
        self, *, action: WhatItDoes, state: RoleState, casting: Casting
    ) -> tuple[SlotValue, list[Need]] | None:
        """
        :return: What a condition of a frame means for the things of an action, or None
            if it means nothing in the digital twin.
        """
        slot = self._slot_value(action=action, state=state, casting=casting)
        if slot is None:
            return None
        needs = meaning_of(slot=slot.slot).needs(state=slot, casting=casting)
        for name, value in self.from_frames.basis_of(
            action=action, state=state
        ).items():
            for each in needs:
                setattr(each, name, value)
        return slot, needs

    def _slot_value(
        self, *, action: WhatItDoes, state: RoleState, casting: Casting
    ) -> SlotValue | None:
        """
        :return: What a frame says of a role, said of what plays it.

            None if nothing plays it, or if it is about something of another thing.
        """
        owner = casting.hand
        if state.role != "robot":
            role = self._stands_for(action=action, role=state.role)
            owner = casting.fillers.get(role)
        value = state.value
        if isinstance(value, SlotOf):
            value = None if value.slot else casting.fillers.get(value.role)
        if owner is None or value is None:
            return None
        return SlotValue(slot=state.slot, owner=owner, value=value)

    def _each_once(self, *, needs: list[Need]) -> tuple[Need, ...]:
        """
        :return: The needs that count, each once, and as the frame has it if that says
            it too. What is known in any case is no hypothesis, even if a model says it.
        """
        kept: list[Need] = []
        for need in needs:
            if need.standing is Standing.DISAGREED:
                continue
            if need.is_hypothesis and not self.with_hypotheses:
                continue
            same = [n for n, each in enumerate(kept) if need.is_same_as(each)]
            if not same:
                kept.append(need)
            elif kept[same[0]].is_hypothesis and not need.is_hypothesis:
                kept[same[0]] = need
        return tuple(kept)

    def _rank(self, *, action: WhatItDoes, made: FrameAction) -> tuple[int, int]:
        """
        :return: A number that is lower the more roles the frame has that are meant for
            just such things, and then the more the action is said to need.
        """
        precise = sum(
            bool(role.families or role.state)
            for role in action.frame.roles
            if role.name in made.fillers
        )
        return -precise, -len(action.needs)

    # %% asking a language model

    def _ask(self, *, wanted: SlotValue) -> bool:
        """
        :return: Whether a language model has described an action that changes a slot,
            since the frames know none for such a thing.
        """
        owner = wanted.owner
        if not isinstance(owner, HasRootBody):
            return False
        for action in self.from_frames.by_slot.get(wanted.slot, []):
            for change in action.changes:
                if self._given(action=action, change=change, wanted=wanted) is not None:
                    return False
        general = "Item" if self.room.is_thing(owner) else "Surface"
        value = wanted.value if isinstance(wanted.value, bool) else "destination"
        return self.from_frames.describe_way_to(
            goal=Goal(kind=general, slot=wanted.slot, value=value),
            instruction=self._situation(owner=owner, wanted=wanted),
        )

    def _situation(self, *, owner: HasRootBody, wanted: SlotValue) -> str:
        """
        :return: What is to be done, in words, with what the digital twin says of where
            the thing is.
        """
        name = type(owner).__name__
        words = wanted.slot.replace("_", " ")
        value = wanted.value
        end = words if value is True else f"not {words}"
        if not isinstance(value, bool):
            end = f"at the {name_of(value)}"
        told = f"See to it that a {name} is {end}."
        if self.room.is_thing(owner):
            for each in self.room.furniture_around(thing=owner)[-1:]:
                told += f" It is in or on a {type(each).__name__}"
                told += ", which has a door." if DoorsOf(furniture=each)() else "."
        elif isinstance(owner, HasMovableJoint):
            told += " It is a part of a piece of furniture that can be moved."
        return told


def _is_a(*, role: KnownRole, kind: str) -> bool:
    """
    :return: Whether a role is for something of a kind.
    """
    return role.kind is not None and kind in role.kind.lineage
