"""
The planner: one aim after the other, until nothing that can be reached is missing.

It works on what it expects of the world, and moves nothing. It knows no action, no
thing and no goal by name: what can be done comes from the frames, and what is wanted
is a condition (:mod:`kr_systems.planner.goals.aims`).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

from krrood.entity_query_language.factories import entity, variable
from krrood.planning.state import State
from krrood.symbol_graph.symbol_graph import Symbol
from kr_systems.knowledge_systems.frames.asking.known import KnownAction, KnownCondition
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    IsGraspable,
)
from typing_extensions import Any

from kr_systems.planner.goals.aims import GoalInWorld, Option
from kr_systems.planner.plans.backwards import BackwardSearch, Way
from kr_systems.planner.plans.frame_actions import FrameAction, name_of
from kr_systems.planner.goals.needs import IsInSpot, IsOn, Need, PartIsShut, SpotIsFree, SpotOn
from kr_systems.planner.goals.needs_from_frames import NeedsFromFrames
from kr_systems.planner.plans.repertoire import Repertoire
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.plans.surroundings import Surroundings

# %% what the robot is sent to do


@dataclass(frozen=True, kw_only=True)
class Bring:
    """
    Brings a thing somewhere, wherever it is now.

    A robot takes it and puts it down in one go, so that it knows how to hold it.
    """

    take: FrameAction | None
    """
    How it is taken.

    None if it is in a hand already.
    """

    put_down: FrameAction
    """
    How it is put down.
    """

    @property
    def thing(self) -> IsGraspable:
        """
        The thing.
        """
        return self.put_down.released

    @property
    def destination(self) -> SpotOn | HasRootBody:
        """
        Where it goes.
        """
        return self.put_down.destination

    @property
    def spot(self) -> NamedSpot | HasRootBody:
        """
        The spot where it goes, or what it is put on if no spot is named.
        """
        return spot_of(place=self.destination)

    @property
    def carrier(self) -> HasRootBody:
        """
        What it is put on.
        """
        place = self.destination
        return place.carrier if isinstance(place, SpotOn) else place

    def __str__(self) -> str:
        """
        :return: What is brought where, in words.
        """
        return f"bring {name_of(self.thing)} to {name_of(self.destination)}"


def hand_actions(*, action: Bring | FrameAction) -> tuple[FrameAction, ...]:
    """
    :return: What a hand does for something, one after the other.
    """
    if not isinstance(action, Bring):
        return (action,)
    parts = (action.take, action.put_down)
    return tuple(each for each in parts if each is not None)


def spot_of(*, place: SpotOn | HasRootBody) -> NamedSpot | HasRootBody:
    """
    :return: What tells one place from another.
    """
    return place.spot if isinstance(place, SpotOn) else place


# %% plans


@dataclass(kw_only=True, eq=False)
class PlannedStep(Symbol):
    """
    One step of a plan, and what it is good for.
    """

    action: Bring | FrameAction
    """
    What is done.
    """

    fulfils: Any | None = None
    """
    What is in its place afterwards.

    None if the step only makes room.
    """

    makes_room_for: Any | None = None
    """
    What needs the place that the thing is taken from.

    None if the thing is brought because it is wanted itself.
    """

    provides: Need | None = None
    """
    What the step is for: what is so afterwards, was not before, and is needed.

    It also tells who said that it is needed. None if the step tidies up.
    """

    needed_by: FrameAction | None = None
    """
    The action that needs it.

    None if the step does what is wanted itself.
    """

    went_without: tuple[Need, ...] = ()
    """
    What a language model said that the step needs, and is not seen to, since then there
    would be no way at all.
    """

    @property
    def hand_actions(self) -> tuple[FrameAction, ...]:
        """
        What a hand does in this step, one after the other.
        """
        return hand_actions(action=self.action)

    def __str__(self) -> str:
        """
        :return: The step in words.
        """
        if self.makes_room_for is not None:
            return f"{self.action}, to make room for {self.makes_room_for}"
        if self.needed_by is not None:
            return f"{self.action}, to {self.needed_by}"
        return str(self.action)


@dataclass(kw_only=True, eq=False)
class Plan(Symbol):
    """
    How a goal is reached, as far as it can be.
    """

    steps: tuple[PlannedStep, ...]
    """
    What is done, in this order.
    """

    not_available: tuple[Any, ...]
    """
    What is missing and stays missing, since nothing that is known and here brings it
    about.
    """

    not_known_here: tuple[Any, ...]
    """
    What belongs to the goal and cannot be checked.
    """

    not_met: tuple[Need, ...] = ()
    """
    What would be needed for something that stays missing, and nothing brings about.
    """

    not_checked: tuple[KnownCondition, ...] = ()
    """
    What the frames say that the steps need as well, and the digital twin cannot tell.
    """

    missing_before: tuple[frozenset[str], ...] = ()
    """
    What is missing of the goal before each step, in words, and after the last one, if
    everything goes as expected.
    """

    def goes_on_with(
        self, *, number: int, step: PlannedStep | None, missing: frozenset[str]
    ) -> bool:
        """
        :param number: How many of the steps were done.
        :param step: What would be planned next now, or None for nothing.
        :param missing: What is missing now, in words.
        :return: Whether everything went as the plan expects.
        """
        if number >= len(self.missing_before) or missing != self.missing_before[number]:
            return False
        if number == len(self.steps):
            return step is None
        return step is not None and str(step) == str(self.steps[number])

    @property
    def reaches_goal(self) -> bool:
        """
        Whether nothing that can be checked is missing after the last step.
        """
        return not self.not_available


@dataclass(frozen=True, kw_only=True)
class Attempt:
    """
    A thing and a place that a robot tried to bring it to.
    """

    thing: IsGraspable
    """
    The thing.
    """

    spot: NamedSpot | HasRootBody
    """
    The spot, or what it was to stand on.
    """


@dataclass(frozen=True, kw_only=True)
class FailedDeed:
    """
    Anything else that a robot could not do, such as opening a certain door.
    """

    deed: tuple[Hashable, ...]
    """
    What was tried, whichever hand did it.
    """


@dataclass(frozen=True, kw_only=True)
class NoSkill:
    """
    Something that a robot has no skill for the way that one frame describes it. Another
    frame may describe a way that it can do.
    """

    frame: str
    """
    The name of the action of the frames.
    """

    deed: tuple[Hashable, ...]
    """
    What was to be done, whichever hand does it.
    """


@dataclass(kw_only=True)
class Planner:
    """
    Plans what brings about each thing that a goal asks for and that is not so, and what
    is needed for that first, such as an open door.
    """

    comparison: GoalInWorld
    """
    The goal, and what of it is so.
    """

    tried: list[Attempt | FailedDeed | NoSkill] = field(default_factory=list)
    """
    What has been tried before, and is not planned again.
    """

    opened: list[HasMovableJoint] = field(default_factory=list)
    """
    What the robot has opened so far, and shuts in the end.
    """

    once_reached: set[str] = field(default_factory=set)
    """
    The aims that were reached at some time, in words.

    If one of them is not so any more, a step for another aim has undone it, so it is
    seen to after the others.
    """

    from_frames: NeedsFromFrames | None = None
    """
    Knows what the frames say of actions.

    By default these are the frames that the goal is read from.
    """

    before: PartsBefore | None = None
    """
    Knows which doors and drawers are in front of things.
    """

    goes_without: Callable[[KnownAction, str], bool] = field(
        default=lambda frame, role: False
    )
    """
    Says whether the robot carries an action out without anything in a role.
    """

    cannot_be_met: dict[str, Need] = field(default_factory=dict, init=False)
    """
    What was needed and nothing brings about, by its words.
    """

    room: Surroundings = field(init=False)
    """
    What there is.
    """

    repertoire: Repertoire = field(init=False)
    """
    What can be done with it.
    """

    def __post_init__(self) -> None:
        goal = self.comparison
        if self.from_frames is None:
            self.from_frames = NeedsFromFrames(frames=goal.frames)
        if self.before is None:
            self.before = PartsBefore(world=goal.world)
        self.room = Surroundings(
            world=goal.world, frames=self.from_frames.frames, before=self.before
        )
        self.repertoire = Repertoire(
            room=self.room,
            from_frames=self.from_frames,
            asides=goal.asides(room=self.room),
            places=goal.places,
            is_ruled_out=self._is_ruled_out,
            goes_without=self.goes_without,
        )

    def plan(self, *, state: State | None = None) -> Plan:
        """
        :param state: What is known of the world and cannot be seen in it, if anything.
        :return: All steps from the world as it is now.
        """
        state, steps, opened = state or State(), [], [*self.opened]
        seen, missing_before = set(), [self.words_of_missing(state=state)]
        while (step := self.next_step(state=state, opened=opened)) is not None:
            moment = self.moment(step=step, state=state)
            if moment in seen:
                break
            seen.add(moment)
            for action in step.hand_actions:
                state = state.apply_action(action=action)
                if action.opened is not None:
                    opened.append(action.opened)
            steps.append(step)
            missing_before.append(self.words_of_missing(state=state))
        missing = self.comparison.missing(state=state)
        return Plan(
            steps=tuple(steps),
            not_available=tuple(missing),
            not_known_here=self.comparison.not_known_here,
            not_met=tuple(self.cannot_be_met.values()) if missing else (),
            not_checked=self._not_checked(steps=steps),
            missing_before=tuple(missing_before),
        )

    def words_of_missing(self, *, state: State) -> frozenset[str]:
        """
        :return: What is missing of the goal, in words.
        """
        return frozenset(str(each) for each in self.comparison.missing(state=state))

    def moment(self, *, step: PlannedStep, state: State) -> tuple[Hashable, ...]:
        """
        Two aims can undo each other, and then the same step would be planned again and
        again.

        :return: What a step and all that is missing before it have in common with the
            same step at another time.
        """
        missing = self.words_of_missing(state=state)
        return (*(each.deed for each in step.hand_actions), missing)

    def next_step(
        self, *, state: State, opened: list[HasMovableJoint] | None = None
    ) -> PlannedStep | None:
        """
        :param state: What is expected of the world.

            Empty for the world as it is now.
        :param opened: What was opened until then, if it is more than now.
        :return: The first step towards something missing that can be reached, or a step
            that makes room if all their places are taken. If nothing more can be
            reached, what was opened is shut.

            None if nothing more can be done.
        """
        self.cannot_be_met.clear()
        blocked = []
        for aim in self._missing(state=state):
            options = [
                each
                for each in self.comparison.options(
                    aim=aim, state=state, room=self.room
                )
                if not self._was_tried(option=each, state=state)
            ]
            if not options:
                continue
            if self._is_taken(option=options[0], state=state):
                blocked.append((aim, options[0]))
                continue
            for option in options:
                step = self._step_towards(needs=option.needs, state=state)
                if step is not None:
                    if self._reaches(step=step, option=option):
                        step.fulfils = aim
                    return step
        making_room = (
            self._step_that_makes_room(aim=aim, option=option, state=state)
            for aim, option in blocked
        )
        room = next((step for step in making_room if step is not None), None)
        return room or self._step_that_shuts(
            state=state, opened=self.opened if opened is None else opened
        )

    def _missing(self, *, state: State) -> list[Any]:
        """
        :return: The aims that are not reached, those last that were reached before.
        """
        missing = self.comparison.missing(state=state)
        words = {str(each) for each in missing}
        self.once_reached |= {str(each) for each in self.comparison.aims} - words
        return sorted(missing, key=lambda each: str(each) in self.once_reached)

    def _not_checked(self, *, steps: list[PlannedStep]) -> tuple[KnownCondition, ...]:
        """
        :return: What the steps need as well and cannot be checked, each once.
        """
        found = {
            (condition.of.name, condition.words): condition
            for step in steps
            for action in step.hand_actions
            for condition in action.not_checked
        }
        return tuple(found.values())

    # %% what was tried before

    def _is_ruled_out(self, action: FrameAction) -> bool:
        """
        :return: Whether an action has been tried before.
        """
        if FailedDeed(deed=action.deed) in self.tried:
            return True
        if NoSkill(frame=action.frame.name, deed=action.deed) in self.tried:
            return True
        if action.released is None or action.destination is None:
            return False
        attempt = Attempt(thing=action.released, spot=spot_of(place=action.destination))
        return attempt in self.tried

    def _was_tried(self, *, option: Option, state: State) -> bool:
        """
        :return: Whether a thing has been brought where an option wants it before.
        """
        return any(
            Attempt(thing=each.thing, spot=spot_of(place=each.about.value))
            in self.tried
            for each in option.needs
            if isinstance(each, IsOn) and not each.is_met(state=state)
        )

    # %% single steps

    @staticmethod
    def _reaches(*, step: PlannedStep, option: Option) -> bool:
        """
        :return: Whether a step does what is wanted itself, and does not only prepare it.
        """
        return any(step.provides is each for each in option.needs)

    def _step_towards(
        self, *, needs: tuple[Need, ...], state: State
    ) -> PlannedStep | None:
        """
        What only a language model said is left aside if there is no way with it.

        :return: The first step of the shortest way to something.

            None if there is no way.
        """
        search = BackwardSearch(repertoire=self.repertoire)
        way = search.way_to(needs=needs, state=state)
        if way is None and self.repertoire.has_hypotheses:
            search = BackwardSearch(repertoire=self.repertoire.without_hypotheses())
            way = search.way_to(needs=needs, state=state)
        if way is None or not way.steps:
            self.cannot_be_met |= {str(each): each for each in search.cannot_be_met}
            return None
        step = self._as_step(way=way)
        step.went_without = self._goes_without(step=step, state=state)
        return step

    def _goes_without(self, *, step: PlannedStep, state: State) -> tuple[Need, ...]:
        """
        :return: What a step does not have although a language model said that it needs
            it.
        """
        found = []
        for action in step.hand_actions:
            found += [
                each
                for each in self.repertoire.as_said(action=action).needs()
                if each.is_hypothesis and not each.is_met(state=state)
            ]
            state = state.apply_action(action=action)
        return tuple(found)

    @staticmethod
    def _as_step(*, way: Way) -> PlannedStep:
        """
        :return: The first step of a way, where taking a thing and putting it down right
            afterwards are one.
        """
        first, *others = way.steps
        action = first.action
        if action.released is not None and action.destination is not None:
            action = Bring(take=None, put_down=action)
        elif action.taken is not None and others:
            second = others[0].action
            if second.released is action.taken and second.destination is not None:
                first = others[0]
                action = Bring(take=action, put_down=second)
        return PlannedStep(
            action=action, provides=first.provides, needed_by=first.needed_by
        )

    def _step_that_shuts(
        self, *, state: State, opened: list[HasMovableJoint]
    ) -> PlannedStep | None:
        """
        :return: The first step on the way to something being shut that was opened.

            None if all of it is shut, or cannot be.
        """
        for part in dict.fromkeys(opened):
            need = PartIsShut(part=part)
            if need.is_met(state=state) or self._has_to_be_open(part=part, state=state):
                continue
            step = self._step_towards(needs=(need,), state=state)
            if step is not None:
                return step
        return None

    def _has_to_be_open(self, *, part: HasMovableJoint, state: State) -> bool:
        """
        :return: Whether something that is wanted would not be so any more if a door or
            a drawer were shut.
        """
        shut = state.add_facts(*PartIsShut(part=part).facts())
        return len(self.comparison.missing(state=shut)) > len(
            self.comparison.missing(state=state)
        )

    # %% making room

    def _is_free(self, *, need: IsInSpot) -> SpotIsFree:
        """
        :return: That nothing else is where a thing has to be.
        """
        others = tuple(each for each in self.room.things if each is not need.thing)
        return SpotIsFree(spot=need.spot, carrier=need.carrier, others=others)

    def _is_taken(self, *, option: Option, state: State) -> bool:
        """
        :return: Whether something else stands where one thing is wanted.
        """
        return any(
            not self._is_free(need=each).is_met(state=state)
            for each in option.needs
            if isinstance(each, IsInSpot) and not each.has_room_for_several
        )

    def _step_that_makes_room(
        self, *, aim: Any, option: Option, state: State
    ) -> PlannedStep | None:
        """
        :return: The first step on the way of the first thing in the way to one side.

            None if that has been tried before.
        """
        thing = variable(IsGraspable, domain=self.room.things)
        in_the_way = [
            found
            for each in option.needs
            if isinstance(each, IsInSpot) and not each.has_room_for_several
            for found in entity(thing)
            .where(
                SpotIsFree.is_in_the_way(
                    thing=thing, spot=each.spot, carrier=each.carrier
                )
            )
            .tolist(state=state)
        ]
        for each in in_the_way:
            for aside in self.repertoire.asides:
                if Attempt(thing=each, spot=spot_of(place=aside)) in self.tried:
                    continue
                need = self._need_to_be_at(thing=each, place=aside)
                step = self._step_towards(needs=(need,), state=state)
                if step is not None:
                    step.makes_room_for = aim
                return step
        return None

    @staticmethod
    def _need_to_be_at(*, thing: IsGraspable, place: SpotOn | HasRootBody) -> IsOn:
        """
        :return: That a thing is in a place.
        """
        if isinstance(place, SpotOn):
            return IsInSpot(
                thing=thing,
                spot=place.spot,
                carrier=place.carrier,
                has_room_for_several=place.has_room_for_several,
            )
        return IsOn(thing=thing, carrier=place)
