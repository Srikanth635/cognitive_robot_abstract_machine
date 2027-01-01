"""
Compares the predicted events of an action with those that really happened.  The papers have it in two parts: whether an event came when it was
predicted, and what was sensed at it.  From the events follows which conditions hold, and so which phase can start.
"""

from __future__ import annotations

import typing
from collections.abc import Callable, Collection, Iterable, Mapping

from kr_systems.knowledge_systems.sensorimotor.events import (
    Cast,
    Correction,
    FlowBegins,
    FlowEnds,
    GoalStateReached,
    LettingGo,
    LiftOff,
    Observation,
    SensorimotorEvent,
    SurfaceContact,
    Surprise,
)
from kr_systems.knowledge_systems.sensorimotor.phases import Action, Condition, Phase
from kr_systems.knowledge_systems.sensorimotor.words import FLANAGAN_2006, OURS, Outcome, Relation, Role

NOTICED = 0.1
"""From which part of the predicted value on a difference counts.  Ours."""

SPILL = Correction(
    outcome=Outcome.UNWANTED,
    means="it runs beside what it is poured into",
    response="tilt it back, and bring it over the opening",
    updates="position",
    source=OURS,
)
"""For contents that reach something else."""

INTERRUPTED = Correction(
    outcome=Outcome.UNWANTED,
    means="it stopped running in between, so it may have missed the opening",
    response="keep the edge that it runs over above the opening while tilting",
    updates="position",
    source=OURS,
)
"""For contents that stop running and begin again."""


def compare(
    action: Action,
    observed: Iterable[Observation] | None,
    *,
    is_over: bool = False,
    expected_between: Mapping[str, tuple[float, float]] | None = None,
    now: float | None = None,
    watched: Collection[typing.Any] | None = None,
    is_simulation: bool = True,
) -> Action:
    """
    Notes at each event of the action what became of it.  It can be called again and again while the action goes on, with everything that was
    observed so far.

    :param observed: what was seen.  None if nobody looked, which is not the same as having seen nothing.
    :param is_over: whether nothing more will come, so that what has not happened is missing.
    :param expected_between: from when to when each event is predicted, by the phase that it ends, by the same clock as the observations, in place
        of what follows from the movements (:attr:`SensorimotorEvent.predicted`).  Without either nothing is too early or too late.
    :param now: the time by that clock, so that something can be missing before the action is over.
    :param watched: the things that somebody looked at.  Nothing is missing that is about others only.  Without it everything was looked at.
    :param is_simulation: whether nothing real was looked at.  Whoever follows a real robot has to say so.
    """
    _note_who_looked(action, is_simulation)
    watched = () if observed is None else watched
    seen, windows, cast = sorted(observed or (), key=lambda each: each.at), expected_between or {}, Cast(things=dict(action.things))
    left, latest = list(seen), float("-inf")
    for event in action.events:
        event.observed, event.outcome, event.surprises = None, Outcome.NOT_YET, []
        fitting = [each for each in left if event.matches(each, cast=cast)]
        if isinstance(event, FlowEnds):
            fitting = fitting[-1:]  # it can stop in between, and is only over when it does not begin again
        if isinstance(event, SurfaceContact):
            fitting = _that_lasted(fitting, seen)
        found = next((each for each in fitting if each.at >= latest), fitting[0] if fitting else None)
        if found is not None:
            event.observed = found
            if not isinstance(event, GoalStateReached):
                cast.note(event=event, seen=found)
            left.remove(found)
            latest = max(latest, found.at)
            event.surprises = _surprises(event)
    for number, event in enumerate(action.events):
        event.outcome = _outcome(event, action.events[:number], action.events[number + 1 :], is_over, windows, now, _was_watched(event, watched))
    action.unexpected = [each for each in left if _concerns(action, each)]
    _note_disturbances(action, cast)
    for phase in action.phases:
        for each in (*phase.preconditions, phase.subgoal):
            _look_again(each, phase, seen, cast)
    for event in action.events:
        _before_its_turn(action, event)
    return action


def _note_who_looked(action: Action, is_simulation: bool) -> None:
    for each in (action, *action.events, *action.disturbances, *action.conditions):
        each.is_simulation = is_simulation


def _that_lasted(touches: list[Observation], seen: list[Observation]) -> list[Observation]:
    """Without those that ended before the next one.  A thing can brush against something on the way to where it is put down."""
    return [
        each for each, following in zip(touches, [*touches[1:], None], strict=False)
        if following is None or not any(
            other.makes_contact is False and other.tracked_object is each.tracked_object and other.with_object is each.with_object
            and each.at <= other.at <= following.at for other in seen
        )
    ]  # fmt: skip


def _was_watched(event: SensorimotorEvent, watched: Collection[typing.Any] | None) -> bool:
    """Whether somebody looked at one of the two things that an event is about.  A role that nobody was named for can be anything, so it does not count."""
    return watched is None or any(each is thing for each in (event.tracked_object, event.with_object) for thing in watched)


def _note_disturbances(action: Action, cast: Cast) -> None:
    """Puts what got out of the hand to the phase in which it did."""
    for each in action.disturbances:
        each.observed, each.outcome = None, Outcome.NOT_YET
    for seen in action.unexpected:
        if got_out_of_hand(action, seen):
            begun = [each for each in action.phases if each.begins_with is None or (each.begins_with.observed and each.begins_with.observed.at <= seen.at)]
            slip = next((each for phase in reversed(begun) for each in phase.disturbances if each.matches(seen, cast=cast)), None)
            if slip is not None:
                slip.observed, slip.outcome = seen, Outcome.UNWANTED


def _look_again(condition: Condition, phase: Phase, seen: list[Observation], cast: Cast) -> None:
    """Whether a condition held when its phase began, or for a subgoal when it ended, or holds now if that is still to come."""
    until = _ended(phase) if condition is phase.subgoal else _began(phase, seen)
    condition.observed = None
    about = [each for each in seen if each.at <= until and _is_about(each, condition, cast)] if condition.is_about_contact else []
    if condition is not phase.subgoal:
        about = [each for each in about if each is not phase.ends_with.observed]
    if about:
        condition.observed = about[-1]
        condition.holds = about[-1].makes_contact is (condition.relation is not Relation.IS_FREE_OF)
    elif condition.brought_about_by is None:
        condition.holds = condition.looked is not False
    else:
        condition.observed = condition.brought_about_by.ends_with.observed
        condition.holds = condition.brought_about_by.is_over


def _ended(phase: Phase) -> float:
    return phase.ends_with.observed.at if phase.ends_with.observed is not None else float("inf")


def _began(phase: Phase, seen: list[Observation]) -> float:
    """When it began, or never ending if it has not, so that everything seen so far counts."""
    if phase.follows is None:
        return float("-inf") if seen or phase.ends_with.movement is not None else float("inf")
    return min(_ended(phase.follows), _ended(phase))  # it can have ended before the one that should have come first


def _is_about(seen: Observation, condition: Condition, cast: Cast) -> bool:
    if seen.makes_contact is None:
        return False
    pairs = ((condition.first, condition.second), (condition.second, condition.first))
    return any(
        all(cast.could_be(part=mine, thing=its) for mine, its in ((one, seen.tracked_object), (other, seen.with_object))) for one, other in pairs
    ) and not (isinstance(condition.first, Role) and isinstance(condition.second, Role))


def _before_its_turn(action: Action, event: SensorimotorEvent) -> None:
    """What it means that an event came too soon in the chain follows from what its phase needed.  This is ours."""
    event.corrections = [each for each in event.corrections if each.outcome is not Outcome.BEFORE_ITS_TURN]
    if event.outcome is not Outcome.BEFORE_ITS_TURN:
        return
    phase = next(each for each in action.phases if each.ends_with is event)
    missing = [each for each in phase.missing_preconditions if not each.is_from_before] or phase.missing_preconditions
    what = " and ".join(map(str, missing)) or "what comes before it"
    event.corrections.append(
        Correction(
            outcome=Outcome.BEFORE_ITS_TURN, means=f"it came although this was not so yet: {what}", response="bring that about first",
            updates="", source=OURS,
        )
    )  # fmt: skip


def look_before(action: Action, touches: Callable[[typing.Any, typing.Any], bool | None], *, is_simulation: bool = True) -> list[Condition]:
    """
    Checks what an action needs from before it, by the world as it is.  What only words say, such as a state, stays as it is supposed.

    :param touches: whether two things touch now, or None if nobody can tell.
    :param is_simulation: whether that world is only a simulation.
    :return: what is not so.
    """
    for each in action.needed_before:
        each.is_simulation = is_simulation
        if each.is_about_contact and not isinstance(each.first, Role) and not isinstance(each.second, Role):
            do_touch = touches(each.first, each.second)
            each.looked = None if do_touch is None else do_touch is (each.relation is not Relation.IS_FREE_OF)
            each.holds = each.looked is not False
    return [each for each in action.needed_before if not each.holds]


def _surprises(event: SensorimotorEvent) -> list[Surprise]:
    """What was felt at an event, and is not what the prediction rested on."""
    measured, found = event.observed.measured or {}, []
    if isinstance(event, FlowEnds):  # it weighs less than before because something ran out, which is no surprise
        return found
    for property, belief in event.beliefs.items():
        if property in event.tells and property in measured and belief.value is not None:
            if abs(measured[property] - belief.value) > NOTICED * abs(belief.value):
                said_by = OURS if property == "fill level" else FLANAGAN_2006
                found.append(Surprise(property=property, predicted=belief.value, measured=measured[property], said_by=said_by))
    return found


def _outcome(event, earlier, later, is_over, windows, now, was_watched) -> Outcome:
    start, end = windows.get(event.phase) or _window(event)
    if event.observed is None:
        if isinstance(event, FlowEnds) and not any(isinstance(each, FlowBegins) and each.observed for each in earlier):
            return Outcome.NOT_YET  # nothing ever ran, so it means nothing that it did not stop
        overdue = now is not None and now > end
        if isinstance(event, GoalStateReached) or not was_watched:  # nobody has to say whether it came, so silence means nothing
            return Outcome.NOT_SAID if is_over or any(each.observed for each in later) else Outcome.NOT_YET
        return Outcome.MISSING if is_over or overdue or any(each.observed for each in later) else Outcome.NOT_YET
    at = event.observed.at
    if any(each.observed.at > at if each.observed else not isinstance(each, GoalStateReached) for each in earlier):
        return Outcome.BEFORE_ITS_TURN
    weight = next((each for each in event.surprises if each.property == "weight" and isinstance(event, LiftOff)), None)
    if weight is not None and event.phase not in windows:  # something lighter leaves the table sooner, and something heavier later
        return Outcome.TOO_LATE if weight.is_more else Outcome.TOO_EARLY
    if at < start:
        return Outcome.TOO_EARLY
    return Outcome.TOO_LATE if at > end else Outcome.AS_PREDICTED


def _window(event: SensorimotorEvent) -> tuple[float, float]:
    predicted = event.predicted
    if predicted is None:
        return float("-inf"), float("inf")
    return predicted.earliest, float("inf") if predicted.latest is None else predicted.latest


def _concerns(action: Action, seen: Observation) -> bool:
    """Whether it happened to the thing that is handled.  What other things do meanwhile is not looked at."""
    return any(seen.tracked_object is thing for role, thing in action.things.items() if role in (Role.OBJECT, Role.TOOL, Role.CONTENTS))


def got_out_of_hand(action: Action, seen: Observation) -> bool:
    """Whether something was lost from the hand in an action that does not let go of it."""
    return (
        seen.makes_contact is False
        and seen.with_object is action.things.get(Role.HAND)
        and not any(isinstance(each, LettingGo) for each in action.events)
    )


def was_spilled(action: Action, seen: Observation) -> bool:
    """Whether what runs out of something reached anything else than what it is poured into."""
    contents, goal = action.things.get(Role.CONTENTS), action.things.get(Role.GOAL)
    return seen.makes_contact and contents is not None and seen.tracked_object is contents and seen.with_object is not goal


def was_interrupted(action: Action, seen: Observation) -> bool:
    """Whether it stopped running, and began again later."""
    contents = action.things.get(Role.CONTENTS)
    return seen.makes_contact is False and contents is not None and seen.tracked_object is contents


def advice(action: Action) -> list[str]:
    """What the comparison comes to, in words.  It is no more than advice."""
    lines = [_line(each) for each in action.problems]
    lines += [f"{each.name} cannot start yet, since this is not so: {need}." for each in action.phases if not each.has_begun for need in _in_the_way(each)]
    lines += [
        f"{event} was not noticed by {' and '.join(sorted(event.missed_senses))}, although that was predicted."
        for event in action.events
        if event.missed_senses
    ]
    lines += [f"{event} ({event.phase}): {each}{_what_to_do(each)}." for event in action.events for each in event.surprises]
    lines += [f"{each.phase}: {each.corrections[0]}." for each in action.disturbances if each.observed is not None]
    lines += [f"{action.name}: {SPILL}." for seen in action.unexpected if was_spilled(action, seen)]
    lines += [f"{action.name}: {INTERRUPTED}." for seen in action.unexpected if was_interrupted(action, seen)]
    return lines


def _in_the_way(phase: Phase) -> list[Condition]:
    """What a phase lacks that should have been there already, and is not just still to come."""
    return [
        each for each in phase.missing_preconditions
        if each.brought_about_by is None or each.brought_about_by.ends_with.outcome not in (Outcome.NOT_YET, Outcome.AS_PREDICTED, Outcome.NOT_SAID)
    ]  # fmt: skip


def _what_to_do(surprise: Surprise) -> str:
    if surprise.property != "friction":
        return ""
    return ", so less grip is enough for the same load" if surprise.is_more else ", so grip more firmly for the same load"


def _line(event: SensorimotorEvent) -> str:
    correction = event.correction
    return f"{event} ({event.phase}): {event.outcome}" + (f". Most likely {correction}." if correction else ".")
