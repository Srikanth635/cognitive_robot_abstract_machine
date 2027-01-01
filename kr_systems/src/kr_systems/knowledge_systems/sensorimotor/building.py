"""Makes the objects of an action from what a model said of it.  What the model did not say follows from what is held, and is marked as from the papers or ours."""

from __future__ import annotations

import typing
from collections import Counter

from kr_systems.knowledge_systems.sensorimotor.checks import (
    BEGINS,
    HAND,
    REACHED,
    RUNS_INTO,
    RUNS_NO_MORE,
    Contacts,
    Described,
    SaidCondition,
    SaidMeaning,
    SaidPhase,
)
from kr_systems.knowledge_systems.sensorimotor.events import (
    ContactBroken,
    ContactMade,
    Correction,
    FlowBegins,
    FlowEnds,
    ForceChange,
    GoalStateReached,
    GraspContact,
    LettingGo,
    LiftOff,
    SensorimotorEvent,
    SensoryPrediction,
    Slip,
    SurfaceContact,
)
from kr_systems.knowledge_systems.sensorimotor.phases import Action, Condition, Motion, Phase
from kr_systems.knowledge_systems.sensorimotor.words import JOHANSSON_2009, Change, Force, Outcome, Property, Relation, Role, Sense


def kind_of(phase: SaidPhase) -> type[SensorimotorEvent]:
    if phase.happens == REACHED:
        return GoalStateReached
    if phase.happens in (RUNS_INTO, RUNS_NO_MORE):
        return FlowBegins if phase.happens == RUNS_INTO else FlowEnds
    begins = phase.happens == BEGINS
    if HAND in phase.pair:
        return GraspContact if begins else LettingGo
    if phase.pair & {Role.SUPPORT, Role.OTHER_SUPPORT}:
        return SurfaceContact if begins else LiftOff
    return ContactMade if begins else ContactBroken


def build(action: Action, said: Described) -> Action:
    """Fills an action with its phases."""
    contacts = Contacts(said.at_start)
    for number, phase in enumerate(said.phases, 1):
        in_hand = [role for role in Role if role in contacts.in_hand]
        made = Phase(
            name=phase.name,
            number=number,
            preconditions=[_condition(action, need, action.phases) for need in phase.needs],
            motion=Motion(moves=_thing(action, phase.moves), way=phase.way, words=phase.movement, said_by=action.said_by),
            forces=_forces(phase, 0, action.said_by),
            subgoal=_condition(action, phase.subgoal, []),
            follows=action.phases[-1] if action.phases else None,
            ends_with=_event(action, phase),
            holding=tuple(_thing(action, role) for role in in_hand),
            look_at=_next_contact(action, said.phases[number - 1 :]),
            said_by=action.said_by,
        )
        made.disturbances = [_slip(action, phase.name, role) for role in in_hand if phase.pair != {HAND, role}]
        made.subgoal.brought_about_by, made.subgoal.holds = made, False
        action.phases.append(made)
        contacts.after(phase)
    return action


def join(*, action: Action, parts: list[Action]) -> Action:
    """
    Gives an action the phases of others, one after the other, so that what one of them needs can be brought about by another.  A name that several of them have for a
    phase gets the action in front of it.
    """
    names = Counter(phase.name for part in parts for phase in part.phases)
    for part in parts:
        for phase in part.phases:
            if names[phase.name] > 1:
                phase.name = f"{part.name}: {phase.name}"
                for event in (phase.ends_with, *phase.disturbances):
                    event.phase = phase.name
            for need in phase.preconditions:
                if need.is_from_before:
                    _look_for_who_brings_it_about(need, action.phases)
            phase.number = len(action.phases) + 1
            phase.follows = action.phases[-1] if action.phases else None
            action.phases.append(phase)
    return action


def _thing(action: Action, role: Role | None) -> typing.Any:
    return None if role is None else action.things.get(role, role)


def _condition(action: Action, said: SaidCondition, earlier: list[Phase]) -> Condition:
    made = Condition(
        first=_thing(action, said.first), relation=said.relation, second=_thing(action, said.second), words=said.words,
        roles=(said.first, said.second), said_by=action.said_by,
    )  # fmt: skip
    _look_for_who_brings_it_about(made, earlier)
    return made


def _look_for_who_brings_it_about(need: Condition, earlier: list[Phase]) -> None:
    for phase in reversed(earlier):
        if _is_brought_about(need, phase):
            need.brought_about_by, need.holds = phase, False
            break


def _is_brought_about(need: Condition, phase: Phase) -> bool:
    """By the event that ends a phase if it is about the same two things, or by its subgoal if that says the same."""
    result, event = phase.subgoal, phase.ends_with
    if (need.roles, need.relation, need.words.lower()) == (result.roles, result.relation, result.words.lower()):
        return True
    if need.is_about_contact:
        return set(need.roles) == set(event.roles) and event.makes_contact is (need.relation is not Relation.IS_FREE_OF)
    return False


def _forces(phase: SaidPhase, when: int, said_by: str) -> list[ForceChange]:
    both = ((Force.GRIP, phase.grip[when]), (Force.LOAD, phase.load[when]))
    return [ForceChange(force=force, change=change, said_by=said_by) for force, change in both if change is not Change.NONE]


def _event(action: Action, phase: SaidPhase) -> SensorimotorEvent:
    kind, said_by = kind_of(phase), action.said_by
    # as segmind does, the thing comes first and the hand second
    roles = (phase.second, phase.first) if phase.first is HAND and phase.second is not None else (phase.first, phase.second)
    told = [each.corrects for each in (phase.if_missing, phase.if_too_early) if each.corrects is not None]
    more = {"state": str(_condition(action, phase.subgoal, []))} if kind is GoalStateReached else {}
    return kind(
        roles=roles,
        tracked_object=_thing(action, roles[0]),
        with_object=_thing(action, roles[1]),
        phase=phase.name,
        forces=_forces(phase, 1, said_by),
        predictions=[SensoryPrediction(sense=sense, what=what, said_by=said_by) for sense, what in phase.signals],
        depends_on=tuple(map(str, phase.rests_on)),
        tells=tuple(dict.fromkeys(map(str, (*phase.tells, *told, *kind.known_to_tell)))),
        corrections=[
            _correction(Outcome.MISSING, phase.if_missing, said_by),
            _correction(Outcome.TOO_LATE, phase.if_missing, said_by),
            _correction(Outcome.TOO_EARLY, phase.if_too_early, said_by),
        ],
        said_by=said_by,
        **more,
    )


def _correction(outcome: Outcome, said: SaidMeaning, said_by: str) -> Correction:
    return Correction(outcome=outcome, means=said.means, response=said.response, updates=str(said.corrects or ""), said_by=said_by)


def _next_contact(action: Action, coming: list[SaidPhase]) -> typing.Any:
    return next((_thing(action, each.second) for each in coming if each.happens in (BEGINS, RUNS_INTO)), None)


def _slip(action: Action, phase: str, role: Role) -> Slip:
    """The paper of 2009 has slips and what people do then, so no model is asked for it."""
    return Slip(
        roles=(role, HAND),
        tracked_object=_thing(action, role),
        with_object=_thing(action, HAND),
        phase=phase,
        forces=[],
        predictions=[SensoryPrediction(sense=Sense.TOUCH, what="the thing slides along the fingers", source=JOHANSSON_2009)],
        depends_on=(str(Property.FRICTION),),
        tells=(str(Property.FRICTION),),
        corrections=[slipped()],
        source=JOHANSSON_2009,
    )


def slipped() -> Correction:
    return Correction(
        outcome=Outcome.UNWANTED, means="it slipped", response="grip more firmly for the same load", updates="friction", source=JOHANSSON_2009
    )
