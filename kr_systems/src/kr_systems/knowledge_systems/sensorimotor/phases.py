"""
The centre of this system: an action as a chain of motion phases.

A phase has a precondition, a motion, forces, a subgoal, the event that ends it, and what is predicted to be sensed at that event.  Its subgoal helps to
bring about the precondition of a later one.  Phases that end in events which are the subgoals are from the papers, and so are the forces and the predicted
senses.  The precondition and the motion are ours.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.sensorimotor.events import (
    OBSERVED,
    Correction,
    Expectation,
    ForceChange,
    Observation,
    SensorimotorEvent,
    SensoryPrediction,
    name_of,
)
from kr_systems.knowledge_systems.sensorimotor.words import Outcome, Relation, Role, Way

TOUCHING = (Relation.HOLDS, Relation.TOUCHES, Relation.RESTS_ON)
"""Relations that are there exactly as long as the two things touch, as far as contacts can tell."""


@dataclass(eq=False, kw_only=True)
class Condition(Expectation):
    """Something that has to be so before a phase, or is so after it."""

    first: typing.Any
    relation: Relation
    second: typing.Any = None
    """None if it is a state of the first thing alone."""
    said_by: str
    words: str = ""
    """That state in words, such as open."""
    roles: tuple[Role, Role | None] = (Role.OBJECT, None)
    """What the two things are in the action."""
    brought_about_by: Phase | None = field(default=None, repr=False)
    """The earlier phase that has it as its result.  None if it has to be so before the action."""
    holds: bool = True
    """Whether it is taken to be so when the phase begins, or now if that has not begun."""
    observed: Observation | None = None
    """What tells so.  None if it is only supposed."""
    looked: bool | None = None
    """Whether it was so when somebody looked at the world before the action.  None if nobody did."""
    is_simulation: bool = True
    """Whether the world that was looked at is only a simulation."""

    @property
    def evidence(self) -> list[Evidence]:
        if self.observed is not None:
            return [Evidence(agrees=self.holds, what=f"observed at {self.observed.at:g} s", source=OBSERVED, is_simulation=self.is_simulation)]
        return [] if self.looked is None else [Evidence(agrees=self.looked, what="a look before the action", source="the world", is_simulation=self.is_simulation)]

    @property
    def is_from_before(self) -> bool:
        """Whether nothing in the action brings it about, so that it has to be so already."""
        return self.brought_about_by is None

    @property
    def is_about_contact(self) -> bool:
        """Whether contacts can tell if it is so."""
        return self.relation in (*TOUCHING, Relation.IS_FREE_OF) or (self.relation is Relation.IS_IN and Role.CONTENTS in self.roles)

    def __str__(self) -> str:
        other = self.words if self.relation is Relation.IS else name_of(self.second)
        return f"{name_of(self.first)} {self.relation} {other}"


@dataclass(eq=False, kw_only=True)
class Motion(Expectation):
    """What moves in a phase, and how.  It says nothing about poses or speeds, which are up to whoever acts."""

    moves: typing.Any
    way: Way
    words: str
    """The movement in a few words, such as "the hand moves up with the mug"."""
    said_by: str

    def __str__(self) -> str:
        return self.words


@dataclass(eq=False, kw_only=True)
class Phase(Expectation):
    """One part of an action, from one event to the next."""

    name: str
    number: int
    """Its place in the action, from 1."""
    preconditions: list[Condition]
    motion: Motion
    forces: list[ForceChange]
    """What the forces do all through it.  What they do at its end is with the event."""
    subgoal: Condition
    follows: Phase | None = field(default=None, repr=False)
    """The phase before it.  Its predicted end is where this one starts from, so that nobody has to wait for the senses."""
    ends_with: SensorimotorEvent
    holding: tuple[typing.Any, ...]
    """What is in the hand all through it."""
    said_by: str
    look_at: typing.Any = None
    """The next place where a contact will be made.  The eyes get there before the hand and stay until about when it happens."""
    disturbances: list[SensorimotorEvent] = field(default_factory=list)
    """What can happen in it that nobody wants, such as a slip."""

    @property
    def begins_with(self) -> SensorimotorEvent | None:
        """The event that ended the phase before."""
        return None if self.follows is None else self.follows.ends_with

    @property
    def signals(self) -> list[SensoryPrediction]:
        """What is predicted to be sensed when it ends."""
        return self.ends_with.predictions

    @property
    def if_missing(self) -> Correction | None:
        """What it means if the event that ends it does not come."""
        return next((each for each in self.ends_with.corrections if each.outcome is Outcome.MISSING), None)

    @property
    def evidence(self) -> list[Evidence]:
        return self.ends_with.evidence

    @property
    def has_begun(self) -> bool:
        event = self.ends_with
        is_next = self.follows is not None and self.follows.is_over and self.can_start
        return self.is_over or event.movement is not None or event.outcome not in (Outcome.NOT_YET, Outcome.NOT_SAID) or is_next

    @property
    def is_over(self) -> bool:
        """Whether the event that ends it came.  A goal state of which nobody said anything counts as reached if the phase before it is over."""
        if self.ends_with.outcome is Outcome.NOT_SAID:
            return self.follows is None or self.follows.is_over
        return self.ends_with.observed is not None

    @property
    def can_start(self) -> bool:
        return not self.missing_preconditions

    @property
    def missing_preconditions(self) -> list[Condition]:
        return [each for each in self.preconditions if not each.holds]

    def __str__(self) -> str:
        return self.name


@dataclass(eq=False, kw_only=True)
class Action(Expectation):
    """An action as the chain of its phases."""

    name: str
    said_by: str
    things: dict[Role, typing.Any] = field(default_factory=dict)
    """What fills each role."""
    kind: str | None = None
    """What kind of thing the object is, if somebody said so."""
    phases: list[Phase] = field(default_factory=list)
    unexpected: list[Observation] = field(default_factory=list)
    """What happened to something held in it without being predicted."""
    is_simulation: bool = True
    """Whether what it was compared with is only a simulation."""
    description: typing.Any = field(default=None, repr=False)
    """The answer that its phases are from, unchanged.  None for an action that is joined from others."""

    @property
    def events(self) -> list[SensorimotorEvent]:
        """The events that end its phases."""
        return [each.ends_with for each in self.phases]

    @property
    def disturbances(self) -> list[SensorimotorEvent]:
        return [each for phase in self.phases for each in phase.disturbances]

    @property
    def conditions(self) -> list[Condition]:
        return [each for phase in self.phases for each in (*phase.preconditions, phase.subgoal)]

    @property
    def needed_before(self) -> list[Condition]:
        """What has to be so before it, since none of its phases brings it about."""
        return [each for phase in self.phases for each in phase.preconditions if each.is_from_before]

    @property
    def evidence(self) -> list[Evidence]:
        return [each for phase in self.phases for each in phase.evidence]

    @property
    def phase(self) -> Phase | None:
        """The one that it is in by the events so far, or None after the last."""
        past = [each.number for each in self.phases if each.is_over]
        following = past[-1] if past else 0
        return self.phases[following] if following < len(self.phases) else None

    @property
    def problems(self) -> list[SensorimotorEvent]:
        fine = (Outcome.NOT_YET, Outcome.AS_PREDICTED, Outcome.NOT_SAID)
        return [each for each in self.events if each.outcome not in fine]

    def event_ending(self, phase: str) -> SensorimotorEvent:
        return next(each for each in self.events if each.phase == phase)

    def event_of(self, kind: type[SensorimotorEvent]) -> SensorimotorEvent | None:
        """The first event of a kind, such as ``LiftOff``, whatever the model called its phase."""
        return next((each for each in self.events if isinstance(each, kind)), None)

    @property
    def everything(self) -> list[Statement]:
        """All that is said in it, as the domain of a variable."""
        found: list[Statement] = [self]
        for phase in self.phases:
            event = phase.ends_with
            found += [phase, *phase.preconditions, phase.motion, *phase.forces, phase.subgoal, event, *event.forces, *event.predictions]
            found += [*event.corrections, *phase.disturbances]
        return found
