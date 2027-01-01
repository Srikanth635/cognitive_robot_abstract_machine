"""
The events that end the phases of an action, with what is predicted to be sensed, what was sensed, and what a difference means.  The main kind are the
contact events of the papers.  Reaching a goal state is another kind, and slipping is one that nobody wants.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.sensorimotor.words import FLANAGAN_2006, JOHANSSON_2009, OURS, Change, Force, Outcome, Property, Role, Sense, Source


class Expectation(Statement):
    """
    Something that is supposed of an action before it is done.  It is a hypothesis whoever it is from: an observation can agree or disagree with it, but never
    makes a fact of it.  It has ``said_by`` if a language model said it, and otherwise ``source``, which is one of the papers or ``ours``.
    """

    source: str | None = None

    @property
    def is_hypothesis(self) -> bool:
        return True


@dataclass(eq=False, kw_only=True)
class ForceChange(Expectation):
    """What a force does at an event, or all through a phase."""

    force: Force
    change: Change
    said_by: str

    def __str__(self) -> str:
        return f"{self.force} {self.change}"


@dataclass(eq=False, kw_only=True)
class SensoryPrediction(Expectation):
    """That an event will be sensed in a certain way.  It is made before the event, together with the movement."""

    sense: Sense
    what: str = ""
    """What is felt, seen or heard, in words."""
    event: SensorimotorEvent | None = field(default=None, repr=False)
    said_by: str | None = None
    source: str | None = None

    @property
    def evidence(self) -> list[Evidence]:
        seen = self.event.observed if self.event is not None else None
        if seen is None or seen.senses is None:
            return []
        return [Evidence(agrees=self.sense in seen.senses, what=f"sensed by {' and '.join(sorted(seen.senses)) or 'nothing'}", source=OBSERVED, is_simulation=self.event.is_simulation)]


@dataclass(eq=False, kw_only=True)
class Correction(Expectation):
    """What a difference between prediction and reality means, and what usually helps."""

    outcome: Outcome
    means: str
    response: str
    updates: str
    """What is remembered differently from then on, or nothing."""
    said_by: str | None = None
    source: str | None = None

    def __str__(self) -> str:
        return f"{self.means}: {self.response}"


@dataclass(eq=False, kw_only=True)
class Belief:
    """What a prediction takes a property of a thing to be, before the action."""

    property: str
    value: float | None = None
    """In SI units, or None if there is no number."""
    more_than: float | None = None
    less_than: float | None = None
    """If it is only known on which side of an earlier prediction it is."""
    took: float | None = None
    """Only for the pace: how long the movements that it is known from were to take at full speed, in s."""
    source: Source = Source.NOTHING

    def was_like(self, takes: float) -> bool:
        """Whether a movement is to take about as long as those that the pace is known from."""
        return not self.took or not takes or 1 / ALIKE <= takes / self.took <= ALIKE


@dataclass(eq=False, kw_only=True)
class Surprise:
    """A property that was felt to be different from what was predicted."""

    property: str
    predicted: float
    measured: float
    said_by: str

    @property
    def is_more(self) -> bool:
        return self.measured > self.predicted

    def __str__(self) -> str:
        return f"{self.property} {self.measured:g} instead of {self.predicted:g}"


OBSERVED = "whoever observed the action"
"""Who that is does not matter here: segmind, a simulation or the sensors of a robot."""

DELAY = 0.1
"""How long people take to correct something after an event that came at the wrong time or not at all, in s (2009, Figure 2)."""

ALIKE = 1.25
"""Up to which factor two movements count as equally long.  Ours."""
GIVE = 0.25
"""How far off a predicted time may be, besides :data:`DELAY`, in parts of the time that it was to take.  Ours."""


@dataclass(eq=False, kw_only=True)
class Movement:
    """The movement that is to bring about an event, such as going down onto the table.  Whoever carries out the action tells about it."""

    begins: float
    takes: float | None = None
    """How long it would take at full speed all the way, in s, or None if that says nothing about the event."""
    ends: float | None = None
    """When it was over, or None as long as it goes on."""
    left: float | None = None
    """How far it still had to go when the event came, in m, if somebody measured that."""


@dataclass(eq=False, kw_only=True)
class PredictedTime:
    """When an event is predicted, by the clock of the movement."""

    earliest: float
    at: float | None
    """None as long as nothing like it was ever done, or only clearly faster or slower."""
    latest: float | None
    """None as long as the movement goes on and nobody knows how long it takes."""


@dataclass(eq=False, kw_only=True)
class Observation:
    """A contact that was really made or broken, or a goal state that was reached.  Who observed it does not matter."""

    makes_contact: bool | None
    """None for a goal state."""
    tracked_object: typing.Any
    with_object: typing.Any
    at: float
    """In seconds, by any clock that is the same for all observations of an action."""
    senses: frozenset[Sense] | None = None
    """How it was sensed.  None if it is only known that it happened, as in a simulation without sensors."""
    measured: Mapping[str, float] | None = None
    """What was felt of the thing at it, in SI units, such as ``{"weight": 0.45}`` from the load when it left the table."""
    arrived: str | None = None
    """For a goal state, the phase whose movement got to where it was to go."""

    @property
    def usable(self) -> dict[str, float]:
        """What was measured, without what no thing can have, such as a weight below zero from a sensor that is not set to zero."""
        return {name: value for name, value in (self.measured or {}).items() if name in {*Property} and Property(name).can_be(value)}


@dataclass(kw_only=True)
class Cast:
    """Who plays which role in an action, as far as that is known."""

    things: dict[Role, typing.Any] = field(default_factory=dict)
    """By the role, whoever plays it."""

    def could_be(self, *, part: typing.Any, thing: typing.Any) -> bool:
        """
        :param part: a thing, or a role that nobody was named for.
        :return: Whether the thing is meant.  A role that nobody was named for can be played by anything that does not play another one.
        """
        if not isinstance(part, Role):
            return part is thing
        return not any(other is thing for role, other in self.things.items() if role is not part)

    def note(self, *, event: SensorimotorEvent, seen: Observation) -> None:
        """Takes whoever was seen at an event for the roles in it that nobody was named for."""
        first, second = event.roles
        self.things.setdefault(first, seen.tracked_object)
        if second is not None:
            self.things.setdefault(second, seen.with_object)


@dataclass(eq=False, kw_only=True)
class SensorimotorEvent(Expectation):
    """
    A predicted event that ends a phase.  In the words of the paper it is a subgoal and a sensorimotor control point.

    ``tracked_object`` and ``with_object`` are called as in the events of CRAM's segmind.  They hold the roles, or the things themselves once they
    are known.
    """

    makes_contact: typing.ClassVar[bool | None]
    described_in: typing.ClassVar[str] = OURS
    """Which paper has this kind of event.  That it occurs in this action is still what a model said."""
    known_to_tell: typing.ClassVar[tuple[str, ...]] = ()
    """What the papers say that such an event tells of a thing, whatever a model says besides."""

    roles: tuple[Role, Role | None]
    tracked_object: typing.Any
    with_object: typing.Any
    phase: str
    """The name of the phase that it ends."""
    forces: list[ForceChange]
    predictions: list[SensoryPrediction]
    depends_on: tuple[str, ...]
    """The properties that the prediction rests on.  Their values are not in here."""
    tells: tuple[str, ...]
    """What can be learned of a thing from how the event is sensed."""
    corrections: list[Correction]
    said_by: str | None = None
    source: str | None = None

    beliefs: dict[str, Belief] = field(default_factory=dict)
    """What the prediction takes the properties to be that it depends on."""
    movement: Movement | None = None
    """What is to bring it about, once that has begun."""
    outcome: Outcome = Outcome.NOT_YET
    observed: Observation | None = None
    surprises: list[Surprise] = field(default_factory=list)
    is_simulation: bool = True
    """Whether what it was compared with is only a simulation."""
    earlier: list[Evidence] = field(default_factory=list)
    """What was seen when the same was done before."""

    def __post_init__(self) -> None:
        for each in self.predictions:
            each.event = self

    @property
    def evidence(self) -> list[Evidence]:
        if self.outcome in (Outcome.NOT_YET, Outcome.NOT_SAID):
            return [*self.earlier]
        against = [*map(str, self.surprises), *(f"it was not noticed by {each}" for each in sorted(self.missed_senses))]
        now = [(self.outcome is Outcome.AS_PREDICTED, f"{self}: {self.outcome}"), *((False, each) for each in against)]
        return [*self.earlier, *(Evidence(agrees=agrees, what=what, source=OBSERVED, is_simulation=self.is_simulation) for agrees, what in now)]

    @property
    def predicted(self) -> PredictedTime | None:
        """
        When it should come: during the movement, or, if something like it was done before, at a moment of it.  None before the movement begins.  The
        papers say that events are predicted in time.  How to get the time is ours.
        """
        move, pace = self.movement, self.beliefs.get("pace")
        if move is None:
            return None
        if move.takes is None or pace is None or pace.value is None:
            return PredictedTime(earliest=move.begins - DELAY, at=None, latest=None if move.ends is None else move.ends + DELAY)
        after = move.takes * pace.value
        if not pace.was_like(move.takes):
            return self._between(after, pace.took * pace.value)
        give, at = DELAY + GIVE * after, move.begins + after
        latest = at + give if move.ends is None else min(at + give, max(at, move.ends) + DELAY)  # nothing more comes of a movement that is over
        return PredictedTime(earliest=at - give, at=at, latest=latest)

    def _between(self, *after: float) -> PredictedTime:
        """
        When it should come in a movement that is clearly faster or slower than the one that it is known from.  Part of the time goes with the speed, and
        part does not, such as getting the hand to move.  How much is not known, so it is somewhere between the two.
        """
        move, soonest, latest = self.movement, min(after), max(after)
        end = move.begins + latest + DELAY + GIVE * latest
        return PredictedTime(
            earliest=move.begins + soonest - DELAY - GIVE * soonest, at=None, latest=end if move.ends is None else min(end, max(move.begins + soonest, move.ends) + DELAY)
        )

    @property
    def senses(self) -> frozenset[Sense]:
        return frozenset(each.sense for each in self.predictions)

    @property
    def correction(self) -> Correction | None:
        """What applies now, if it did not go as predicted."""
        return next((each for each in self.corrections if each.outcome is self.outcome), None)

    @property
    def missed_senses(self) -> frozenset[Sense]:
        """What was predicted to be sensed and was not, as far as anybody says how it was sensed."""
        if self.observed is None or self.observed.senses is None:
            return frozenset()
        return self.senses - self.observed.senses

    def matches(self, seen: Observation, *, cast: Cast) -> bool:
        """
        :param cast: who plays which role, so that a hand is not taken for a support that nobody has named.
        """
        return seen.arrived is None and seen.makes_contact is self.makes_contact and all(
            cast.could_be(part=mine, thing=its)
            for mine, its in ((self.tracked_object, seen.tracked_object), (self.with_object, seen.with_object))
        )

    def __str__(self) -> str:
        """With the things that were observed for roles that nobody had filled."""
        verb, first, second = "touches" if self.makes_contact else "leaves", self.tracked_object, self.with_object
        if self.observed is not None:
            first, second = self.observed.tracked_object, self.observed.with_object
        return f"{name_of(first)} {verb} {name_of(second)}"


class ContactMade(SensorimotorEvent):
    makes_contact = True


class ContactBroken(SensorimotorEvent):
    makes_contact = False


class GraspContact(ContactMade):
    """The fingers touch what they reach for.  The papers: digits contact object."""

    described_in = FLANAGAN_2006
    known_to_tell = ("friction", "shape")


class LiftOff(ContactBroken):
    """A held thing leaves what it rested on.  The papers: object lift-off."""

    described_in = FLANAGAN_2006
    known_to_tell = ("weight",)


class SurfaceContact(ContactMade):
    """A held thing touches what it is put on.  The papers: object contacts surface."""

    described_in = FLANAGAN_2006


class LettingGo(ContactBroken):
    """The fingers leave what they held.  The papers: digits release object."""

    described_in = FLANAGAN_2006


class FlowBegins(ContactMade):
    """What runs out of a held thing reaches what it is poured into.  Ours."""


class FlowEnds(ContactBroken):
    """Nothing runs out of the held thing any more.  Ours."""


@dataclass(eq=False, kw_only=True)
class GoalStateReached(SensorimotorEvent):
    """
    A movement got to where it was to go, without any contact.  The paper of 2009 has one among its subgoals: object approaches goal height.
    All others are ours.
    """

    makes_contact = None
    described_in = JOHANSSON_2009

    state: str = ""
    """What is so then, in words."""

    def matches(self, seen: Observation, *, cast: Cast) -> bool:
        return seen.arrived == self.phase

    def __str__(self) -> str:
        return self.state


class Slip(ContactBroken):
    """A held thing gets out of the hand although nobody wants to let go of it.  It ends no phase, but can disturb any in which something is held."""

    described_in = JOHANSSON_2009


def name_of(thing: typing.Any) -> str:
    if isinstance(thing, (str, Role)):
        return str(thing)
    name = getattr(thing, "name", thing)
    return str(getattr(name, "name", name))


def full_name_of(thing: typing.Any) -> str:
    """The name by which a thing is told from others: with what stands in front of it in a world, since two kitchens can each have a mug."""
    return str(thing if isinstance(thing, (str, Role)) else getattr(thing, "name", thing))
