"""
What can be asked of phases, conditions and events in a query, in the same form as CRAM's own predicates.  Which phase cannot start yet, and why::

    phase = variable(Phase, action.phases)
    needed = variable_from(phase.preconditions)
    set_of(phase, needed).where(not_(HasBegun(phase=phase)), not_(Holds(condition=needed)))

And of an event::

    event = variable(SensorimotorEvent, action.events)
    entity(event).where(
        event.tracked_object == mug.root,
        IsFelt(event=event),                                    # predicted to be felt
        DependsOn(event=event, on="weight"),
        WentOtherwise(event=event),
    )

``not_(HappenedAsPredicted(...))`` also gives the events of which nobody said anything yet.

The attributes of an event can be used in the same way, such as ``event.phase == "Lift"``.
"""

from __future__ import annotations

import typing
from abc import ABC
from dataclasses import dataclass

from kr_systems import ValueOf, YesOrNo
from krrood.entity_query_language.predicate import RenderedFields
from krrood.entity_query_language.verbalization.fragments.base import VerbalizationFragment
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import Noun, predicate_clause

from kr_systems.knowledge_systems.sensorimotor.events import Correction, SensorimotorEvent
from kr_systems.knowledge_systems.sensorimotor.phases import Condition, Phase
from kr_systems.knowledge_systems.sensorimotor.words import Outcome, Sense, property_called


@dataclass(kw_only=True, eq=False)
class OfAnEvent(YesOrNo, ABC):
    """What is asked of one event."""

    about: typing.ClassVar[str] = "event"
    event: SensorimotorEvent


@dataclass(kw_only=True, eq=False)
class MakesContact(OfAnEvent):
    """Whether a contact is made at the event.  Otherwise one is broken."""

    @property
    def said(self) -> bool:
        return self.event.makes_contact


@dataclass(kw_only=True, eq=False)
class IsFelt(OfAnEvent):
    """Whether the event is predicted to be felt."""

    @property
    def said(self) -> bool:
        return Sense.TOUCH in self.event.senses


@dataclass(kw_only=True, eq=False)
class IsSeen(OfAnEvent):
    """Whether the event is predicted to be seen."""

    @property
    def said(self) -> bool:
        return Sense.SIGHT in self.event.senses


@dataclass(kw_only=True, eq=False)
class IsHeard(OfAnEvent):
    """Whether the event is predicted to be heard."""

    @property
    def said(self) -> bool:
        return Sense.SOUND in self.event.senses


@dataclass(kw_only=True, eq=False)
class HasHappened(OfAnEvent):
    """Whether the event has come, at the predicted time or not."""

    @property
    def said(self) -> bool:
        return self.event.observed is not None


@dataclass(kw_only=True, eq=False)
class HappenedAsPredicted(OfAnEvent):
    """Whether the event came when it was predicted, and nothing was missed or felt differently."""

    @property
    def said(self) -> bool:
        return self.event.outcome is Outcome.AS_PREDICTED and not self.event.missed_senses and not self.event.surprises


@dataclass(kw_only=True, eq=False)
class WentOtherwise(OfAnEvent):
    """Whether something spoke against the prediction: the event did not come, came at the wrong time, or was missed or felt differently.  Not if nobody said."""

    @property
    def said(self) -> bool:
        event = self.event
        agrees = event.outcome in (Outcome.NOT_YET, Outcome.NOT_SAID, Outcome.AS_PREDICTED)
        return not agrees or bool(event.missed_senses or event.surprises)


@dataclass(kw_only=True, eq=False)
class IsMissing(OfAnEvent):
    """Whether the event was predicted and did not come."""

    @property
    def said(self) -> bool:
        return self.event.outcome is Outcome.MISSING


@dataclass(kw_only=True, eq=False)
class DependsOn(OfAnEvent):
    """
    Whether the prediction of the event rests on a property, such as the weight.

    :raises NoSuchProperty: if there is no such property.
    """

    on: str

    @property
    def said(self) -> bool:
        return property_called(self.on) in self.event.depends_on

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return predicate_clause(cls, Noun(content=fields["event"]), Noun(content=fields["on"]))


@dataclass(kw_only=True, eq=False)
class OfAPhase(YesOrNo, ABC):
    """What is asked of one phase."""

    about: typing.ClassVar[str] = "phase"
    phase: Phase


@dataclass(kw_only=True, eq=False)
class IsReadyToStart(OfAPhase):
    """Whether everything that a phase needs is taken to be so."""

    @property
    def said(self) -> bool:
        return self.phase.can_start


@dataclass(kw_only=True, eq=False)
class HasBegun(OfAPhase):
    """Whether a phase goes on or is over."""

    @property
    def said(self) -> bool:
        return self.phase.has_begun


@dataclass(kw_only=True, eq=False)
class IsOver(OfAPhase):
    """Whether the event that ends a phase has come."""

    @property
    def said(self) -> bool:
        return self.phase.is_over


@dataclass(kw_only=True, eq=False)
class Prepares(YesOrNo):
    """Whether one phase brings about something that another needs."""

    about: typing.ClassVar[str] = "phase"
    phase: Phase
    later: Phase

    @property
    def said(self) -> bool:
        return any(each.brought_about_by is self.phase for each in self.later.preconditions)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return predicate_clause(cls, Noun(content=fields["phase"]), Noun(content=fields["later"]))


@dataclass(kw_only=True, eq=False)
class Holds(YesOrNo):
    """Whether a condition is taken to be so.  A supposition counts as long as nothing speaks against it."""

    about: typing.ClassVar[str] = "condition"
    condition: Condition

    @property
    def said(self) -> bool:
        return self.condition.holds


@dataclass(kw_only=True, eq=False)
class WasChecked(YesOrNo):
    """Whether somebody looked if a condition is so.  Otherwise it is only supposed."""

    about: typing.ClassVar[str] = "condition"
    condition: Condition

    @property
    def said(self) -> bool:
        return self.condition.observed is not None or self.condition.looked is not None


@dataclass(kw_only=True, eq=False)
class IsHeldDuring(YesOrNo):
    """Whether something is in the hand all through a phase."""

    about: typing.ClassVar[str] = "thing"
    thing: typing.Any
    phase: Phase

    @property
    def said(self) -> bool:
        return any(each is self.thing for each in self.phase.holding)

    @classmethod
    def _verbalization_fragment_(cls, *, fields: RenderedFields) -> VerbalizationFragment:
        return predicate_clause(cls, Noun(content=fields["thing"]), Noun(content=fields["phase"]))


@dataclass(kw_only=True, eq=False)
class CorrectionFor(ValueOf):
    """What usually helps with what went differently at an event, or None."""

    about: typing.ClassVar[str] = "event"
    event: SensorimotorEvent

    def __call__(self) -> Correction:  # or None; KRROOD reads from this what the query gives
        return self.event.correction


@dataclass(kw_only=True, eq=False)
class PredictedValue(ValueOf):
    """
    What the prediction of an event takes a property to be, such as the weight in kg, or None if there is no number.

    :raises NoSuchProperty: if there is no such property, and it is not the pace either.
    """

    about: typing.ClassVar[str] = "event"
    event: SensorimotorEvent
    of: str

    def __call__(self) -> float:  # or None; KRROOD reads from this what the query gives
        belief = self.event.beliefs.get(self.of if self.of == "pace" else property_called(self.of))
        return None if belief is None else belief.value


@dataclass(kw_only=True, eq=False)
class PredictedAt(ValueOf):
    """The moment at which an event is predicted, or None if it is not known, see :attr:`SensorimotorEvent.predicted`."""

    about: typing.ClassVar[str] = "event"
    event: SensorimotorEvent

    def __call__(self) -> float:  # or None, as above
        predicted = self.event.predicted
        return None if predicted is None else predicted.at
