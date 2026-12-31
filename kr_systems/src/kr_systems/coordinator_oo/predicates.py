"""
What can be asked of the coordinator in a query, in the same form as CRAM's own
predicates::

    decision = variable(Decision, coordinator.decisions)
    said = variable(Statement, coordinator.said)
    set_of(decision, said).where(SpeaksAgainst(statement=said, decision=decision))
    entity(decision).where(SettledBy(decision=decision) == "reasoning")

What is asked about two things at once is a ``Triple`` of KRROOD, as ``SupportedBy`` is in
CRAM.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from kr_systems.knowledge_core import Statement, ValueOf, YesOrNo
from krrood.entity_query_language.predicate import Triple

from kr_systems.coordinator_oo.experience import Known
from kr_systems.coordinator_oo.judging import Ending
from kr_systems.coordinator_oo.parts import Decision, Fact, Reading, Value
from kr_systems.coordinator_oo.structure import Structure
from kr_systems.coordinator_oo.trusting import Clash, TrustChange
from kr_systems.coordinator_oo.words import By, Ended, Grade, Mistake, Says


# %% decisions


@dataclass(kw_only=True, eq=False)
class AboutADecision(Triple[Statement, Decision], ABC):
    """
    Something that was said, or a fact, and a decision.
    """

    statement: Statement
    """
    What was said, or the fact.
    """

    decision: Decision
    """
    The decision.
    """

    @property
    def subject(self) -> Statement:
        return self.statement

    @property
    def object(self) -> Decision:
        return self.decision

    def _is_behind(self, *, reading: Reading) -> bool:
        """
        :return: Whether the statement is what was read there, or the reading itself.
        """
        return self.statement in (reading, reading.said, reading.said.original)

    def _was_read_as(self, *, says: Says) -> bool:
        """
        :return: Whether the statement was read as speaking so of what was decided.
        """
        decided = self.decision.value, self.decision.field
        return any(
            each.says is says
            and each.about in decided
            and self._is_behind(reading=each)
            for each in self.decision.readings
        )


@dataclass(kw_only=True, eq=False)
class SpeaksFor(AboutADecision):
    """
    Whether something that was said speaks for what was decided.
    """

    def __call__(self) -> bool:
        return self._was_read_as(says=Says.FOR)


@dataclass(kw_only=True, eq=False)
class SpeaksAgainst(AboutADecision):
    """
    Whether something that was said speaks against what was decided.
    """

    def __call__(self) -> bool:
        return self._was_read_as(says=Says.AGAINST)


@dataclass(kw_only=True, eq=False)
class RestsOn(AboutADecision):
    """
    Whether a decision follows from something that was said, or from a fact.
    """

    def __call__(self) -> bool:
        return any(
            self.statement is each
            or (isinstance(each, Reading) and self._is_behind(reading=each))
            for each in self.decision.rests_on
        )


@dataclass(kw_only=True, eq=False)
class RuledOut(AboutADecision):
    """
    Whether something ruled out an option before anybody could choose it.
    """

    def __call__(self) -> bool:
        return any(
            self.statement is each
            or (isinstance(each, Reading) and self.statement is each.said)
            for reasons in self.decision.left_out.values()
            for each in reasons
        )


@dataclass(kw_only=True, eq=False)
class SettledBy(ValueOf):
    """
    What settled a decision: the world, a warning, the expert or reasoning.
    """

    about = "decision"
    decision: Decision
    """
    The decision.
    """

    def __call__(self) -> By:
        return self.decision.settled_by


@dataclass(kw_only=True, eq=False)
class ReachedTheAction(YesOrNo):
    """
    Whether what was decided stood in the action that ran.
    """

    about = "decision"
    decision: Decision
    """
    The decision.
    """

    @property
    def said(self) -> bool | None:
        return self.decision.reached_the_action


# %% facts, readings and endings


@dataclass(kw_only=True, eq=False)
class GradeOf(ValueOf):
    """
    How good a fact is.
    """

    about = "fact"
    fact: Fact
    """
    The fact.
    """

    def __call__(self) -> Grade:
        return self.fact.grade


@dataclass(kw_only=True, eq=False)
class MeaningOf(ValueOf):
    """
    Whether a reading speaks for something, against it, or says how to do it.
    """

    about = "reading"
    reading: Reading
    """
    The reading.
    """

    def __call__(self) -> Says:
        return self.reading.says


@dataclass(kw_only=True, eq=False)
class OutcomeOf(ValueOf):
    """
    How a step ended.
    """

    about = "ending"
    ending: Ending
    """
    The ending of the step.
    """

    def __call__(self) -> Ended:
        return self.ending.ended


@dataclass(kw_only=True, eq=False)
class MistakeOf(ValueOf):
    """
    Whose mistake it was, if a step did not end well.

    It can be none, but KRROOD reads from the return type what the query gives.
    """

    about = "ending"
    ending: Ending
    """
    The ending of the step.
    """

    def __call__(self) -> Mistake:
        return self.ending.mistake


# %% trust


@dataclass(kw_only=True, eq=False)
class IsBehind(Triple[Clash, TrustChange]):
    """
    Whether a clash between two systems is part of why one is trusted more now.
    """

    clash: Clash
    """
    The clash.
    """

    change: TrustChange
    """
    The change of trust.
    """

    @property
    def subject(self) -> Clash:
        return self.clash

    @property
    def object(self) -> TrustChange:
        return self.change

    def __call__(self) -> bool:
        return self.clash in self.change.clashes


@dataclass(kw_only=True, eq=False)
class IsUndone(YesOrNo):
    """
    Whether somebody has taken back a change of trust.
    """

    about = "change"
    change: TrustChange
    """
    The change of trust.
    """

    @property
    def said(self) -> bool:
        return self.change.is_undone


# %% where something is from


@dataclass(kw_only=True, eq=False)
class ComesFrom(Triple[Value, Value]):
    """
    Whether what somebody goes by is from there in the first place, however many have
    handed it on.
    """

    value: Value
    """
    What somebody goes by.
    """

    origin: Value
    """
    Where it may be from.
    """

    @property
    def subject(self) -> Value:
        return self.value

    @property
    def object(self) -> Value:
        return self.origin

    def __call__(self) -> bool:
        return any(each is self.origin for each in self.value.origins)


@dataclass(kw_only=True, eq=False)
class IsFromExperience(YesOrNo):
    """
    Whether a decision or a reading was worked out in an earlier step that was similar,
    and nobody was asked now.
    """

    about = "statement"
    statement: Decision | Reading
    """
    The decision or reading.
    """

    @property
    def said(self) -> bool:
        return self.statement.is_known


@dataclass(kw_only=True, eq=False)
class LinksTo(Triple[Known | Structure, Structure]):
    """
    Whether one gets from something that is kept to a certain object by going along the
    links, however many there are in between.
    """

    known: Known | Structure
    """
    What is kept.
    """

    structure: Structure
    """
    What one may get to.
    """

    @property
    def subject(self) -> Known | Structure:
        return self.known

    @property
    def object(self) -> Structure:
        return self.structure

    def __call__(self) -> bool:
        return any(
            each == self.structure
            for _, linked in self.known.links
            for each in linked.everything
        )
