"""
What can be asked of causal models and situations in a query, in the same form as CRAM's own predicates::

    cause, effect = variable(CausalVariable, pouring.variables), variable(CausalVariable, pouring.outcomes)
    set_of(cause, effect).where(Causes(cause=cause, effect=effect), CanBeChosen(variable=cause))

What is asked about two things at once is a ``Triple`` of KRROOD, as ``SupportedBy`` is in CRAM.  ``Causes`` is about the action in general, and ``IsCauseOf`` about one particular time.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import NotKnown, YesOrNo
from krrood.entity_query_language.predicate import Triple

from kr_systems.knowledge_systems.causal.causal_model import CausalVariable
from kr_systems.knowledge_systems.causal.questions import plain
from kr_systems.knowledge_systems.causal.situations import ActualCause, Change, Fact, Situation
from kr_systems.knowledge_systems.causal.words import Known, Role


@dataclass(kw_only=True, eq=False)
class Causes(Triple[CausalVariable, CausalVariable]):
    """
    Whether to set one variable can change another, also by way of others.  It is about the action in general, so the two can come from a model that was asked for twice.
    """

    cause: CausalVariable
    effect: CausalVariable

    @property
    def subject(self) -> CausalVariable:
        return self.cause

    @property
    def object(self) -> CausalVariable:
        return self.effect

    def __call__(self) -> bool:
        return self.cause.model.says_the_same(other=self.effect.model) and self.cause.model.equations.acts_on(self.cause.name, self.effect.name)


@dataclass(kw_only=True, eq=False)
class DirectlyCauses(Causes):
    """Whether one variable acts on another without any other in between."""

    def __call__(self) -> bool:
        return self.cause.model.says_the_same(other=self.effect.model) and self.cause.name in {each.name for each in self.effect.causes}


@dataclass(kw_only=True, eq=False)
class IsCalled(YesOrNo):
    """Whether a variable has a name, which can be written as in code, such as ``tilt_speed`` for "tilt speed"."""

    about: typing.ClassVar[str] = "variable"
    """The field that says what it is asked about."""
    variable: CausalVariable
    """What is asked about."""
    name: str
    """What it may be called."""

    @property
    def said(self) -> bool:
        """Whether it is the name, however it is written."""
        return self.variable.name == plain(self.name)


@dataclass(kw_only=True, eq=False)
class IsCauseOf(Triple[Fact, Fact]):
    """Whether one fact caused another this time, alone or together with others."""

    cause: Fact
    effect: Fact

    @property
    def subject(self) -> Fact:
        return self.cause

    @property
    def object(self) -> Fact:
        return self.effect

    def __call__(self) -> bool:
        if self.cause.situation is not self.effect.situation:
            return False
        return any(self.cause is each for found in self.effect.causes for each in found.facts)


@dataclass(kw_only=True, eq=False)
class Prevents(Triple[Change, Fact]):
    """Whether something would not have been so with a change."""

    change: Change
    effect: Fact

    @property
    def subject(self) -> Change:
        return self.change

    @property
    def object(self) -> Fact:
        return self.effect

    def __call__(self) -> bool:
        return self.change.before is self.effect.situation and self.change.prevents(self.effect)


@dataclass(kw_only=True, eq=False)
class IsEnough(YesOrNo):
    """Whether every outcome would be as wanted with a change."""

    about: typing.ClassVar[str] = "change"
    change: Change

    @property
    def said(self) -> bool:
        return self.change.is_enough


@dataclass(kw_only=True, eq=False)
class IsSafe(YesOrNo):
    """Whether every outcome would be as wanted with a change, also if what nobody has seen is not as usual."""

    about: typing.ClassVar[str] = "change"
    change: Change

    @property
    def said(self) -> bool:
        return self.change.is_safe


@dataclass(kw_only=True, eq=False)
class IsWorthFindingOut(YesOrNo):
    """Whether a fact is only assumed, and it would go wrong if that were not so."""

    about: typing.ClassVar[str] = "fact"
    fact: Fact

    @property
    def said(self) -> bool:
        return any(each.fact is self.fact for each in self.fact.situation.open_questions)


@dataclass(kw_only=True, eq=False)
class CanBeChosen(YesOrNo):
    """Whether whoever acts can set a variable."""

    about: typing.ClassVar[str] = "variable"
    variable: CausalVariable

    @property
    def said(self) -> bool:
        return self.variable.role is Role.CHOSEN


@dataclass(kw_only=True, eq=False)
class IsUnusual(YesOrNo):
    """Whether a fact, or something about a cause, is not as usual."""

    about: typing.ClassVar[str] = "fact"
    fact: Fact | ActualCause

    @property
    def said(self) -> bool:
        return self.fact.is_unusual


@dataclass(kw_only=True, eq=False)
class IsWanted(YesOrNo):
    """
    Whether an outcome is as wanted, seen or only expected, which :class:`IsObserved` tells apart.

    It is ``None`` for what nobody cares about, so ``IsWanted(fact=fact) == False`` finds what went wrong, and ``not_`` finds also what is no outcome.
    """

    about: typing.ClassVar[str] = "fact"
    fact: Fact

    @property
    def said(self) -> bool | None:
        return self.fact.is_wanted


@dataclass(kw_only=True, eq=False)
class IsObserved(YesOrNo):
    """Whether somebody has seen that a fact is so, and it was not only worked out or assumed."""

    about: typing.ClassVar[str] = "fact"
    fact: Fact

    @property
    def said(self) -> bool:
        return self.fact.known is Known.OBSERVED


@dataclass(kw_only=True, eq=False)
class WentWell(YesOrNo):
    """Whether an action was seen to go well.  ``None`` if nobody saw all of its outcomes, and none that was bad."""

    about: typing.ClassVar[str] = "situation"
    situation: Situation

    @property
    def said(self) -> bool | NotKnown:
        return self.situation.went_well
