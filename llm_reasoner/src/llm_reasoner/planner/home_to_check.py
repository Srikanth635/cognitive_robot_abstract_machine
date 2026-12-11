"""
A home as the planner asks it, and how far a condition holds in it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.home_kinds import HomeKinds


# %% the outcome of a condition
class ConditionOutcome(StrEnum):
    """
    What asking a home whether a condition holds comes to.
    """

    HOLDS = "holds"
    """
    The condition holds.
    """

    DOES_NOT_HOLD = "does_not_hold"
    """
    The condition does not hold.
    """

    CANNOT_BE_JUDGED = "cannot_be_judged"
    """
    The home cannot tell: a relation has no computation, or a thing is not there.
    """

    @property
    def opposite(self) -> ConditionOutcome:
        """
        The outcome of the condition saying the contrary.
        """
        return {
            ConditionOutcome.HOLDS: ConditionOutcome.DOES_NOT_HOLD,
            ConditionOutcome.DOES_NOT_HOLD: ConditionOutcome.HOLDS,
            ConditionOutcome.CANNOT_BE_JUDGED: ConditionOutcome.CANNOT_BE_JUDGED,
        }[self]

    @classmethod
    def combine_all(cls, *, outcomes: Sequence[ConditionOutcome]) -> ConditionOutcome:
        """
        :param outcomes: The outcomes of conditions that all have to hold.
        :return: Whether they all hold: not when one does not, and it cannot be judged
            when none fails but one cannot be judged.
        """
        if cls.DOES_NOT_HOLD in outcomes:
            return cls.DOES_NOT_HOLD
        if cls.CANNOT_BE_JUDGED in outcomes:
            return cls.CANNOT_BE_JUDGED
        return cls.HOLDS

    @classmethod
    def combine_any(cls, *, outcomes: Sequence[ConditionOutcome]) -> ConditionOutcome:
        """
        :param outcomes: The outcomes of conditions of which one has to hold.
        :return: Whether one holds: yes when one does, and it cannot be judged when
            none holds but one cannot be judged.
        """
        if cls.HOLDS in outcomes:
            return cls.HOLDS
        if cls.CANNOT_BE_JUDGED in outcomes:
            return cls.CANNOT_BE_JUDGED
        return cls.DOES_NOT_HOLD


# %% the home asked
@dataclass(kw_only=True)
class HomeToCheck(ABC):
    """
    A home as the planner asks it: the kinds of thing it holds, which things it holds of
    a kind, and whether a relation holds of given things now.
    """

    @abstractmethod
    def kinds(self) -> HomeKinds:
        """
        :return: Every kind of thing the home holds, named as :meth:`things_of_kind`
            is asked for it.
        """

    @abstractmethod
    def things_of_kind(self, *, kind: str) -> list[str]:
        """
        :param kind: The name the home gives a kind of thing.
        :return: The names of the things of that kind, in an order that stays the same.
        """

    @abstractmethod
    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        """
        :param relation: A relation.
        :param things: The names of the things asked about, in the order of the
            relation's arguments.
        :return: Whether the relation holds of the things now.
        """
