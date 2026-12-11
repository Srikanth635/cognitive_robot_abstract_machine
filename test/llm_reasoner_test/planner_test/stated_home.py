"""
A home that holds exactly the things and the facts a test states, as the check of how
far an activity is done asks a home.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.home_to_check import ConditionOutcome, HomeToCheck
from llm_reasoner.planner.home_kinds import HomeKinds


# %% a home of stated facts
@dataclass(kw_only=True)
class HomeOfStatedFacts(HomeToCheck):
    """
    A home that holds the things a test names and in which exactly the stated relations
    hold.
    """

    things_by_kind: dict[str, list[str]]
    """
    The things of each kind, by the kind's name.
    """

    facts: set[tuple[RelationDefinition, tuple[str, ...]]] = field(default_factory=set)
    """
    The relations that hold, each with the things it holds of in the order of its
    arguments.
    """

    unjudged: set[RelationDefinition] = field(default_factory=set)
    """
    The relations the home cannot judge.
    """

    def kinds(self) -> HomeKinds:
        return HomeKinds(
            count_by_kind={
                kind: len(things) for kind, things in self.things_by_kind.items()
            }
        )

    def things_of_kind(self, *, kind: str) -> list[str]:
        return list(self.things_by_kind.get(kind, []))

    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        if relation in self.unjudged:
            return ConditionOutcome.CANNOT_BE_JUDGED
        if (relation, tuple(things)) in self.facts:
            return ConditionOutcome.HOLDS
        return ConditionOutcome.DOES_NOT_HOLD
