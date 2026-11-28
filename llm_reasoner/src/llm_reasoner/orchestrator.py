"""
The orchestrator: the one agent a resolution asks, which decides what to ask of which
sub-agent and gathers what they find.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.questions import (
    Answer,
    FindsIndividuals,
    IndividualsOfKind,
    NamedIndividual,
    Question,
)
from llm_reasoner.resolver.reflection import Slot, SlotKind
from llm_reasoner.subagents import (
    DocumentsSubAgent,
    EpisodicMemorySubAgent,
    GeneralKnowledgeSubAgent,
    InnerWorldSubAgent,
    SubAgent,
    SubAgentName,
)


# %% what was asked
@dataclass(frozen=True, kw_only=True)
class AnsweredQuestion:
    """
    One question the orchestrator asked, with the answer and who gave it.
    """

    question: Question
    """
    What was asked.
    """

    answer: Answer
    """
    What was answered.
    """

    subagent_name: SubAgentName
    """
    The sub-agent that answered.
    """


# %% the orchestrator
@dataclass(kw_only=True)
class Orchestrator:
    """
    Resolves what a query leaves open by asking the sub-agents below it, so that every
    value rests on a subsystem rather than on a model's guess.

    .. note:: So far it resolves only a slot asking for an individual of which its
        sub-agents find exactly one; any other open slot is refused.
    """

    subagents: list[SubAgent] = field(
        default_factory=lambda: [
            GeneralKnowledgeSubAgent(),
            InnerWorldSubAgent(),
            EpisodicMemorySubAgent(),
            DocumentsSubAgent(),
        ]
    )
    """
    The sub-agents the orchestrator may ask, by default those needing nothing to be
    made.
    """

    answered_questions: list[AnsweredQuestion] = field(default_factory=list, init=False)
    """
    Every question asked so far with its answer, in order.
    """

    def slot_assignments(self, *, slots: list[Slot]) -> list[dict[str, Any]]:
        """
        :param slots: Every reflected slot of the query, given and open.
        :return: The values of the open slots by access path, one mapping per resolved
            designator, best first.
        :raises OpenSlotsUnresolved: When a slot is left for which the sub-agents find
            no single value.
        """
        found = {
            slot.path: self._candidates_found(slot=slot)
            for slot in slots
            if slot.is_open
        }
        undecided = {
            path: candidates
            for path, candidates in found.items()
            if len(candidates) != 1
        }
        if undecided:
            raise OpenSlotsUnresolved(
                remaining_candidates={
                    path: [candidate.handle for candidate in candidates]
                    for path, candidates in undecided.items()
                },
                subagent_names=[subagent.name for subagent in self.subagents],
            )
        return [{path: candidates[0].individual for path, candidates in found.items()}]

    def _candidates_found(self, *, slot: Slot) -> list[NamedIndividual]:
        """
        :param slot: An open slot.
        :return: The candidates of a slot asking for an individual that the sub-agents
            find, each once, in the order they are found; none for any other slot.
        """
        if slot.kind is not SlotKind.REFERENT:
            return []
        found = {
            id(named.individual): named
            for kind in slot.decodable_types
            for named in self._individuals_found(kind=kind)
        }
        return [
            named
            for named in found.values()
            if any(named.individual is candidate for candidate in slot.candidates)
        ]

    def _individuals_found(self, *, kind: type) -> list[NamedIndividual]:
        """
        :param kind: A kind of individual.
        :return: The individuals of the kind found by every sub-agent that finds
            individuals, each question and answer kept.
        """
        question = IndividualsOfKind(kind=kind)
        found: list[NamedIndividual] = []
        for subagent in self.subagents:
            if not isinstance(subagent, FindsIndividuals):
                continue
            answer = subagent.find_individuals(question=question)
            self.answered_questions.append(
                AnsweredQuestion(
                    question=question, answer=answer, subagent_name=subagent.name
                )
            )
            found.extend(answer.individuals)
        return found
