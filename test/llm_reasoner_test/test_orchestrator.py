"""
Tests of the orchestrator: what it asks of its sub-agents and what it makes of their
answers.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import the, variable

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.orchestrator import AnsweredQuestion, Orchestrator
from llm_reasoner.questions import FindsIndividuals, IndividualsOfKind
from llm_reasoner.subagents import SubAgentName

from .orchestrator_mimics import SubAgentFindingGivenIndividuals
from .resolver_mimics import (
    ActionInheritingItsPlan,
    ActionWithADefaultChoice,
    CandidateBody,
    Side,
)
from .resolver_queries import open_slots, reflected, slot_path, tilt_query


# %% helpers
def orchestrator_over(*individuals: CandidateBody) -> Orchestrator:
    """
    :return: An orchestrator whose one sub-agent finds those individuals.
    """
    return Orchestrator(
        subagents=[SubAgentFindingGivenIndividuals(individuals=list(individuals))]
    )


def query_for_a_body(*candidates: CandidateBody):
    """
    :return: A query whose one open slot asks for a body among the candidates.
    """
    return the(ActionInheritingItsPlan)(
        source=variable(CandidateBody, list(candidates))
    )


# %% the sub-agents
def test_the_orchestrator_holds_by_default_the_subagents_needing_nothing():
    names = [subagent.name for subagent in Orchestrator().subagents]
    assert names == [
        name for name in SubAgentName if name is not SubAgentName.BELIEF_STATE
    ]


def test_no_subagent_held_by_default_finds_individuals():
    assert not any(
        isinstance(subagent, FindsIndividuals) for subagent in Orchestrator().subagents
    )


# %% slots asking for an individual
class TestIndividualSlots:
    def test_a_slot_with_one_candidate_found_is_resolved(self, jug):
        orchestrator = orchestrator_over(jug)
        query = query_for_a_body(jug)
        assert orchestrator.slot_assignments(slots=reflected(query)) == [
            {slot_path(ActionInheritingItsPlan, "source"): jug}
        ]

    def test_candidates_the_subagents_do_not_find_are_left_out(self, jug, pot):
        orchestrator = orchestrator_over(jug)
        (assignment,) = orchestrator.slot_assignments(
            slots=reflected(query_for_a_body(jug, pot))
        )
        assert assignment[slot_path(ActionInheritingItsPlan, "source")] is jug

    def test_individuals_found_that_are_no_candidates_are_left_out(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot)
        (assignment,) = orchestrator.slot_assignments(
            slots=reflected(query_for_a_body(pot))
        )
        assert assignment[slot_path(ActionInheritingItsPlan, "source")] is pot

    def test_a_slot_with_several_candidates_found_stays_open_naming_them(
        self, jug, pot
    ):
        orchestrator = orchestrator_over(jug, pot)
        (subagent,) = orchestrator.subagents
        with pytest.raises(OpenSlotsUnresolved) as raised:
            orchestrator.slot_assignments(slots=reflected(query_for_a_body(jug, pot)))
        assert raised.value.remaining_candidates == {
            slot_path(ActionInheritingItsPlan, "source"): [
                subagent.handles.handle_of(individual=body) for body in (jug, pot)
            ]
        }

    def test_a_slot_none_of_whose_candidates_is_found_stays_open(self, jug, pot):
        with pytest.raises(OpenSlotsUnresolved) as raised:
            orchestrator_over(pot).slot_assignments(
                slots=reflected(query_for_a_body(jug))
            )
        assert raised.value.remaining_candidates == {
            slot_path(ActionInheritingItsPlan, "source"): []
        }

    def test_a_slot_stays_open_when_no_subagent_finds_individuals(self, jug):
        orchestrator = Orchestrator()
        with pytest.raises(OpenSlotsUnresolved) as raised:
            orchestrator.slot_assignments(slots=reflected(query_for_a_body(jug)))
        assert raised.value.remaining_candidates == {
            slot_path(ActionInheritingItsPlan, "source"): []
        }
        assert raised.value.subagent_names == [
            subagent.name for subagent in orchestrator.subagents
        ]


# %% slots asking for a value
class TestValueSlots:
    def test_a_slot_asking_for_a_value_stays_open(self, jug):
        query = tilt_query(jug)
        with pytest.raises(OpenSlotsUnresolved) as raised:
            orchestrator_over(jug).slot_assignments(slots=reflected(query))
        _, angle = open_slots(query)
        assert raised.value.remaining_candidates == {angle.path: []}

    def test_only_the_open_slots_are_named(self, jug):
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=Side.LEFT, depth=...
        )
        with pytest.raises(OpenSlotsUnresolved) as raised:
            orchestrator_over(jug).slot_assignments(slots=reflected(query))
        assert raised.value.slot_paths == [slot_path(ActionWithADefaultChoice, "depth")]


# %% what was asked
def test_every_question_asked_is_kept_with_its_answer(jug):
    orchestrator = orchestrator_over(jug)
    (subagent,) = orchestrator.subagents
    orchestrator.slot_assignments(slots=reflected(query_for_a_body(jug)))
    question = IndividualsOfKind(kind=CandidateBody)
    assert orchestrator.answered_questions == [
        AnsweredQuestion(
            question=question,
            answer=subagent.find_individuals(question=question),
            subagent_name=subagent.name,
        )
    ]
