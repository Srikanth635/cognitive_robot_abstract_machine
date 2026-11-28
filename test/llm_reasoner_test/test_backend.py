"""
Tests of the backend krrood evaluates a query with: it hands the open slots to its
orchestrator and answers with the instances that meet the query's conditions.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import an, the, variable

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.resolver.exceptions import (
    NoCandidateReferents,
    ReferentSlotHasNoDomain,
)
from llm_reasoner.subagents import SubAgentName

from .orchestrator_mimics import OrchestratorAnsweringAsScripted
from .resolver_mimics import (
    ActionWithANestedDescription,
    ActionWithBodyAndValueSlots,
    CandidateBody,
    Grip,
)
from .resolver_queries import declared_field, open_slots, slot_path, tilt_query


# %% helpers
def backend_resolving_with(*assignments: dict) -> LanguageModelBackend:
    """
    :return: A backend whose orchestrator resolves every query with those assignments.
    """
    return LanguageModelBackend(
        orchestrator=OrchestratorAnsweringAsScripted(assignments=list(assignments))
    )


def tilt_assignment(body: CandidateBody, angle: float) -> dict:
    """
    :return: The values of a tilting action's open slots, by access path.
    """
    return {
        slot_path(ActionWithBodyAndValueSlots, "source"): body,
        slot_path(ActionWithBodyAndValueSlots, "angle"): angle,
    }


# %% what the orchestrator resolves
class TestResolutionThroughTheOrchestrator:
    def test_the_open_slots_are_handed_to_the_orchestrator(self, jug):
        backend = backend_resolving_with(tilt_assignment(jug, 1.2))
        query = tilt_query(jug)
        list(query.evaluate(backend=backend))
        (slots,) = backend.orchestrator.slots_asked_about
        assert [slot.path for slot in slots] == [
            slot.path for slot in open_slots(query)
        ]

    def test_an_instance_is_constructed_from_the_values_the_orchestrator_gives(
        self, jug
    ):
        angle = 1.2
        backend = backend_resolving_with(tilt_assignment(jug, angle))
        (action,) = tilt_query(jug).evaluate(backend=backend)
        assert (action.source, action.angle) == (jug, angle)

    def test_every_assignment_becomes_an_instance(self, jug):
        angles = [1.2, 0.4]
        backend = backend_resolving_with(
            *(tilt_assignment(jug, angle) for angle in angles)
        )
        query = an(ActionWithBodyAndValueSlots)(
            source=variable(CandidateBody, [jug]), angle=...
        )
        actions = list(query.evaluate(backend=backend))
        assert [action.angle for action in actions] == angles

    def test_an_instance_breaking_the_querys_condition_is_left_out(self, jug):
        kept, left_out = 0.4, 1.2
        backend = backend_resolving_with(
            tilt_assignment(jug, left_out), tilt_assignment(jug, kept)
        )
        query = an(ActionWithBodyAndValueSlots)(
            source=variable(CandidateBody, [jug]), angle=...
        )
        query.where(query._variable_.angle < (kept + left_out) / 2)
        actions = list(query.evaluate(backend=backend))
        assert [action.angle for action in actions] == [kept]

    def test_a_value_inside_a_nested_description_is_given_by_its_path(self):
        force = 7.5
        backend = backend_resolving_with(
            {slot_path(ActionWithANestedDescription, "grip", "force"): force}
        )
        query = the(ActionWithANestedDescription)(grip=the(Grip)(force=...))
        (action,) = query.evaluate(backend=backend)
        assert action.grip.force == force


# %% what needs no orchestrator
class TestQueriesLeavingNothingOpen:
    def test_the_instance_is_constructed_without_asking_the_orchestrator(self, jug):
        angle = declared_field(ActionWithBodyAndValueSlots, "angle").default
        backend = backend_resolving_with()
        query = the(ActionWithBodyAndValueSlots)(source=jug, angle=angle)
        (action,) = query.evaluate(backend=backend)
        assert (action.source, action.angle) == (jug, angle)
        assert backend.orchestrator.slots_asked_about == []

    def test_an_instance_breaking_the_querys_condition_yields_nothing(self, jug):
        angle = declared_field(ActionWithBodyAndValueSlots, "angle").default
        query = an(ActionWithBodyAndValueSlots)(source=jug, angle=angle)
        query.where(query._variable_.angle > angle)
        assert list(query.evaluate(backend=backend_resolving_with())) == []


# %% what the backend refuses
class TestRefusedQueries:
    def test_open_slots_are_refused_while_no_subagent_resolves_them(self, jug):
        query = tilt_query(jug)
        with pytest.raises(OpenSlotsUnresolved) as raised:
            list(query.evaluate(backend=LanguageModelBackend()))
        assert raised.value.slot_paths == [slot.path for slot in open_slots(query)]
        assert raised.value.subagent_names == list(SubAgentName)

    def test_a_slot_asking_for_an_individual_needs_something_to_choose_from(self):
        query = the(ActionWithBodyAndValueSlots)(source=..., angle=...)
        with pytest.raises(ReferentSlotHasNoDomain) as raised:
            list(query.evaluate(backend=backend_resolving_with()))
        assert raised.value.slot_path == slot_path(
            ActionWithBodyAndValueSlots, "source"
        )

    def test_a_slot_whose_candidates_are_none_is_refused(self):
        with pytest.raises(NoCandidateReferents) as raised:
            list(tilt_query().evaluate(backend=backend_resolving_with()))
        assert raised.value.type_name == CandidateBody.__name__
