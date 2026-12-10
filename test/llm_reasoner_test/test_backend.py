"""
Tests of the backend krrood evaluates a query with: it hands the open slots to its
orchestrator and answers with the instances that meet the query's conditions.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from krrood.entity_query_language.factories import an, the, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.reflection import SlotKind
from llm_reasoner.resolver.exceptions import (
    NoCandidateReferents,
    ReferentSlotHasNoDomain,
)

from .orchestrator_mimics import (
    OrchestratorAnsweringAsScripted,
    SubAgentStatingPlaces,
)
from .resolver_mimics import (
    ActionToAPlace,
    ActionWithADefaultChoice,
    ActionWithANestedDescription,
    ActionWithBodyAndValueSlots,
    CandidateBody,
    Grip,
    Place,
)
from .resolver_queries import (
    declared_field,
    defaulted_slots,
    open_slots,
    slot_path,
    tilt_query,
)
from .scripted_client import ScriptedToolClient
from .test_orchestrator import giving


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


def choice_query(*bodies: CandidateBody):
    """
    :return: A query for working on one of the bodies, its side and depth left to
        their defaults.
    """
    return the(ActionWithADefaultChoice)(source=variable(CandidateBody, list(bodies)))


def choice_path(attribute_name: str) -> str:
    """
    :return: The path of a field of the action working on one side of a body.
    """
    return slot_path(ActionWithADefaultChoice, attribute_name)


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

    def test_the_fields_left_to_their_defaults_are_handed_to_the_orchestrator(
        self, jug
    ):
        query = the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        backend = backend_resolving_with(
            {slot_path(ActionWithADefaultChoice, "source"): jug}
        )
        list(query.evaluate(backend=backend))
        (slots,) = backend.orchestrator.slots_asked_about
        assert [slot.path for slot in slots if not slot.is_open] == [
            slot.path for slot in defaulted_slots(query)
        ]

    def test_the_task_of_the_backend_is_handed_to_the_orchestrator(self, jug):
        task = Task(goal="Empty the jug into the pot.")
        backend = backend_resolving_with(tilt_assignment(jug, 1.2))
        backend.task = task
        list(tilt_query(jug).evaluate(backend=backend))
        assert backend.orchestrator.tasks_asked == [task]

    def test_the_individuals_a_condition_names_are_handed_to_the_orchestrator(
        self, jug, pot
    ):
        source = variable(CandidateBody, [jug, pot])
        query = the(ActionWithADefaultChoice)(source=source)
        query.where(source == jug)
        backend = backend_resolving_with(
            {slot_path(ActionWithADefaultChoice, "source"): jug}
        )
        list(query.evaluate(backend=backend))
        assert backend.orchestrator.individuals_named_asked == [[jug]]

    def test_a_query_without_conditions_hands_no_named_individual(self, jug):
        backend = backend_resolving_with(tilt_assignment(jug, 1.2))
        list(tilt_query(jug).evaluate(backend=backend))
        assert backend.orchestrator.individuals_named_asked == [[]]

    def test_a_backend_without_a_task_hands_none_to_the_orchestrator(self, jug):
        backend = backend_resolving_with(tilt_assignment(jug, 1.2))
        list(tilt_query(jug).evaluate(backend=backend))
        assert backend.orchestrator.tasks_asked == [None]

    def test_the_orchestrator_is_asked_with_the_query_in_words(self, jug):
        backend = backend_resolving_with(tilt_assignment(jug, 1.2))
        query = tilt_query(jug)
        list(query.evaluate(backend=backend))
        assert backend.orchestrator.requests_asked == [
            verbalize_expression(query, backend=backend)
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

    def test_a_default_the_orchestrator_replaces_is_given_to_the_instance(self, jug):
        depth = 0.3
        backend = backend_resolving_with(
            {choice_path("source"): jug, choice_path("depth"): depth}
        )
        (action,) = choice_query(jug).evaluate(backend=backend)
        assert (action.source, action.depth) == (jug, depth)

    def test_a_default_the_orchestrator_leaves_keeps_its_default(self, jug):
        backend = backend_resolving_with({choice_path("source"): jug})
        (action,) = choice_query(jug).evaluate(backend=backend)
        assert action.side == declared_field(ActionWithADefaultChoice, "side").default

    def test_an_instance_whose_replaced_default_breaks_the_condition_is_left_out(
        self, jug
    ):
        kept, left_out = 0.4, 1.2
        backend = backend_resolving_with(
            *(
                {choice_path("source"): jug, choice_path("depth"): depth}
                for depth in (left_out, kept)
            )
        )
        query = an(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        query.where(query._variable_.depth < (kept + left_out) / 2)
        actions = list(query.evaluate(backend=backend))
        assert [action.depth for action in actions] == [kept]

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
        paths = [slot.path for slot in open_slots(query)]
        orchestrator = Orchestrator(
            subagents=[],
            client=ScriptedToolClient(turns=[giving(unknown=tuple(paths))]),
        )
        with pytest.raises(OpenSlotsUnresolved) as raised:
            list(
                query.evaluate(backend=LanguageModelBackend(orchestrator=orchestrator))
            )
        assert raised.value.slot_paths == paths
        assert raised.value.subagent_names == []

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


# %% copies of what holds the backend
def test_a_copy_of_the_backend_is_the_backend_itself():
    backend = backend_resolving_with()
    assert deepcopy(backend) is backend
