"""
Tests of the causal view of an action: the slice a model writes, the rules the
ontologies hold it to, the questions asked of it, and the tools a model reads it by.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.causal_tools import (
    CausalResultKey,
    CausalToolCatalogue,
    CausalToolFile,
    ListCausalLinks,
    ListEventCauses,
    ListSuppressedEffects,
)
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    CausalModel,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import TermName

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement, quantity_name
from .pouring_phase_view import PouringPhaseView
from .tested_slices import statement_turn


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


def stated_pouring(profiles: ActionProfiles) -> ActionStereotype:
    """
    :return: A new stereotype of a pouring holding what the ontologies state.
    """
    return ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )


def writer_stating(
    profiles: ActionProfiles, suite: StereotypeSuite, statements: list[dict], **options
) -> SliceWriter:
    """
    :return: A writer whose model states those statements, one per asking.
    """
    return SliceWriter(
        profiles=profiles,
        client=ScriptedToolClient(
            turns=[statement_turn(stated) for stated in statements]
        ),
        suite=suite,
        **options,
    )


@pytest.fixture(scope="module")
def view(profiles: ActionProfiles, suite: StereotypeSuite) -> PouringPhaseView:
    """
    :return: A pouring with its phase view written by hand and the causal view written
        into the same stereotype by a model stating it.
    """
    phases = PouringPhaseView(stereotype=stated_pouring(profiles))
    writer_stating(profiles, suite, [causal_statement()]).write(
        stereotype=phases.stereotype, description_slice=DescriptionViews.causal_model
    )
    return phases


@pytest.fixture(scope="module")
def queries(view: PouringPhaseView) -> CausalQueries:
    return CausalQueries(stereotype=view.stereotype)


@pytest.fixture(scope="module")
def links(view: PouringPhaseView) -> dict[CausalName, CausalLink]:
    """
    :return: The links of the view, by the names the statement gave them.
    """
    named = view.stereotype.fragments_by_identifier()
    return {
        name: named[name]
        for name in (
            CausalName.TILT_STARTS_FLOW,
            CausalName.FLOW_FILLS_DESTINATION,
            CausalName.OVERTILT_SPILLS,
        )
    }


def entry_named(statement: dict, name: CausalName) -> dict:
    """
    :return: The entry of the statement for the fragment of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == name
    ]
    return entry


def refusal_of(profiles, suite, statement) -> list[str]:
    """
    :return: Why the statement is refused, with no repair allowed.
    """
    with pytest.raises(AnswerRepairsExhausted) as refused:
        writer_stating(profiles, suite, [statement], max_repairs=0).write(
            stereotype=stated_pouring(profiles),
            description_slice=DescriptionViews.causal_model,
        )
    return refused.value.last_rejection.problems


# %% the slice and its rules
class TestCausalSlice:
    """
    What a model is asked for the causal view, and what it is held to.
    """

    def test_the_view_gives_the_description_its_causal_model(self):
        causal_model = DescriptionViews.causal_model

        assert causal_model.name == ViewName.CAUSAL_MODEL
        assert [
            (part.description_field, part.required_classes)
            for part in causal_model.parts
        ] == [(DescriptionFieldOfView.CAUSAL_MODEL, (CausalModel,))]

    def test_a_view_that_holds_becomes_part_of_the_description(self, view, links):
        (model,) = view.stereotype.description.has_causal_model

        assert model.has_link == list(links.values())
        assert links[CausalName.TILT_STARTS_FLOW].precedes_link == [
            links[CausalName.FLOW_FILLS_DESTINATION]
        ]
        assert links[CausalName.TILT_STARTS_FLOW].applies_during == [view.tilting]

    def test_a_link_whose_effect_is_its_own_cause_is_refused(self, profiles, suite):
        statement = copy.deepcopy(causal_statement())
        spilling = entry_named(statement, CausalName.OVERTILT_SPILLS)
        spilling["antecedent"][FragmentKey.IDENTIFIER] = "too_far"
        spilling["consequent"] = "too_far"

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "DistinctCauseAndEffectShape" in problem
            and CausalName.OVERTILT_SPILLS in problem
            for problem in problems
        )

    def test_a_chain_leading_back_to_where_it_started_is_refused(self, profiles, suite):
        statement = copy.deepcopy(causal_statement())
        entry_named(statement, CausalName.FLOW_FILLS_DESTINATION)["precedes_link"] = [
            CausalName.TILT_STARTS_FLOW
        ]

        problems = refusal_of(profiles, suite, statement)

        assert any("AcyclicChainShape" in problem for problem in problems)

    def test_a_suppression_of_a_link_outside_the_model_is_refused(
        self, profiles, suite
    ):
        statement = copy.deepcopy(causal_statement())
        entry_named(statement, CausalName.MODEL)["has_link"].remove(
            CausalName.OVERTILT_SPILLS
        )

        problems = refusal_of(profiles, suite, statement)

        assert any(
            "SuppressionWithinModelShape" in problem and CausalName.MODEL in problem
            for problem in problems
        )


# %% the questions
class TestCausalQueries:
    """
    The competency questions of the causal view.
    """

    def test_the_links_are_those_the_view_states(self, queries, links):
        assert queries.links() == list(links.values())

    def test_the_links_of_a_phase_are_those_applying_during_it(
        self, queries, links, view
    ):
        assert queries.links_during(phase=view.pouring) == [
            links[CausalName.FLOW_FILLS_DESTINATION],
            links[CausalName.OVERTILT_SPILLS],
        ]

    def test_what_follows_from_a_link_is_its_chain(self, queries, links):
        assert queries.chain_from(link=links[CausalName.TILT_STARTS_FLOW]) == [
            links[CausalName.FLOW_FILLS_DESTINATION]
        ]
        assert queries.chain_from(link=links[CausalName.OVERTILT_SPILLS]) == []

    def test_the_chains_start_at_the_links_nothing_precedes(self, queries, links):
        assert queries.starting_links() == [
            links[CausalName.TILT_STARTS_FLOW],
            links[CausalName.OVERTILT_SPILLS],
        ]

    def test_an_effect_depends_on_the_quantities_its_cause_compares(
        self, queries, links
    ):
        depended_on = queries.cause_quantities(link=links[CausalName.TILT_STARTS_FLOW])

        assert [parameter.has_parameter_definition for parameter in depended_on] == [
            ParameterDefinition.POURING_TILT_ANGLE,
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
        ]

    def test_what_brings_an_event_about_is_found_by_the_condition_it_ends_in(
        self, queries, links, view
    ):
        assert queries.links_bringing_about(
            effect=view.flow_starts.guard_condition
        ) == [links[CausalName.TILT_STARTS_FLOW]]
        assert queries.links_bringing_about(effect=view.tilt_ends.guard_condition) == []

    def test_the_effects_kept_from_coming_about_are_the_suppressed_links(
        self, queries, links
    ):
        (suppression,) = queries.suppressions()

        assert suppression.suppressed_link is links[CausalName.OVERTILT_SPILLS]


# %% the tools
class TestCausalTools:
    """
    The tools a model reads the causal view by.
    """

    def knowledge(self, tmp_path, profiles, suite, statements) -> DescriptionKnowledge:
        """
        :return: Knowledge over a model stating those statements, one per asking.
        """
        return DescriptionKnowledge(
            writer=writer_stating(profiles, suite, statements),
            store=DescriptionStore(
                directory=tmp_path, vocabulary=profiles.queries.vocabulary
            ),
        )

    def asked(self, tool_class, knowledge) -> dict:
        """
        :return: What a tool of the class answers about a pouring.
        """
        outcome = tool_class(
            profiles=knowledge.writer.profiles, knowledge=knowledge
        ).run(arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING})
        assert not outcome.is_error
        return outcome.content

    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = CausalToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(CausalToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in CausalToolFile
        ]

    def test_a_link_comes_with_its_cause_its_mechanism_and_what_it_depends_on(
        self, tmp_path, profiles, suite, view, links
    ):
        wording = DescriptionWording(stereotype=view.stereotype)
        stated = links[CausalName.TILT_STARTS_FLOW]

        answered = self.asked(
            ListCausalLinks,
            self.knowledge(tmp_path, profiles, suite, [causal_statement()]),
        )

        starting_flow = answered[CausalResultKey.LINKS][0]
        assert starting_flow[GradedValueKey.VALUE] == wording.condition(
            stated=stated.consequent
        )
        assert starting_flow[GradedValueKey.GRADE] == EvidenceGrade.GENERATED.value
        assert starting_flow[CausalResultKey.CAUSE] == wording.condition(
            stated=stated.antecedent
        )
        assert starting_flow[CausalResultKey.MECHANISM] == {
            CausalResultKey.LABEL: stated.mechanism.label,
            CausalResultKey.ASSUMPTIONS: [stated.mechanism.assumption[0].label],
            CausalResultKey.APPLIES_WHEN: [stated.mechanism.has_applicability[0].label],
        }
        assert starting_flow[CausalResultKey.DEPENDS_ON] == [
            {
                CausalResultKey.QUANTITY: quantity_name(
                    ParameterDefinition.POURING_TILT_ANGLE
                ),
                CausalResultKey.PYTHON_FIELD: (
                    ParameterDefinition.POURING_TILT_ANGLE.field_links[
                        0
                    ].field.python_field_name
                ),
            },
            {
                CausalResultKey.QUANTITY: quantity_name(
                    ParameterDefinition.FLOW_ONSET_TILT_ANGLE
                ),
                CausalResultKey.PYTHON_FIELD: None,
            },
        ]
        assert starting_flow[CausalResultKey.LEADS_ON_TO] == [
            wording.condition(
                stated=links[CausalName.FLOW_FILLS_DESTINATION].consequent
            )
        ]
        assert len(answered[CausalResultKey.CHAIN_STARTS]) == 2

    def test_an_event_comes_with_the_links_bringing_it_about(
        self, tmp_path, profiles, suite, view, links
    ):
        knowledge = self.knowledge(
            tmp_path,
            profiles,
            suite,
            [
                copy.deepcopy(view.statement(vocabulary=profiles.queries.vocabulary)),
                causal_statement(),
            ],
        )

        events = self.asked(ListEventCauses, knowledge)[CausalResultKey.EVENTS]

        by_event = {event[GradedValueKey.VALUE]: event for event in events}
        flow_started = by_event[
            TermName(iri=view.flow_starts.event_kind.value).local_name
        ]
        assert [
            causing[CausalResultKey.LABEL]
            for causing in flow_started[CausalResultKey.BROUGHT_ABOUT_BY]
        ] == [links[CausalName.TILT_STARTS_FLOW].label]
        assert [len(event[CausalResultKey.BROUGHT_ABOUT_BY]) for event in events] == [
            0,
            1,
            0,
            0,
        ]

    def test_a_suppressed_effect_comes_with_what_is_done_against_it(
        self, tmp_path, profiles, suite, view, links
    ):
        wording = DescriptionWording(stereotype=view.stereotype)
        named = view.stereotype.fragments_by_identifier()

        (suppressed,) = self.asked(
            ListSuppressedEffects,
            self.knowledge(tmp_path, profiles, suite, [causal_statement()]),
        )[CausalResultKey.SUPPRESSIONS]

        assert suppressed[GradedValueKey.VALUE] == wording.condition(
            stated=links[CausalName.OVERTILT_SPILLS].consequent
        )
        assert suppressed[CausalResultKey.INTERVENTION] == (
            named[CausalName.WITHIN_TILT].intervention.label
        )
        assert suppressed[CausalResultKey.INTENDED_AFTER] == (
            "SpillAmount <= SpillTolerance"
        )

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_causal_model_of_a_pouring(self, profiles, suite):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring, description_slice=DescriptionViews.causal_model
        )

        assert suite.assess(stereotype=pouring).faults == []
        assert CausalQueries(stereotype=pouring).links()
