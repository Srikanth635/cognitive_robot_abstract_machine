"""
Tests of the failure and recovery view of an action: the slice a model writes, the rules
the ontologies hold it to, the questions asked of it, and the tools a model reads it by.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.failure_queries import FailureQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.failure_tools import (
    FailureResultKey,
    FailureToolCatalogue,
    FailureToolFile,
    ListActionFailures,
    ListFailureRecoveries,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.planning.failure_diagnosis import (
    FailureKind,
    FailureProfile,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, TermName

from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement, quantity_name
from .pouring_failures import FailureName
from .pouring_force_dynamics import phase_name
from .pouring_phase_view import PouringPhaseView
from .pouring_views import (
    failures_resuming,
    phases_with_causes,
    phases_with_causes_and_failures,
)
from .tested_slices import (
    entry_named,
    refusal_problems,
    stated_pouring,
    writer_stating,
)


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture(scope="module")
def view(profiles: ActionProfiles, suite: StereotypeSuite) -> PouringPhaseView:
    return phases_with_causes_and_failures(profiles, suite)


@pytest.fixture(scope="module")
def named(view: PouringPhaseView) -> dict[str, DescriptionEntity]:
    """
    :return: Every fragment of the pouring, by the name it was given.
    """
    return view.stereotype.fragments_by_identifier()


@pytest.fixture(scope="module")
def queries(view: PouringPhaseView) -> FailureQueries:
    return FailureQueries(stereotype=view.stereotype)


def refusal_of(profiles, suite, change) -> list[str]:
    """
    :param change: Changes the statement that holds together into one that does not.
    :return: Why the changed statement is refused, with no repair allowed.
    """
    phases = PouringPhaseView(stereotype=stated_pouring(profiles))
    statement = failures_resuming(phases)
    change(statement)
    return refusal_problems(
        profiles,
        suite,
        phases.stereotype,
        DescriptionViews.failure_and_recovery,
        statement,
    )


def same_fragments(found: list, expected: list) -> bool:
    """
    :return: Whether both hold the very same fragments, in whatever order.
    """
    return sorted(map(id, found)) == sorted(map(id, expected))


# %% the slice and its rules
class TestFailureSlice:
    """
    What a model is asked for the failures and recoveries, and what it is held to.
    """

    def test_the_view_fills_the_failure_profile(self):
        slice_of_view = DescriptionViews.failure_and_recovery

        assert slice_of_view.name == ViewName.FAILURE_AND_RECOVERY
        assert {
            part.description_field: part.required_classes
            for part in slice_of_view.parts
        } == {DescriptionFieldOfView.FAILURE_PROFILE: (FailureProfile,)}

    def test_a_view_that_holds_becomes_part_of_the_description(
        self, view, named, suite
    ):
        profile = named[FailureName.PROFILE]

        assert view.stereotype.description.has_failure_profile == [profile]
        assert same_fragments(
            profile.has_failure,
            [
                named[FailureName.SPILLED],
                named[FailureName.NO_FLOW],
                named[FailureName.DROPPED],
            ],
        )
        assert suite.assess(stereotype=view.stereotype).faults == []

    def test_a_recovery_refers_to_what_the_description_holds_already(self, view, named):
        tilt_further = named[FailureName.TILT_FURTHER]

        assert tilt_further.resumes_through is view.tilting_further
        assert tilt_further.retry_budget is view.parameter(
            quantity=ParameterDefinition.RETRY_BUDGET
        )
        assert named[FailureName.NO_FLOW].may_occur_during == [view.tilting]

    def test_a_hypothesis_is_associated_with_the_causal_link_explaining_it(self, named):
        association = named[FailureName.OVERTILT_EXPLAINED]
        link = named[CausalName.OVERTILT_SPILLS]

        assert named[FailureName.PROFILE].has_causal_association == [association]
        assert association.hypothesis is named[FailureName.OVERTILTED]
        assert association.causal_link is link
        assert named[FailureName.OVERTILTED].candidate_cause is link.antecedent

    def test_an_association_with_a_hypothesis_of_another_cause_is_refused(
        self, profiles, suite
    ):
        phases = phases_with_causes(profiles, suite)
        statement = failures_resuming(phases)
        entry_named(statement, FailureName.OVERTILT_EXPLAINED)["hypothesis"] = (
            FailureName.OVERFILLED
        )

        problems = refusal_problems(
            profiles,
            suite,
            phases.stereotype,
            DescriptionViews.failure_and_recovery,
            statement,
        )

        assert any(
            "AssociationCauseShape" in problem
            and FailureName.OVERTILT_EXPLAINED in problem
            for problem in problems
        )

    def test_a_rival_named_by_one_hypothesis_is_a_rival_both_ways(self, named):
        assert named[FailureName.OVERFILLED].alternative_to == [
            named[FailureName.OVERTILTED]
        ]

    def test_a_recovery_of_a_failure_outside_the_profile_is_refused(
        self, profiles, suite
    ):
        def leave_out_of_profile(statement: dict) -> None:
            entry_named(statement, FailureName.PROFILE)["has_failure"].remove(
                FailureName.NO_FLOW
            )

        problems = refusal_of(profiles, suite, leave_out_of_profile)

        assert any(
            "ProfileHoldsItsPartsShape" in problem and FailureName.PROFILE in problem
            for problem in problems
        )

    def test_rival_hypotheses_explaining_no_failure_in_common_are_refused(
        self, profiles, suite
    ):
        def explain_another_failure(statement: dict) -> None:
            entry_named(statement, FailureName.OVERFILLED)["explains_failure"] = [
                FailureName.NO_FLOW
            ]

        problems = refusal_of(profiles, suite, explain_another_failure)

        assert any("AlternativeHypothesesShape" in problem for problem in problems)

    def test_a_recovery_leaving_a_phase_its_failure_does_not_occur_in_is_refused(
        self, profiles, suite
    ):
        def occur_while_pouring(statement: dict) -> None:
            entry_named(statement, FailureName.NO_FLOW)["may_occur_during"] = [
                phase_name(PhaseKind.STEADY_POUR)
            ]

        problems = refusal_of(profiles, suite, occur_while_pouring)

        assert any(
            "RecoveryLeavesFailurePhaseShape" in problem
            and FailureName.TILT_FURTHER in problem
            for problem in problems
        )


# %% the questions
class TestFailureQueries:
    """
    The questions asked of the failures and recoveries of a stereotype.
    """

    def test_the_failures_are_found_by_their_kind(self, queries, named):
        assert queries.failures_of_kind(failure_kind=FailureKind.SPILLAGE) == [
            named[FailureName.SPILLED]
        ]
        assert queries.failures_of_kind(failure_kind=FailureKind.COLLISION) == []

    def test_the_failures_are_found_by_the_phase_they_may_occur_during(
        self, queries, named, view
    ):
        assert same_fragments(
            queries.failures_occurring_during(phase=view.tilting),
            [named[FailureName.NO_FLOW], named[FailureName.DROPPED]],
        )
        assert queries.failures_occurring_during(phase=view.approaching) == []

    def test_a_failure_has_the_hypotheses_explaining_it(self, queries, named):
        assert same_fragments(
            queries.hypotheses_explaining(failure=named[FailureName.SPILLED]),
            [named[FailureName.OVERTILTED], named[FailureName.OVERFILLED]],
        )
        assert queries.hypotheses_explaining(failure=named[FailureName.DROPPED]) == []

    def test_a_hypothesis_has_the_associations_explaining_it(self, queries, named):
        assert queries.associations_explaining(
            hypothesis=named[FailureName.OVERTILTED]
        ) == [named[FailureName.OVERTILT_EXPLAINED]]
        assert (
            queries.associations_explaining(hypothesis=named[FailureName.OVERFILLED])
            == []
        )

    def test_a_failure_has_the_recoveries_addressing_it(self, queries, named):
        assert queries.recoveries_addressing(failure=named[FailureName.NO_FLOW]) == [
            named[FailureName.TILT_FURTHER]
        ]

    def test_a_failure_nothing_addresses_is_one_without_recovery(self, queries, named):
        assert queries.failures_without_recovery() == [named[FailureName.DROPPED]]

    def test_the_need_for_a_recovery_is_noticed_where_a_mismatch_leads_to_it(
        self, queries, named, view
    ):
        assert queries.control_points_triggering(
            recovery=named[FailureName.TILT_FURTHER]
        ) == [view.watching_flow_start]
        assert (
            queries.control_points_triggering(recovery=named[FailureName.TILT_BACK])
            == []
        )

    def test_a_proposed_cause_is_joined_with_the_causal_links_starting_from_it(
        self, view, named
    ):
        causal = CausalQueries(stereotype=view.stereotype)

        assert causal.links_caused_by(
            cause=named[FailureName.OVERTILTED].candidate_cause
        ) == [named[CausalName.OVERTILT_SPILLS]]
        assert (
            causal.links_caused_by(cause=named[FailureName.OVERFILLED].candidate_cause)
            == []
        )


# %% the tools
class TestFailureTools:
    """
    The tools a model reads the failures and recoveries by.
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

    def asked(self, tool_class, tmp_path, profiles, suite, view) -> dict:
        """
        :return: What a tool of the class answers about a pouring whose phase view,
            causal view and failures a model states in that order.
        """
        knowledge = self.knowledge(
            tmp_path,
            profiles,
            suite,
            [
                copy.deepcopy(view.statement(vocabulary=profiles.queries.vocabulary)),
                causal_statement(),
                failures_resuming(view),
            ],
        )
        outcome = tool_class(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )
        assert not outcome.is_error
        return outcome.content

    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = FailureToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(FailureToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in FailureToolFile
        ]

    def test_a_failure_comes_with_what_it_is_recognised_by_and_its_causes(
        self, tmp_path, profiles, suite, view, named
    ):
        wording = DescriptionWording(stereotype=view.stereotype)
        stated = named[FailureName.SPILLED]

        answered = self.asked(ListActionFailures, tmp_path, profiles, suite, view)

        by_label = {
            failure[FailureResultKey.LABEL]: failure
            for failure in answered[FailureResultKey.FAILURES]
        }
        spilled = by_label[stated.label]
        assert (
            spilled[GradedValueKey.VALUE]
            == TermName(iri=FailureKind.SPILLAGE.value).local_name
        )
        assert spilled[GradedValueKey.GRADE] == EvidenceGrade.GENERATED.value
        assert spilled[FailureResultKey.RECOGNISED_BY] == [
            wording.condition(stated=stated.detected_by[0])
        ]
        assert spilled[FailureResultKey.MAY_OCCUR_DURING] == [
            phase_name(PhaseKind.STEADY_POUR)
        ]
        assert spilled[FailureResultKey.RECOVERIES] == [
            named[FailureName.TILT_BACK].label
        ]
        causes = {
            cause[FailureResultKey.LABEL]: cause
            for cause in spilled[FailureResultKey.POSSIBLE_CAUSES]
        }
        assert set(causes) == {
            named[FailureName.OVERTILTED].label,
            named[FailureName.OVERFILLED].label,
        }
        overtilted = causes[named[FailureName.OVERTILTED].label]
        assert overtilted[GradedValueKey.VALUE] == wording.condition(
            stated=named[FailureName.OVERTILTED].candidate_cause
        )
        assert overtilted[FailureResultKey.ALTERNATIVES] == [
            named[FailureName.OVERFILLED].label
        ]
        assert overtilted[FailureResultKey.BRINGS_ABOUT] == [
            wording.condition(stated=named[CausalName.OVERTILT_SPILLS].consequent)
        ]
        link = named[CausalName.OVERTILT_SPILLS]
        assert overtilted[FailureResultKey.EXPLAINED_BY] == [
            {
                FailureResultKey.LINK: link.label,
                FailureResultKey.MECHANISM: link.mechanism.label,
                FailureResultKey.APPLIES_WHEN: (
                    named[FailureName.OVERTILT_EXPLAINED].has_applicability.label
                ),
            }
        ]
        assert (
            causes[named[FailureName.OVERFILLED].label][FailureResultKey.EXPLAINED_BY]
            == []
        )
        assert answered[FailureResultKey.WITHOUT_RECOVERY] == [
            named[FailureName.DROPPED].label
        ]

    def test_a_recovery_comes_with_where_the_action_goes_on_and_where_it_is_noticed(
        self, tmp_path, profiles, suite, view, named
    ):
        wording = DescriptionWording(stereotype=view.stereotype)
        stated = named[FailureName.TILT_FURTHER]
        tilting = phase_name(PhaseKind.TILT_TO_FLOW_ONSET)

        answered = self.asked(ListFailureRecoveries, tmp_path, profiles, suite, view)

        by_label = {
            recovery[GradedValueKey.VALUE]: recovery
            for recovery in answered[FailureResultKey.RECOVERIES]
        }
        tilt_further = by_label[stated.label]
        assert tilt_further[FailureResultKey.ADDRESSES] == [
            named[FailureName.NO_FLOW].label
        ]
        assert tilt_further[FailureResultKey.TRIED_WHEN] == wording.condition(
            stated=stated.guarded_by
        )
        assert tilt_further[FailureResultKey.BRINGS_BACK] == wording.condition(
            stated=stated.restores_condition
        )
        assert tilt_further[FailureResultKey.NEEDS] == [
            stated.requires_capability[0].label
        ]
        assert tilt_further[FailureResultKey.RETRY_BUDGET] == quantity_name(
            ParameterDefinition.RETRY_BUDGET
        )
        assert tilt_further[FailureResultKey.RESUMES] == {
            FailureResultKey.FROM_PHASE: tilting,
            FailureResultKey.TO_PHASE: tilting,
        }
        assert tilt_further[FailureResultKey.NOTICED_AT] == [
            {
                FailureResultKey.LABEL: view.watching_flow_start.label,
                FailureResultKey.PHASE: tilting,
            }
        ]
        tilt_back = by_label[named[FailureName.TILT_BACK].label]
        assert tilt_back[FailureResultKey.RESUMES] is None
        assert tilt_back[FailureResultKey.NOTICED_AT] == []
        assert tilt_back[FailureResultKey.RETRY_BUDGET] is None

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_failures_of_a_pouring(self, profiles, suite):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring,
            description_slice=DescriptionViews.failure_and_recovery,
        )

        assert suite.assess(stereotype=pouring).faults == []
        assert FailureQueries(stereotype=pouring).failures()
