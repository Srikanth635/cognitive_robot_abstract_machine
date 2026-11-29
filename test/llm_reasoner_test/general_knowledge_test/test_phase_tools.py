"""
Tests of the tools a model reads the phase view of an action by: the phases and their
sub-goals, what is sensed, the comparison with the ontologies, and what is still open.
"""

from __future__ import annotations

import copy
import os

import pytest

from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotypes
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import ViewName
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.exceptions import (
    ActionWithoutProfile,
    PhaseNotOfAction,
)
from llm_reasoner.general_knowledge.description_tool_catalogue import (
    DescriptionToolCatalogue,
)
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionResultKey,
    DescriptionToolFile,
    ListOpenDescriptionParts,
)
from llm_reasoner.general_knowledge.phase_tools import (
    ComparePhaseEvents,
    DescribePhase,
    ListActionPhases,
    ListPhaseSensing,
    PhaseInputKey,
    PhaseResultKey,
    PhaseToolCatalogue,
    PhaseToolFile,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.subagent import GeneralKnowledgeSubAgent
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeToolCatalogue,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    EventBoundarySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.pouring.pouring_action import (
    PouringDestinationRole,
    PouringSourceRole,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    FailedTerminalPhase,
    FailureTransition,
    PhaseStructure,
    RecoveryTransition,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolErrorKey

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_phase_view import PouringPhaseView
from .tested_slices import statement_turn


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture(scope="module")
def reference(profiles: ActionProfiles) -> PouringPhaseView:
    return PouringPhaseView(
        stereotype=ActionStereotypes(profiles=profiles).stated_stereotype(
            action_class_name=ActionName.POURING
        )
    )


@pytest.fixture
def statement(profiles: ActionProfiles, reference: PouringPhaseView) -> dict:
    """
    :return: The phase view written by hand, as a model would state it.
    """
    return copy.deepcopy(reference.statement(vocabulary=profiles.queries.vocabulary))


def knowledge_stating(
    profiles: ActionProfiles, suite: StereotypeSuite, directory, statements: list[dict]
) -> DescriptionKnowledge:
    """
    :return: Knowledge keeping its descriptions in the directory, over a model that
        states those statements, one per asking.
    """
    return DescriptionKnowledge(
        writer=SliceWriter(
            profiles=profiles,
            client=ScriptedToolClient(
                turns=[statement_turn(stated) for stated in statements]
            ),
            suite=suite,
        ),
        store=DescriptionStore(
            directory=directory, vocabulary=profiles.queries.vocabulary
        ),
    )


@pytest.fixture
def knowledge(tmp_path, profiles, suite, statement) -> DescriptionKnowledge:
    """
    :return: Knowledge over a model stating the phase view once.
    """
    return knowledge_stating(profiles, suite, tmp_path, [statement])


def asked(tool_class: type, knowledge: DescriptionKnowledge, **inputs) -> dict:
    """
    :return: What a tool of the class answers about a pouring.
    """
    outcome = tool_class(profiles=knowledge.writer.profiles, knowledge=knowledge).run(
        arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING, **inputs}
    )
    assert not outcome.is_error
    return outcome.content


def graded(value) -> dict:
    """
    :return: A value as a tool states what a model wrote.
    """
    return {
        GradedValueKey.VALUE: value,
        GradedValueKey.GRADE: EvidenceGrade.GENERATED.value,
    }


def kind_name(event_kind: DetectedEventKind) -> str:
    """
    :return: The name a tool writes a kind of event by.
    """
    return TermName(iri=event_kind.value).local_name


# %% the phases and their sub-goals
class TestListActionPhases:
    def test_the_phases_come_in_order_each_graded_as_a_models_statement(
        self, knowledge, reference
    ):
        answered = asked(ListActionPhases, knowledge)

        assert [
            {key: phase[key] for key in GradedValueKey if key in phase}
            for phase in answered[PhaseResultKey.PHASES]
        ] == [
            graded(reference.stereotype.identifier(fragment=phase))
            for phase in reference.phases_in_order
        ]
        assert answered[DescriptionResultKey.STATED_BY] == ScriptedToolClient().identity

    def test_a_phase_comes_with_the_event_it_ends_at(self, knowledge, reference):
        tilting = asked(ListActionPhases, knowledge)[PhaseResultKey.PHASES][1]

        assert tilting[PhaseResultKey.ENDS_AT] == {
            **graded(kind_name(reference.flow_starts.event_kind)),
            PhaseResultKey.HAPPENS_TO: PouringSourceRole.__name__,
            PhaseResultKey.INVOLVES: [PouringDestinationRole.__name__],
            PhaseResultKey.LABEL: reference.flow_starts.label,
            PhaseResultKey.NEXT: reference.stereotype.identifier(
                fragment=reference.pouring
            ),
        }

    def test_the_last_phase_ends_at_no_event_and_the_final_phases_are_named(
        self, knowledge, reference
    ):
        answered = asked(ListActionPhases, knowledge)

        assert answered[PhaseResultKey.PHASES][-1][PhaseResultKey.ENDS_AT] is None
        assert [
            (final[GradedValueKey.VALUE], final[PhaseResultKey.KIND])
            for final in answered[PhaseResultKey.FINAL_PHASES]
        ] == [
            (
                reference.stereotype.identifier(fragment=reference.withdrawing),
                type(reference.withdrawing).__name__,
            ),
            ("given_up", FailedTerminalPhase.__name__),
        ]

    def test_the_view_is_written_once_for_every_tool_asking(self, knowledge):
        asked(ListActionPhases, knowledge)
        asked(ListPhaseSensing, knowledge)
        asked(ComparePhaseEvents, knowledge)

        assert len(knowledge.writer.client.messages_seen) == 1
        assert len(knowledge.store.records()) == 1


# %% one phase
class TestDescribePhase:
    def test_the_conditions_of_a_phase_are_put_into_words(self, knowledge, reference):
        wording = DescriptionWording(stereotype=reference.stereotype)
        name = reference.stereotype.identifier(fragment=reference.pouring)

        answered = asked(DescribePhase, knowledge, **{PhaseInputKey.PHASE: name})

        assert answered[PhaseResultKey.PHASE] == name
        assert answered[PhaseResultKey.EXIT_CONDITION] == graded(
            wording.condition(stated=reference.pouring.exit_condition)
        )
        assert answered[PhaseResultKey.INVARIANT_CONDITIONS] == [
            graded(wording.condition(stated=held))
            for held in reference.pouring.invariant_condition
        ]
        (outcome,) = answered[PhaseResultKey.EXPECTED_OUTCOMES]
        assert outcome[PhaseResultKey.AFTER] == graded(
            wording.condition(stated=reference.material_moved.after_condition)
        )

    def test_a_condition_names_things_by_their_roles_and_quantities_by_name(
        self, reference
    ):
        wording = DescriptionWording(stereotype=reference.stereotype)

        assert wording.condition(stated=reference.flow_starts.guard_condition) == (
            "FlowingOutOf(material: PouringThemeRole, source: PouringSourceRole)"
        )
        assert wording.condition(stated=reference.pouring.exit_condition) == (
            "DeliveredAmount >= TargetAmount"
        )
        assert wording.condition(stated=reference.flow_ends.guard_condition) == (
            "not (FlowingOutOf(material: PouringThemeRole, source: PouringSourceRole))"
        )
        assert wording.condition(
            stated=reference.material_moved.before_condition
        ).endswith("[PreState]")

    def test_the_ways_out_of_a_phase_are_its_event_and_its_failure(
        self, knowledge, reference
    ):
        name = reference.stereotype.identifier(fragment=reference.pouring)

        answered = asked(DescribePhase, knowledge, **{PhaseInputKey.PHASE: name})

        assert sorted(
            (way[PhaseResultKey.KIND], way[GradedValueKey.VALUE])
            for way in answered[PhaseResultKey.WAYS_OUT]
        ) == sorted(
            [
                (
                    EventBoundarySpecification.__name__,
                    reference.stereotype.identifier(fragment=reference.returning),
                ),
                (FailureTransition.__name__, "given_up"),
            ]
        )
        assert [
            begun[GradedValueKey.VALUE] for begun in answered[PhaseResultKey.BEGINS_AT]
        ] == [kind_name(reference.flow_starts.event_kind)]

    def test_a_phase_the_description_does_not_hold_is_an_error_naming_its_phases(
        self, knowledge, profiles
    ):
        outcome = DescribePhase(profiles=profiles, knowledge=knowledge).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                PhaseInputKey.PHASE: "Stirring",
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == PhaseNotOfAction.__name__


# %% what is sensed
class TestListPhaseSensing:
    def test_a_monitored_event_comes_with_what_is_sensed_and_predicted(
        self, knowledge, reference
    ):
        wording = DescriptionWording(stereotype=reference.stereotype)

        flow_start, flow_end = asked(ListPhaseSensing, knowledge)[PhaseResultKey.EVENTS]

        assert (flow_start[PhaseResultKey.EVENT], flow_end[PhaseResultKey.EVENT]) == (
            kind_name(reference.flow_starts.event_kind),
            kind_name(reference.flow_ends.event_kind),
        )
        seeing, feeling = flow_start[PhaseResultKey.EXPECTATIONS]
        assert seeing == {
            **graded(
                wording.condition(stated=reference.seeing_the_stream.expected_condition)
            ),
            PhaseResultKey.MODALITIES: ["Visual"],
            PhaseResultKey.LABEL: reference.seeing_the_stream.label,
            PhaseResultKey.PREDICTED_FROM: [
                wording.quantity(parameter=quantity)
                for quantity in reference.seeing_the_stream.prediction_basis
            ],
        }
        assert feeling[PhaseResultKey.MODALITIES] == ["ForceTorque"]

    def test_a_mismatch_comes_with_what_counts_as_one_and_what_it_leads_to(
        self, knowledge, reference
    ):
        flow_start, flow_end = asked(ListPhaseSensing, knowledge)[PhaseResultKey.EVENTS]

        (recovery,) = flow_start[PhaseResultKey.MISMATCH][PhaseResultKey.LEADS_TO]
        (failure,) = flow_end[PhaseResultKey.MISMATCH][PhaseResultKey.LEADS_TO]

        assert (recovery[PhaseResultKey.KIND], recovery[GradedValueKey.VALUE]) == (
            RecoveryTransition.__name__,
            reference.stereotype.identifier(fragment=reference.tilting),
        )
        assert recovery[PhaseResultKey.GUARD] == "PouringTiltAngle < MaximumTiltAngle"
        assert failure[PhaseResultKey.KIND] == FailureTransition.__name__
        assert len(flow_start[PhaseResultKey.MISMATCH][PhaseResultKey.CRITERIA]) == 1

    def test_the_events_nothing_is_sensed_at_are_listed_apart(
        self, knowledge, reference
    ):
        unmonitored = asked(ListPhaseSensing, knowledge)[
            PhaseResultKey.UNMONITORED_EVENTS
        ]

        assert [event[GradedValueKey.VALUE] for event in unmonitored] == [
            kind_name(reference.tilt_starts.event_kind),
            kind_name(reference.tilt_ends.event_kind),
        ]


# %% the comparison with the ontologies
class TestComparePhaseEvents:
    def test_each_phase_comes_with_the_event_the_ontologies_state_for_its_kind(
        self, knowledge, reference
    ):
        compared = asked(ComparePhaseEvents, knowledge)[PhaseResultKey.PHASES]

        assert [phase[PhaseResultKey.STATED_BY_ONTOLOGIES] for phase in compared] == [
            kind_name(phase.has_phase_kind.ending_event_kind)
            for phase in reference.phases_in_order
        ]

    def test_a_view_stating_the_ontologies_events_agrees_with_them(self, knowledge):
        compared = asked(ComparePhaseEvents, knowledge)[PhaseResultKey.PHASES]

        assert [phase[PhaseResultKey.AGREE] for phase in compared] == [
            True,
            True,
            True,
            True,
            None,
        ]
        assert compared[-1][PhaseResultKey.STATED_BY_MODEL] is None

    def test_a_view_stating_another_event_is_reported_to_differ(
        self, tmp_path, profiles, suite, statement
    ):
        (flow_ends,) = [
            entry
            for entry in statement[FragmentKey.FRAGMENTS]
            if entry[FragmentKey.IDENTIFIER] == "flow_ends"
        ]
        flow_ends["event_kind"] = DetectedEventKind.ROTATION_STARTED.name
        knowledge = knowledge_stating(profiles, suite, tmp_path, [statement])

        steady_pour = asked(ComparePhaseEvents, knowledge)[PhaseResultKey.PHASES][2]

        assert steady_pour[PhaseResultKey.STATED_BY_MODEL] == graded(
            kind_name(DetectedEventKind.ROTATION_STARTED)
        )
        assert steady_pour[PhaseResultKey.AGREE] is False


# %% what is still open
class TestListOpenDescriptionParts:
    def test_before_any_view_is_written_the_phase_view_is_open_and_no_model_asked(
        self, tmp_path, profiles, suite
    ):
        knowledge = knowledge_stating(profiles, suite, tmp_path, [])

        answered = asked(ListOpenDescriptionParts, knowledge)

        assert answered[DescriptionResultKey.WRITTEN_VIEWS] == []
        assert {
            DescriptionResultKey.FIELD: "has_phase_structure",
            DescriptionResultKey.NEEDS: PhaseStructure.__name__,
        } in answered[DescriptionResultKey.OPEN_PARTS]
        assert knowledge.writer.client.messages_seen == []

    def test_a_written_view_is_named_and_its_parts_are_no_longer_open(self, knowledge):
        asked(ListActionPhases, knowledge)

        answered = asked(ListOpenDescriptionParts, knowledge)

        assert answered[DescriptionResultKey.WRITTEN_VIEWS] == [
            {
                DescriptionResultKey.VIEW: ViewName.PHASES,
                DescriptionResultKey.STATED_BY: ScriptedToolClient().identity,
            }
        ]
        assert PhaseStructure.__name__ not in [
            part[DescriptionResultKey.NEEDS]
            for part in answered[DescriptionResultKey.OPEN_PARTS]
        ]

    def test_a_kept_part_breaking_a_rule_is_named_with_the_rule(
        self, knowledge, reference, suite
    ):
        asked(ListActionPhases, knowledge)
        nothing_broken = asked(ListOpenDescriptionParts, knowledge)
        kept = knowledge.current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )
        named = kept.stereotype.fragments_by_identifier()
        guard = reference.stereotype.identifier(
            fragment=reference.tilting_further.guard_condition
        )
        (compared,) = named[guard].has_expression
        compared.right_operand.parameter = named[
            TermName(iri=ParameterDefinition.WRIST_TORQUE.value).local_name
        ]
        knowledge.store.put(description=kept)
        (fault,) = suite.assess(stereotype=kept.stereotype).faults

        answered = asked(ListOpenDescriptionParts, knowledge)

        assert nothing_broken[DescriptionResultKey.BROKEN_RULES] == []
        assert answered[DescriptionResultKey.BROKEN_RULES] == [
            {
                DescriptionResultKey.RULE: fault.rule,
                DescriptionResultKey.PART: kept.stereotype.identifier(
                    fragment=fault.fragment
                ),
                DescriptionResultKey.REASON: fault.reason,
            }
        ]


# %% the catalogue and the sub-agent
class TestPhaseToolCatalogue:
    def test_there_is_one_tool_per_definition_file(self, knowledge):
        tools = PhaseToolCatalogue(knowledge=knowledge).tools()

        assert [tool.definition_file for tool in tools] == list(PhaseToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in PhaseToolFile
        ]

    def test_an_action_without_a_profile_is_an_error_asking_no_model(
        self, knowledge, profiles
    ):
        outcome = ListActionPhases(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.UNDESCRIBED}
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == ActionWithoutProfile.__name__
        assert knowledge.writer.client.messages_seen == []

    def test_given_the_knowledge_the_subagent_also_has_the_tools_reading_it(
        self, knowledge, profiles
    ):
        subagent = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=ScriptedToolClient(),
            description_knowledge=knowledge,
        )
        offered = [tool.definition.name for tool in subagent.tools]

        assert offered == [
            tool.definition.name
            for tool in (
                *GeneralKnowledgeToolCatalogue(profiles=profiles).tools(),
                *DescriptionToolCatalogue(knowledge=knowledge).tools(),
            )
        ]
        assert set(offered) >= {
            tool.definition.name
            for tool in PhaseToolCatalogue(knowledge=knowledge).tools()
        } | {DescriptionToolFile.LIST_OPEN_DESCRIPTION_PARTS.stem}

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_subagent_answers_how_a_pouring_is_controlled(
        self, tmp_path, profiles, suite
    ):
        model = "claude-sonnet-5-5"
        subagent = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=AnthropicClient(model=model),
            description_knowledge=DescriptionKnowledge(
                writer=SliceWriter(
                    profiles=profiles,
                    client=AnthropicClient(model=model),
                    suite=suite,
                    max_repairs=3,
                ),
                store=DescriptionStore(
                    directory=tmp_path, vocabulary=profiles.queries.vocabulary
                ),
            ),
        )

        answer = subagent.ask(
            question="Which phases does a PouringAction go through, and what event "
            "ends each of them?"
        )

        assert answer.findings
        assert {finding.grade for finding in answer.findings} >= {
            EvidenceGrade.GENERATED
        }
