"""
Tests of the force-dynamic view of an action: the slice a model writes, the rules the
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
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.force_dynamic_queries import (
    ForceDynamicQueries,
)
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
from llm_reasoner.general_knowledge.description_tools import DescriptionResultKey
from llm_reasoner.general_knowledge.force_dynamic_tools import (
    ForceDynamicResultKey,
    ForceDynamicToolCatalogue,
    ForceDynamicToolFile,
    ListForceDynamics,
    ListForceDynamicShifts,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
    Resultant,
    StrengthRelation,
    Tendency,
)
from llm_reasoner.ontology.vocabulary.generated.pouring.pouring_action import (
    PouringManipulatorRole,
    PouringSourceRole,
    PouringThemeRole,
)
from llm_reasoner.ontology.vocabulary.terms import TermName

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_force_dynamics import PatternName, force_dynamics_statement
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
    :return: A pouring with its phase view written by hand and the force-dynamic view
        written into the same stereotype by a model stating it.
    """
    phases = PouringPhaseView(stereotype=stated_pouring(profiles))
    writer_stating(profiles, suite, [force_dynamics_statement()]).write(
        stereotype=phases.stereotype, description_slice=DescriptionViews.force_dynamics
    )
    return phases


@pytest.fixture(scope="module")
def queries(view: PouringPhaseView) -> ForceDynamicQueries:
    return ForceDynamicQueries(stereotype=view.stereotype)


@pytest.fixture(scope="module")
def patterns(view: PouringPhaseView) -> dict[PatternName, ForceDynamicDescription]:
    """
    :return: The patterns of the view, by the names the statement gave them.
    """
    named = view.stereotype.fragments_by_identifier()
    return {name: named[name] for name in PatternName}


def pattern_named(statement: dict, name: PatternName) -> dict:
    """
    :return: The entry of the statement for the pattern of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == name
    ]
    return entry


def member_name(member) -> str:
    """
    :return: The name a tool writes a member of an enumeration by.
    """
    return TermName(iri=member.value).local_name


# %% the slice and its rules
class TestForceDynamicsSlice:
    """
    What a model is asked for the force-dynamic view, and what it is held to.
    """

    def test_the_view_puts_its_patterns_among_the_perspectives(self):
        force_dynamics = DescriptionViews.force_dynamics

        assert force_dynamics.name == ViewName.FORCE_DYNAMICS
        assert [
            (part.description_field, part.required_classes)
            for part in force_dynamics.parts
        ] == [(DescriptionFieldOfView.PERSPECTIVE, (ForceDynamicDescription,))]

    def test_a_view_that_holds_becomes_part_of_the_description(self, view, patterns):
        stated = [
            perspective
            for perspective in view.stereotype.description.has_perspective
            if isinstance(perspective, ForceDynamicDescription)
        ]

        assert stated == list(patterns.values())
        held_back = patterns[PatternName.LIQUID_HELD_BACK]
        assert held_back.agonist.entity is view.material
        assert (held_back.agonist.tendency, held_back.described_result) == (
            Tendency.TOWARD_MOTION,
            Resultant.REST,
        )
        assert view.stereotype.identifier(fragment=held_back.agonist) == (
            f"{PatternName.LIQUID_HELD_BACK}_agonist"
        )

    @pytest.mark.parametrize(
        "field_name, value",
        [
            ("described_result", Resultant.MOTION.name),
            ("relative_strength", StrengthRelation.AGONIST_STRONGER.name),
        ],
    )
    def test_a_result_that_does_not_follow_from_who_prevails_is_refused(
        self, profiles, suite, field_name, value
    ):
        statement = copy.deepcopy(force_dynamics_statement())
        pattern_named(statement, PatternName.LIQUID_HELD_BACK)[field_name] = value

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer_stating(profiles, suite, [statement], max_repairs=0).write(
                stereotype=stated_pouring(profiles),
                description_slice=DescriptionViews.force_dynamics,
            )

        (problem,) = refused.value.last_rejection.problems
        assert PatternName.LIQUID_HELD_BACK in problem
        assert "ResultFollowsStrengthShape" in problem

    def test_a_thing_opposing_itself_is_refused(self, profiles, suite):
        statement = copy.deepcopy(force_dynamics_statement())
        held_up = pattern_named(statement, PatternName.SOURCE_HELD_UP)
        held_up["antagonist"]["entity"] = held_up["agonist"]["entity"]

        with pytest.raises(AnswerRepairsExhausted) as refused:
            writer_stating(profiles, suite, [statement], max_repairs=0).write(
                stereotype=stated_pouring(profiles),
                description_slice=DescriptionViews.force_dynamics,
            )

        assert any(
            "OpposingEntitiesShape" in problem and PatternName.SOURCE_HELD_UP in problem
            for problem in refused.value.last_rejection.problems
        )


# %% the questions
class TestForceDynamicQueries:
    """
    The competency questions of the force-dynamic view.
    """

    def test_the_patterns_are_those_the_view_states(self, queries, patterns):
        assert queries.patterns() == list(patterns.values())

    def test_the_patterns_of_a_phase_are_those_holding_in_it(
        self, queries, patterns, view
    ):
        assert queries.patterns_at(phase=view.pouring) == [
            patterns[PatternName.LIQUID_LET_GO],
            patterns[PatternName.SOURCE_HELD_UP],
        ]
        assert queries.patterns_at(phase=view.given_up) == []

    def test_what_is_said_of_a_thing_is_found_by_it_as_the_agonist(
        self, queries, patterns, view
    ):
        assert queries.patterns_about(agonist=view.material) == [
            patterns[PatternName.LIQUID_HELD_BACK],
            patterns[PatternName.LIQUID_LET_GO],
        ]
        assert queries.patterns_about(agonist=view.manipulator) == []

    def test_what_a_thing_holds_back_is_found_by_it_as_the_antagonist(
        self, queries, patterns, view
    ):
        assert queries.patterns_opposed_by(antagonist=view.manipulator) == [
            patterns[PatternName.SOURCE_HELD_UP]
        ]

    def test_the_patterns_ending_in_motion_are_found_by_the_result(
        self, queries, patterns
    ):
        assert queries.patterns_resulting_in(result=Resultant.MOTION) == [
            patterns[PatternName.LIQUID_LET_GO]
        ]

    def test_an_opposition_turns_over_at_the_events_between_its_phases(
        self, queries, patterns, view
    ):
        let_go, held_again = queries.shifts()

        assert (let_go.boundary, let_go.earlier, let_go.later) == (
            view.flow_starts,
            patterns[PatternName.LIQUID_HELD_BACK],
            patterns[PatternName.LIQUID_LET_GO],
        )
        assert (held_again.boundary, held_again.earlier, held_again.later) == (
            view.flow_ends,
            patterns[PatternName.LIQUID_LET_GO],
            patterns[PatternName.LIQUID_HELD_BACK],
        )


# %% the tools
class TestForceDynamicTools:
    """
    The tools a model reads the force-dynamic view by.
    """

    @pytest.fixture
    def phase_statement(self, profiles, view) -> dict:
        return copy.deepcopy(view.statement(vocabulary=profiles.queries.vocabulary))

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

    def test_there_is_one_tool_per_definition_file(self, tmp_path, profiles, suite):
        tools = ForceDynamicToolCatalogue(
            knowledge=self.knowledge(tmp_path, profiles, suite, [])
        ).tools()

        assert [tool.definition_file for tool in tools] == list(ForceDynamicToolFile)
        assert [tool.definition.name for tool in tools] == [
            tool_file.stem for tool_file in ForceDynamicToolFile
        ]

    def test_a_pattern_comes_with_its_participants_who_prevails_and_its_phases(
        self, tmp_path, profiles, suite, view, patterns
    ):
        knowledge = self.knowledge(
            tmp_path, profiles, suite, [force_dynamics_statement()]
        )

        answered = ListForceDynamics(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        held_up = answered.content[ForceDynamicResultKey.PATTERNS][2]
        stated = patterns[PatternName.SOURCE_HELD_UP]
        phases = held_up.pop(ForceDynamicResultKey.PHASES)
        assert held_up == {
            GradedValueKey.VALUE: member_name(Resultant.REST),
            GradedValueKey.GRADE: EvidenceGrade.GENERATED.value,
            ForceDynamicResultKey.LABEL: stated.label,
            ForceDynamicResultKey.AGONIST: {
                ForceDynamicResultKey.ENTITY: PouringSourceRole.__name__,
                ForceDynamicResultKey.TENDENCY: member_name(Tendency.TOWARD_MOTION),
            },
            ForceDynamicResultKey.ANTAGONIST: {
                ForceDynamicResultKey.ENTITY: PouringManipulatorRole.__name__,
                ForceDynamicResultKey.TENDENCY: member_name(Tendency.TOWARD_REST),
            },
            ForceDynamicResultKey.PREVAILS: member_name(
                StrengthRelation.ANTAGONIST_STRONGER
            ),
            ForceDynamicResultKey.HOLDS_WHEN: None,
        }
        assert sorted(phases) == sorted(
            view.stereotype.identifier(fragment=phase) for phase in view.phases_in_order
        )
        assert answered.content[DescriptionResultKey.STATED_BY] == (
            ScriptedToolClient().identity
        )

    def test_the_turns_come_with_the_event_marking_each_and_both_sides(
        self, tmp_path, profiles, suite, phase_statement, view
    ):
        knowledge = self.knowledge(
            tmp_path, profiles, suite, [phase_statement, force_dynamics_statement()]
        )

        answered = ListForceDynamicShifts(profiles=profiles, knowledge=knowledge).run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        let_go, held_again = answered.content[ForceDynamicResultKey.SHIFTS]
        assert (let_go[GradedValueKey.VALUE], held_again[GradedValueKey.VALUE]) == (
            member_name(view.flow_starts.event_kind),
            member_name(view.flow_ends.event_kind),
        )
        assert let_go[ForceDynamicResultKey.AGONIST] == PouringThemeRole.__name__
        assert (
            let_go[ForceDynamicResultKey.BEFORE][ForceDynamicResultKey.RESULT],
            let_go[ForceDynamicResultKey.AFTER][ForceDynamicResultKey.RESULT],
        ) == (member_name(Resultant.REST), member_name(Resultant.MOTION))
        assert let_go[ForceDynamicResultKey.BEFORE][
            ForceDynamicResultKey.OPPOSED_BY
        ] == (PouringSourceRole.__name__)
        assert [
            written.slice_name for written in knowledge.store.records()[-1].slices
        ] == [
            ViewName.PHASES,
            ViewName.FORCE_DYNAMICS,
        ]

    @pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"),
        reason="asks a live model, which needs a key",
    )
    def test_a_live_model_writes_the_force_dynamics_of_a_pouring(self, profiles, suite):
        pouring = stated_pouring(profiles)
        writer = SliceWriter(
            profiles=profiles,
            client=AnthropicClient(model="claude-sonnet-5-5"),
            suite=suite,
            max_repairs=3,
        )

        writer.write(
            stereotype=pouring, description_slice=DescriptionViews.force_dynamics
        )

        assert suite.assess(stereotype=pouring).faults == []
        assert ForceDynamicQueries(stereotype=pouring).patterns()
