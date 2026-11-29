"""
Tests of the comprehensive designator of an action: the whole description as one object,
in general and for requested kinds, with the origin of every part, with what is not
settled of it, and with the fields of the executed action it bears on.
"""

from __future__ import annotations

import pytest

from collections import Counter

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.designator import (
    ComprehensiveDesignators,
)
from llm_reasoner.general_knowledge.description.dynamical_model_queries import (
    DynamicalModelQueries,
)
from llm_reasoner.general_knowledge.description.exceptions import PartWithoutOrigin
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.joined_queries import JoinedQueries
from llm_reasoner.general_knowledge.description.stereotype_queries import (
    StereotypeQueries,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.view_agreement import ViewAgreement
from llm_reasoner.general_knowledge.description.view_askings import ViewAskings
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    ViewName,
)
from llm_reasoner.general_knowledge.designator_tools import (
    DescribeActionDesignator,
    DesignatorResultKey,
    DesignatorToolFile,
)
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionResultKey,
    SpecialisationInputKey,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.subagent import GeneralKnowledgeSubAgent
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementResultKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import FieldLinkKind, TermName
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_for_kinds import NarrowCausalName, narrow_causal_statement
from .pouring_causal_model import CausalName, causal_statement
from .pouring_dynamical_model import dynamical_model_statement
from .pouring_force_dynamics import phase_name
from .pouring_frame import AssumedKind, frame_statement
from .pouring_frame_for_kinds import (
    NarrowKind,
    narrow_frame_statement,
    weissbier_kinds,
)
from .test_specialisation import specialisations_stating
from .tested_slices import RoleName, entry_named, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture
def designators(tmp_path, profiles, suite) -> ComprehensiveDesignators:
    """
    :return: Designators holding the frame and the causal view, over a model stating
        both for a pouring and then what pouring weissbier changes of each.
    """
    return ComprehensiveDesignators(
        specialisations=specialisations_stating(
            tmp_path,
            profiles,
            suite,
            [
                frame_statement(),
                causal_statement(),
                narrow_frame_statement(),
                narrow_causal_statement(),
            ],
            general_views=(DescriptionViews.frame, DescriptionViews.causal_model),
        )
    )


# %% the designator of an action in general
class TestDesignatorInGeneral:
    """
    The designator of an action no kinds are named for.
    """

    def test_every_part_of_a_view_says_who_stated_it_and_how_it_is_backed(
        self, designators
    ):
        designator = designators.designator(action_class_name=ActionName.POURING)

        causes = designator.parts_of_view(view_name=ViewName.CAUSAL_MODEL)
        (written,) = [
            recorded
            for recorded in designator.kept.record.slices
            if recorded.slice_name == ViewName.CAUSAL_MODEL
        ]
        assert {part.part_name for part in causes} == set(written.stated_names)
        assert set(CausalName) <= {part.part_name for part in causes}
        assert {part.stated_by for part in causes} == {ScriptedToolClient().identity}
        assert {part.grade for part in causes} == {designator.kept.record.grade}

    def test_what_the_ontologies_state_of_the_action_is_graded_as_defined(
        self, designators
    ):
        designator = designators.designator(action_class_name=ActionName.POURING)

        defined = designator.parts_graded(grade=EvidenceGrade.DEFINED)
        description = designator.part_holding(
            fragment=designator.stereotype.description
        )
        assert description in defined
        assert {part.view_name for part in defined} == {None}
        assert {part.stated_by for part in defined} == {None}
        assert len(defined) + len(
            designator.parts_graded(grade=designator.kept.record.grade)
        ) == len(designator.parts)

    def test_nothing_is_added_by_kinds_where_none_are_named(self, designators):
        designator = designators.designator(action_class_name=ActionName.POURING)

        assert designator.requested_kinds is None
        assert designator.parts_added_by_kinds() == []
        assert len(designator.parts) == len(designator.stereotype.fragments)

    def test_a_slice_not_recording_what_it_stated_leaves_parts_without_origin(
        self, designators
    ):
        knowledge = designators.specialisations.knowledge
        kept = knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[DescriptionViews.frame, DescriptionViews.causal_model],
        )
        kept.record.slices[-1].stated_names.clear()
        knowledge.store.put(description=kept)

        with pytest.raises(PartWithoutOrigin):
            designators.designator(action_class_name=ActionName.POURING)


# %% the designator for requested kinds
class TestDesignatorForKinds:
    """
    The designator of an action for the kinds a request names.
    """

    def test_what_the_kinds_add_is_marked_and_belongs_to_its_view(self, designators):
        designator = designators.designator(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        added = {part.part_name: part for part in designator.parts_added_by_kinds()}
        assert set(NarrowCausalName) <= set(added)
        assert added[NarrowCausalName.FOAMING].view_name == ViewName.CAUSAL_MODEL
        assert added[NarrowCausalName.FOAMING] in designator.parts_of_view(
            view_name=ViewName.CAUSAL_MODEL
        )
        assert designator.requested_kinds == weissbier_kinds()

    def test_what_the_kinds_set_aside_is_no_part_of_the_designator(self, designators):
        designator = designators.designator(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        names = {part.part_name for part in designator.parts}
        assert CausalName.OVERTILT_SPILLS not in names
        assert CausalName.TILT_STARTS_FLOW in names
        labels = [
            link.label
            for link in CausalQueries(stereotype=designator.stereotype).links()
        ]
        named = designator.stereotype.fragments_by_identifier()
        assert named[NarrowCausalName.FOAMING].label in labels

    def test_a_designator_kept_whole_asks_no_model_again(self, designators):
        designators.designator(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )
        designators.designator(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )
        designators.designator(action_class_name=ActionName.POURING)

        client = designators.specialisations.knowledge.writer.client
        assert len(client.messages_seen) == 4


# %% what is not settled
class TestWhatIsNotSettled:
    """
    What a designator says of itself beyond its parts: what is open, what breaks a rule,
    where views disagree, and how far two askings agree.
    """

    @staticmethod
    def asked_twice(tmp_path, profiles, suite, designators, second: dict):
        """
        :return: The designators, given askings whose second asking of a view states
            that.
        """
        designators.view_askings = ViewAskings(
            knowledge=designators.specialisations.knowledge,
            second_writer=writer_stating(profiles, suite, [second]),
            second_store=DescriptionStore(
                directory=tmp_path / "second", vocabulary=profiles.queries.vocabulary
            ),
        )
        return designators

    def test_what_the_ontologies_require_and_is_not_stated_is_open(
        self, designators, suite
    ):
        designator = designators.designator(action_class_name=ActionName.POURING)

        assessed = suite.assess(stereotype=designator.stereotype)
        assert [(part.fragment, part.field_name) for part in designator.open_parts] == [
            (part.fragment, part.field_name) for part in assessed.open_parts
        ]
        assert DescriptionFieldOfView.GOAL in {
            part.field_name for part in designator.open_parts
        }
        assert designator.broken_rules == assessed.faults == []
        assert (
            designator.disagreements
            == ViewAgreement(stereotype=designator.stereotype).disagreements()
        )

    def test_nothing_is_said_of_askings_where_no_second_one_is_kept(
        self, tmp_path, profiles, suite, designators
    ):
        asked = self.asked_twice(
            tmp_path, profiles, suite, designators, causal_statement()
        )

        designator = asked.designator(action_class_name=ActionName.POURING)

        assert designator.asking_comparisons == []
        assert {part.stated_twice for part in designator.parts} == {None}
        assert asked.view_askings.second_writer.client.messages_seen == []

    def test_a_part_a_second_asking_states_otherwise_is_stated_only_once(
        self, tmp_path, profiles, suite, designators
    ):
        second = causal_statement()
        entry_named(second, CausalName.OVERTILT_SPILLS)["applies_during"] = [
            phase_name(PhaseKind.TILT_TO_FLOW_ONSET)
        ]
        asked = self.asked_twice(tmp_path, profiles, suite, designators, second)
        asked.designator(action_class_name=ActionName.POURING)
        asked.view_askings.comparison(
            action_class_name=ActionName.POURING,
            description_slice=DescriptionViews.causal_model,
        )

        designator = asked.designator(action_class_name=ActionName.POURING)

        (compared,) = designator.asking_comparisons
        assert compared.slice_name == ViewName.CAUSAL_MODEL
        named = designator.stereotype.fragments_by_identifier()
        overtilt = designator.part_holding(fragment=named[CausalName.OVERTILT_SPILLS])
        starts = designator.part_holding(fragment=named[CausalName.TILT_STARTS_FLOW])
        assert overtilt.stated_twice is False
        assert starts.stated_twice is True
        assert overtilt in designator.parts_stated_only_once()
        assert starts not in designator.parts_stated_only_once()
        assert len(asked.view_askings.second_writer.client.messages_seen) == 1


# %% the fields of the executed action
class TestFieldsOfTheExecutedAction:
    """
    How a designator ties what it says to the fields of the executed action.
    """

    @staticmethod
    def fields_of_role(designator, role: RoleName) -> list:
        """
        :return: The fields of the designator whose value fills that role.
        """
        return [
            stated
            for stated in designator.fields
            if stated.role_specification is not None
            and type(stated.role_specification.specifies_role).__name__ == role
        ]

    @staticmethod
    def kind_names(concepts: list) -> list[str]:
        """
        :return: The names of those kinds of thing.
        """
        return [TermName(iri=concept.iri).local_name for concept in concepts]

    def test_there_is_a_field_for_every_tie_the_profile_states(
        self, designators, profiles
    ):
        designator = designators.designator(action_class_name=ActionName.POURING)

        profile = profiles.profile_of(action_class_name=ActionName.POURING)
        tied = [
            (link.field.python_field_name, link.kind)
            for definition in (*profile.roles, *profile.quantities)
            for link in definition.field_links
        ]
        assert tied
        assert [
            (stated.python_field_name, stated.tie) for stated in designator.fields
        ] == tied
        assert designator.field_names_left_out == [
            excluded.python_field_name for excluded in profile.excluded_fields
        ]

    def test_a_field_of_a_role_says_what_the_frame_assumes_for_it(self, designators):
        designator = designators.designator(action_class_name=ActionName.POURING)

        destinations = self.fields_of_role(designator, RoleName.DESTINATION)
        assert destinations
        for destination in destinations:
            assert AssumedKind.GLASS in self.kind_names(destination.assumed_fillers)
            assert destination.requested_kind is None
            assert destination.parameter is None
        assert designator.fields_given_a_kind() == []

    def test_a_field_of_a_quantity_says_what_depends_on_its_value(self, designators):
        designator = designators.designator(action_class_name=ActionName.POURING)

        tilt = StereotypeQueries(stereotype=designator.stereotype).parameter_naming(
            quantity=ParameterDefinition.POURING_TILT_ANGLE
        )
        (tilt_field,) = [
            stated
            for stated in designator.fields_tied_by(tie=FieldLinkKind.GIVES_VALUE)
            if stated.parameter is tilt
        ]
        named = designator.stereotype.fragments_by_identifier()
        joined = JoinedQueries(stereotype=designator.stereotype)
        assert named[CausalName.TILT_STARTS_FLOW] in tilt_field.dependent_links
        assert tilt_field.dependent_links == joined.links_depending_on(parameter=tilt)
        assert tilt_field.conditions == joined.conditions_about_quantity(parameter=tilt)
        assert tilt_field.role_specification is None

    def test_a_field_of_a_quantity_says_what_follows_from_it_in_the_model(
        self, tmp_path, profiles, suite
    ):
        modelled = ComprehensiveDesignators(
            specialisations=specialisations_stating(
                tmp_path,
                profiles,
                suite,
                [dynamical_model_statement()],
                general_views=(DescriptionViews.dynamical_model,),
            )
        )

        designator = modelled.designator(action_class_name=ActionName.POURING)

        (tilt_field,) = [
            stated
            for stated in designator.fields
            if stated.parameter is not None
            and stated.parameter.has_parameter_definition
            is ParameterDefinition.POURING_TILT_ANGLE
        ]
        model = DynamicalModelQueries(stereotype=designator.stereotype)
        (tilt,) = model.variables_standing_for(
            quantity=ParameterDefinition.POURING_TILT_ANGLE
        )
        assert tilt_field.following_variables
        assert tilt_field.following_variables == model.variables_following_from(
            model_variable=tilt
        )
        assert tilt_field.assumed_fillers == []

    def test_for_kinds_a_field_says_the_kind_named_and_the_narrower_assumption(
        self, designators
    ):
        designator = designators.designator(
            action_class_name=ActionName.POURING,
            kinds=RequestedKinds(
                kind_by_role={
                    RoleName.DESTINATION.value: NarrowKind.WEISSBIER_GLASS.value
                }
            ),
        )

        destinations = self.fields_of_role(designator, RoleName.DESTINATION)
        assert destinations and designator.fields_given_a_kind() == destinations
        for destination in destinations:
            assert destination.requested_kind == NarrowKind.WEISSBIER_GLASS
            assert self.kind_names(destination.assumed_fillers) == [
                NarrowKind.WEISSBIER_GLASS
            ]
        assert self.fields_of_role(designator, RoleName.THEME) == []
        named = designator.stereotype.fragments_by_identifier()
        tilt_links = [
            link
            for stated in designator.fields_tied_by(tie=FieldLinkKind.GIVES_VALUE)
            for link in stated.dependent_links
        ]
        assert named[CausalName.TILT_STARTS_FLOW] in tilt_links
        assert all(link.label != "tilting too far spills" for link in tilt_links), (
            "a link the kinds set aside depends on no field"
        )


# %% the tool
class TestDescribeActionDesignator:
    """
    The tool a model reads a designator by, and the sub-agent offering it.
    """

    @staticmethod
    def tool(designators: ComprehensiveDesignators) -> DescribeActionDesignator:
        """
        :return: The tool over those designators.
        """
        return DescribeActionDesignator(
            profiles=designators.specialisations.knowledge.writer.profiles,
            designators=designators,
        )

    def test_the_tool_is_named_for_its_definition_file(self, designators):
        assert (
            self.tool(designators).definition.name
            == DesignatorToolFile.DESCRIBE_ACTION_DESIGNATOR.stem
        )

    def test_the_overview_names_the_views_the_fields_and_the_grades(
        self, designators, profiles
    ):
        tool = self.tool(designators)

        outcome = tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        assert not outcome.is_error
        answered = outcome.content
        (designator,) = tool.given
        assert answered[DesignatorResultKey.REQUESTED_KINDS] is None
        assert answered[DesignatorResultKey.GRADES] == dict(
            Counter(part.grade.value for part in designator.parts)
        )
        assert {
            view[DesignatorResultKey.VIEW]: view[DesignatorResultKey.PART_COUNT]
            for view in answered[DesignatorResultKey.VIEWS]
        } == {
            view_name: len(designator.parts_of_view(view_name=view_name))
            for view_name in (ViewName.FRAME, ViewName.CAUSAL_MODEL)
        }
        assert [
            stated[DesignatorResultKey.PYTHON_FIELD]
            for stated in answered[DesignatorResultKey.FIELDS]
        ] == [stated.python_field_name for stated in designator.fields]
        assert answered[DesignatorResultKey.ADDED_BY_KINDS] == []
        assert answered[DesignatorResultKey.SET_ASIDE] == []
        assert DescriptionFieldOfView.GOAL in [
            part[DescriptionResultKey.FIELD]
            for part in answered[DesignatorResultKey.NOT_SETTLED][
                DesignatorResultKey.OPEN_PARTS
            ]
        ]

    def test_for_kinds_the_overview_names_what_is_added_and_set_aside(
        self, designators
    ):
        tool = self.tool(designators)

        answered = tool.run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            }
        ).content

        added = {
            part[GradedValueKey.VALUE]: part
            for part in answered[DesignatorResultKey.ADDED_BY_KINDS]
        }
        assert NarrowCausalName.FOAMING in added
        assert added[NarrowCausalName.FOAMING][DesignatorResultKey.VIEW] == (
            ViewName.CAUSAL_MODEL
        )
        assert added[NarrowCausalName.FOAMING][GradedValueKey.GRADE] == (
            tool.given[0].kept.record.grade.value
        )
        assert [
            part[ViewAgreementResultKey.PART]
            for narrowing in answered[DesignatorResultKey.SET_ASIDE]
            for part in narrowing[DesignatorResultKey.SET_ASIDE]
        ] == [CausalName.OVERTILT_SPILLS]
        assert answered[DesignatorResultKey.REQUESTED_KINDS] == dict(
            weissbier_kinds().kind_by_role
        )

    def test_a_sub_agent_carries_along_the_designators_it_gave_in_a_conversation(
        self, designators, profiles
    ):
        agent = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=ScriptedToolClient(),
            specialisations=designators.specialisations,
        )
        assert agent.designator_tool in agent.tools
        assert agent.carried_knowledge() == []

        agent.designator_tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        (carried,) = agent.carried_knowledge()
        assert carried is agent.designator_tool.given[0]
        agent.start_conversation()
        assert agent.carried_knowledge() == []

    def test_a_sub_agent_given_no_specialisations_has_no_designator_to_give(
        self, profiles
    ):
        agent = GeneralKnowledgeSubAgent(profiles=profiles, client=ScriptedToolClient())

        assert agent.designator_tool is None
        assert agent.carried_knowledge() == []
        assert DesignatorToolFile.DESCRIBE_ACTION_DESIGNATOR.stem not in [
            tool.definition.name for tool in agent.tools
        ]
