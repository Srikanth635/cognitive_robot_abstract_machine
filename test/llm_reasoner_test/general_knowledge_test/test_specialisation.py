"""
Tests of specialising the description of an action for the kinds a request names: the
frame of the narrower action a model writes on top of the frame in general, how it is
kept, what it changes of what is assumed, the tools a model reads it by, and how the
description in general and what the kinds change of it read as one.
"""

from __future__ import annotations

import copy

import pytest

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.causal_tools import (
    CausalResultKey,
    CausalToolCatalogue,
    ListCausalLinks,
    ListSuppressedEffects,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.exceptions import ViewNotKnown
from llm_reasoner.general_knowledge.description.frame_queries import FrameQueries
from llm_reasoner.general_knowledge.description.goal_queries import GoalQueries
from llm_reasoner.general_knowledge.description.kinds_askings import KindsAskings
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.narrowed_reading import (
    NarrowedReading,
)
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.specialisation import (
    SpecialisationRecord,
    Specialisations,
)
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationBriefFile,
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.views import DescriptionViews, ViewName
from llm_reasoner.general_knowledge.description_tool_catalogue import (
    DescriptionToolCatalogue,
)
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    SpecialisationInputKey,
)
from llm_reasoner.general_knowledge.exceptions import (
    KindsNotAnswered,
    RoleNotOfAction,
)
from llm_reasoner.general_knowledge.frame_tools import FrameResultKey
from llm_reasoner.general_knowledge.goal_tools import (
    DescribeActionGoal,
    GoalResultKey,
    ListActionObjectives,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.specialisation_tools import (
    DescribeFrameForKinds,
    ListChangesForKinds,
    SpecialisationResultKey,
    SpecialisationToolFile,
)
from llm_reasoner.general_knowledge.subagent import GeneralKnowledgeSubAgent
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementResultKey
from llm_reasoner.general_knowledge.view_asking_tools import (
    CompareViewAskings,
    ViewAskingInputKey,
    ViewAskingResultKey,
)
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolErrorKey

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_for_kinds import NarrowCausalName, narrow_causal_statement
from .pouring_causal_model import CausalName, causal_statement
from .pouring_goals import GoalName, goal_statement
from .pouring_goals_for_kinds import NarrowGoalName, narrow_goal_statement
from .pouring_frame import AssumedKind, FrameName, SlotKey, frame_statement
from .pouring_frame_for_kinds import (
    NarrowFrameName,
    NarrowKind,
    NarrowSlotKey,
    narrow_frame_statement,
    weissbier_kinds,
)
from .tested_slices import (
    RoleName,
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


def specialisations_stating(
    tmp_path, profiles, suite, statements: list[dict], general_views: tuple = ()
) -> Specialisations:
    """
    :param general_views: The views the description in general holds beside those
        asked for.
    :return: Specialisations over a model stating those statements, one per asking,
        with the descriptions in general and the specialisations each kept in a
        directory of its own.
    """
    vocabulary = profiles.queries.vocabulary
    return Specialisations(
        knowledge=DescriptionKnowledge(
            writer=writer_stating(profiles, suite, copy.deepcopy(statements)),
            store=DescriptionStore(
                directory=tmp_path / "general", vocabulary=vocabulary
            ),
        ),
        store=DescriptionStore(directory=tmp_path / "narrower", vocabulary=vocabulary),
        general_views=general_views,
    )


@pytest.fixture
def specialisations(tmp_path, profiles, suite) -> Specialisations:
    """
    :return: Specialisations over a model stating the frame of a pouring and then the
        frame of pouring weissbier.
    """
    return specialisations_stating(
        tmp_path, profiles, suite, [frame_statement(), narrow_frame_statement()]
    )


@pytest.fixture
def narrowed(tmp_path, profiles, suite) -> Specialisations:
    """
    :return: Specialisations over a model stating the frame and the causal view of a
        pouring, then the frame and what changes of the causal view for pouring
        weissbier.
    """
    return specialisations_stating(
        tmp_path,
        profiles,
        suite,
        [
            frame_statement(),
            causal_statement(),
            narrow_frame_statement(),
            narrow_causal_statement(),
        ],
    )


def refusal_of(profiles, suite, change) -> list[str]:
    """
    :param change: Changes the statement of the narrower frame that holds together.
    :return: Why the changed statement is refused, with no repair allowed.
    """
    pouring = stated_pouring(profiles)
    writer_stating(profiles, suite, [frame_statement()]).write(
        stereotype=pouring, description_slice=DescriptionViews.frame
    )
    statement = narrow_frame_statement()
    change(statement)
    return refusal_problems(
        profiles,
        suite,
        pouring,
        SpecialisationViews.frame_for_kinds(kinds=weissbier_kinds()),
        statement,
    )


# %% the slice and its rules
class TestFrameForKinds:
    """
    What a model is asked for the frame of a narrower action, and what it is held to.
    """

    def test_the_model_is_told_the_kinds_the_request_names(self):
        kinds = weissbier_kinds()

        brief = SpecialisationViews.frame_for_kinds(kinds=kinds).brief

        assert kinds.worded() in brief
        assert f"{RoleName.THEME}: {NarrowKind.WEISSBIER}" in kinds.worded()

    def test_a_kind_is_a_concept_of_its_name_or_the_class_its_iri_names(self):
        named = RequestedKinds(
            kind_by_role={
                RoleName.THEME.value: NarrowKind.WEISSBIER.value,
                RoleName.DESTINATION.value: "http://example.org/kinds#Stein",
            }
        )

        assert TermName(iri=named.concept(role_name=RoleName.THEME).iri).local_name == (
            NarrowKind.WEISSBIER
        )
        assert (
            named.concept(role_name=RoleName.DESTINATION).iri
            == (named.kind_by_role[RoleName.DESTINATION])
        )

    def test_an_override_of_a_slot_the_frame_does_not_take_over_is_refused(
        self, profiles, suite
    ):
        def override_its_own_slot(statement: dict) -> None:
            entry_named(statement, NarrowFrameName.GLASS)["overrides_slot"] = [
                NarrowFrameName.TILT_RATE
            ]

        problems = refusal_of(profiles, suite, override_its_own_slot)

        assert any("OverrideOfInheritedSlotShape" in problem for problem in problems)

    def test_two_overrides_of_one_slot_are_refused(self, profiles, suite):
        def override_the_destination_twice(statement: dict) -> None:
            entry_named(statement, NarrowFrameName.NO_SOURCE)["overrides_slot"] = [
                FrameName.DESTINATION
            ]

        problems = refusal_of(profiles, suite, override_the_destination_twice)

        assert any("OverrideOfInheritedSlotShape" in problem for problem in problems)

    def test_a_frame_that_is_its_own_parent_is_refused(self, profiles, suite):
        def be_its_own_parent(statement: dict) -> None:
            entry_named(statement, NarrowFrameName.FRAME)["parent_frame"] = (
                NarrowFrameName.FRAME
            )

        problems = refusal_of(profiles, suite, be_its_own_parent)

        assert any("FrameAncestryShape" in problem for problem in problems)


# %% keeping a specialisation
class TestSpecialisations:
    """
    How the description of an action is specialised and kept.
    """

    def test_the_narrower_frame_is_written_on_top_of_the_frame_in_general(
        self, specialisations
    ):
        kept = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        queries = FrameQueries(stereotype=kept.stereotype)
        named = kept.stereotype.fragments_by_identifier()
        assert queries.frame() is named[FrameName.FRAME]
        assert queries.narrower_frame() is named[NarrowFrameName.FRAME]
        assert named[NarrowFrameName.FRAME].parent_frame is named[FrameName.FRAME]
        assert isinstance(kept.record, SpecialisationRecord)
        assert kept.record.requested_kinds == dict(weissbier_kinds().kind_by_role)
        assert [written.slice_name for written in kept.record.slices] == [
            ViewName.FRAME,
            SpecialisationViews.name_for_kinds(view_name=ViewName.FRAME),
        ]

    def test_the_description_in_general_stays_as_it_is(self, specialisations):
        specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        general = specialisations.knowledge.current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )
        assert [written.slice_name for written in general.record.slices] == [
            ViewName.FRAME
        ]
        assert NarrowFrameName.FRAME not in general.stereotype.fragments_by_identifier()

    def test_a_specialisation_kept_for_the_kinds_is_not_written_again(
        self, specialisations
    ):
        first = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        again = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        assert again.record == first.record
        assert len(specialisations.knowledge.writer.client.messages_seen) == 2

    def test_other_kinds_get_a_specialisation_of_their_own(
        self, tmp_path, profiles, suite
    ):
        specialisations = specialisations_stating(
            tmp_path,
            profiles,
            suite,
            [frame_statement(), narrow_frame_statement(), narrow_frame_statement()],
        )
        other_kinds = RequestedKinds(kind_by_role={RoleName.THEME.value: "Water"})

        first = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )
        other = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=other_kinds
        )

        assert other.record.record_id != first.record.record_id
        assert other.record.requested_kinds == dict(other_kinds.kind_by_role)

    def test_a_kind_for_a_role_the_action_lacks_is_refused(self, specialisations):
        with pytest.raises(RoleNotOfAction):
            specialisations.current_specialisation(
                action_class_name=ActionName.POURING,
                kinds=RequestedKinds(kind_by_role={"NoSuchRole": "Thing"}),
            )

    def test_what_is_assumed_for_a_slot_follows_the_override_of_it(
        self, specialisations
    ):
        kept = specialisations.current_specialisation(
            action_class_name=ActionName.POURING, kinds=weissbier_kinds()
        )

        queries = FrameQueries(stereotype=kept.stereotype)
        named = kept.stereotype.fragments_by_identifier()
        narrower = named[NarrowFrameName.FRAME]

        def assumed(slot: FrameName) -> list[str]:
            return [
                TermName(iri=kind.iri).local_name
                for kind in queries.assumed_fillers(frame=narrower, slot=named[slot])
            ]

        assert assumed(FrameName.DESTINATION) == [NarrowKind.WEISSBIER_GLASS]
        assert assumed(FrameName.SOURCE) == []
        assert assumed(FrameName.SUBSTANCE) == [AssumedKind.WATER]


# %% what the kinds change of a view
class TestViewForKinds:
    """
    How a view is stated anew for the kinds a request names, and how that is kept.
    """

    def causal_for_weissbier(self, specialisations: Specialisations):
        """
        :return: The pouring specialised for weissbier, its causal view narrowed.
        """
        return specialisations.current_specialisation(
            action_class_name=ActionName.POURING,
            kinds=weissbier_kinds(),
            views=[DescriptionViews.causal_model],
        )

    def test_the_model_is_told_the_view_and_the_kinds_and_may_state_nothing(self):
        kinds = weissbier_kinds()
        view = DescriptionViews.causal_model

        narrowing = SpecialisationViews.view_for_kinds(view=view, kinds=kinds)

        assert narrowing.name == SpecialisationViews.name_for_kinds(view_name=view.name)
        assert view.brief in narrowing.brief
        assert kinds.worded() in narrowing.brief
        assert narrowing.may_state_nothing
        assert set(view.stated_classes) < set(narrowing.stated_classes)

    def test_what_the_kinds_add_stands_beside_what_holds_in_general(self, narrowed):
        kept = self.causal_for_weissbier(narrowed)

        named = kept.stereotype.fragments_by_identifier()
        links = CausalQueries(stereotype=kept.stereotype).links()
        assert named[NarrowCausalName.FOAMING] in links
        assert named[CausalName.OVERTILT_SPILLS] in links
        (narrowing,) = kept.stereotype.description.has_narrowing
        assert narrowing.sets_aside == [named[CausalName.OVERTILT_SPILLS]]
        assert narrowing.holds_instead == [named[NarrowCausalName.FOAMING]]

    def test_each_slice_records_the_fragments_it_stated(self, narrowed):
        kept = self.causal_for_weissbier(narrowed)

        changed = kept.record.slices[-1]
        assert changed.slice_name == SpecialisationViews.name_for_kinds(
            view_name=ViewName.CAUSAL_MODEL
        )
        assert set(NarrowCausalName) <= set(changed.stated_names)
        assert CausalName.OVERTILT_SPILLS not in changed.stated_names

    def test_the_general_view_stays_as_it_is_and_nothing_is_asked_twice(self, narrowed):
        self.causal_for_weissbier(narrowed)
        self.causal_for_weissbier(narrowed)

        general = narrowed.knowledge.current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )
        assert NarrowCausalName.FOAMING not in (
            general.stereotype.fragments_by_identifier()
        )
        assert len(narrowed.knowledge.writer.client.messages_seen) == 4

    def test_a_view_the_kinds_change_nothing_of_is_stated_as_nothing(
        self, tmp_path, profiles, suite
    ):
        unchanged = specialisations_stating(
            tmp_path,
            profiles,
            suite,
            [
                frame_statement(),
                causal_statement(),
                narrow_frame_statement(),
                {FragmentKey.FRAGMENTS: []},
            ],
        )

        kept = self.causal_for_weissbier(unchanged)

        assert kept.record.slices[-1].stated_names == []
        assert kept.stereotype.description.has_narrowing == []

    def test_a_part_both_set_aside_and_holding_instead_is_refused(
        self, profiles, suite
    ):
        pouring = stated_pouring(profiles)
        writer_stating(profiles, suite, [causal_statement()]).write(
            stereotype=pouring, description_slice=DescriptionViews.causal_model
        )
        statement = narrow_causal_statement()
        entry_named(statement, NarrowCausalName.NOT_OVERTILT)["holds_instead"] = [
            CausalName.OVERTILT_SPILLS
        ]

        problems = refusal_problems(
            profiles,
            suite,
            pouring,
            SpecialisationViews.view_for_kinds(
                view=DescriptionViews.causal_model, kinds=weissbier_kinds()
            ),
            statement,
        )

        assert any("NarrowingShape" in problem for problem in problems)

    def test_the_tool_lists_what_is_added_and_what_is_set_aside(self, narrowed):
        outcome = ListChangesForKinds(
            profiles=narrowed.knowledge.writer.profiles, specialisations=narrowed
        ).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
                ViewAskingInputKey.VIEW: ViewName.CAUSAL_MODEL,
            }
        )

        assert not outcome.is_error
        answered = outcome.content
        assert NarrowCausalName.FOAMING in [
            part[ViewAgreementResultKey.PART]
            for part in answered[SpecialisationResultKey.ADDED]
        ]
        (set_aside,) = answered[SpecialisationResultKey.SET_ASIDE]
        assert [
            part[ViewAgreementResultKey.PART]
            for part in set_aside[SpecialisationResultKey.SET_ASIDE]
        ] == [CausalName.OVERTILT_SPILLS]
        assert [
            part[ViewAgreementResultKey.PART]
            for part in set_aside[SpecialisationResultKey.HOLDS_INSTEAD]
        ] == [NarrowCausalName.FOAMING]
        assert answered[SpecialisationResultKey.STATED_BY] == (
            ScriptedToolClient().identity
        )

    def test_a_view_that_cannot_be_narrowed_is_an_error_to_correct(self, narrowed):
        outcome = ListChangesForKinds(
            profiles=narrowed.knowledge.writer.profiles, specialisations=narrowed
        ).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
                ViewAskingInputKey.VIEW: ViewName.PHASES,
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == ViewNotKnown.__name__


# %% reading the description in general and what the kinds change as one
class TestNarrowedReading:
    """
    How a specialised description reads for the narrower action.
    """

    @pytest.fixture
    def kept(self, narrowed):
        """
        :return: The pouring specialised for weissbier, its causal view narrowed.
        """
        return narrowed.current_specialisation(
            action_class_name=ActionName.POURING,
            kinds=weissbier_kinds(),
            views=[DescriptionViews.causal_model],
        )

    def test_what_is_set_aside_is_left_out_and_what_is_added_stays(
        self, kept, profiles
    ):
        as_read = NarrowedReading(vocabulary=profiles.queries.vocabulary).narrowed(
            kept=kept
        )

        named = kept.stereotype.fragments_by_identifier()
        links = CausalQueries(stereotype=as_read.stereotype).links()
        assert named[CausalName.OVERTILT_SPILLS] not in links
        assert named[NarrowCausalName.FOAMING] in links
        assert named[CausalName.TILT_STARTS_FLOW] in links
        assert as_read.record is kept.record

    def test_what_only_a_part_set_aside_holds_is_left_out_with_it(self, kept, profiles):
        as_read = NarrowedReading(vocabulary=profiles.queries.vocabulary).narrowed(
            kept=kept
        )

        set_aside = kept.stereotype.fragments_by_identifier()[
            CausalName.OVERTILT_SPILLS
        ]
        remaining = [id(fragment) for fragment in as_read.stereotype.fragments]
        assert id(set_aside.mechanism) not in remaining
        assert id(set_aside.antecedent) not in remaining
        assert all(id(phase) in remaining for phase in set_aside.applies_during)

    def test_a_part_about_a_part_set_aside_is_left_out_with_it(self, kept, profiles):
        as_read = NarrowedReading(vocabulary=profiles.queries.vocabulary).narrowed(
            kept=kept
        )

        named = kept.stereotype.fragments_by_identifier()
        assert named[CausalName.WITHIN_TILT] in (
            CausalQueries(stereotype=kept.stereotype).suppressions()
        )
        assert CausalQueries(stereotype=as_read.stereotype).suppressions() == []
        assert kept.stereotype.description in as_read.stereotype.fragments

    def test_a_description_setting_nothing_aside_reads_as_it_is(
        self, narrowed, profiles
    ):
        general = narrowed.knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[DescriptionViews.frame, DescriptionViews.causal_model],
        )

        reading = NarrowedReading(vocabulary=profiles.queries.vocabulary)
        assert reading.narrowed(kept=general) is general


class TestViewToolsForKinds:
    """
    The tools reading a view, asked about an action for the kinds a request names.
    """

    @staticmethod
    def link_labels(outcome) -> list[str]:
        """
        :return: The labels of the causal links a tool answered with.
        """
        return [
            link[CausalResultKey.LABEL]
            for link in outcome.content[CausalResultKey.LINKS]
        ]

    @staticmethod
    def label_of(specialisations: Specialisations, name: str) -> str:
        """
        :return: The label of the fragment of that name in the pouring specialised
            for weissbier.
        """
        kept = specialisations.current_specialisation(
            action_class_name=ActionName.POURING,
            kinds=weissbier_kinds(),
            views=[DescriptionViews.causal_model],
        )
        return kept.stereotype.fragments_by_identifier()[name].label

    def test_a_tool_asked_for_kinds_answers_of_the_narrower_action(self, narrowed):
        outcome = ListCausalLinks(
            profiles=narrowed.knowledge.writer.profiles,
            knowledge=narrowed.knowledge,
            specialisations=narrowed,
        ).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            }
        )

        assert not outcome.is_error
        labels = self.link_labels(outcome)
        assert self.label_of(narrowed, NarrowCausalName.FOAMING) in labels
        assert self.label_of(narrowed, CausalName.TILT_STARTS_FLOW) in labels
        assert self.label_of(narrowed, CausalName.OVERTILT_SPILLS) not in labels

    def test_a_tool_asked_without_kinds_answers_of_the_action_in_general(
        self, narrowed
    ):
        tool = ListCausalLinks(
            profiles=narrowed.knowledge.writer.profiles,
            knowledge=narrowed.knowledge,
            specialisations=narrowed,
        )
        tool.run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            }
        )

        outcome = tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        assert not outcome.is_error
        labels = self.link_labels(outcome)
        assert self.label_of(narrowed, CausalName.OVERTILT_SPILLS) in labels
        assert self.label_of(narrowed, NarrowCausalName.FOAMING) not in labels

    def test_what_suppresses_a_link_set_aside_is_not_answered_for_the_kinds(
        self, narrowed
    ):
        tool = ListSuppressedEffects(
            profiles=narrowed.knowledge.writer.profiles,
            knowledge=narrowed.knowledge,
            specialisations=narrowed,
        )

        for_weissbier = tool.run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            }
        )
        in_general = tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        )

        assert len(in_general.content[CausalResultKey.SUPPRESSIONS]) == 1
        assert for_weissbier.content[CausalResultKey.SUPPRESSIONS] == []

    def test_kinds_asked_of_a_tool_given_no_specialisations_are_an_error_to_correct(
        self, narrowed
    ):
        outcome = ListCausalLinks(
            profiles=narrowed.knowledge.writer.profiles,
            knowledge=narrowed.knowledge,
        ).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == KindsNotAnswered.__name__

    def test_a_kind_for_a_role_the_action_lacks_is_an_error_to_correct(self, narrowed):
        outcome = ListCausalLinks(
            profiles=narrowed.knowledge.writer.profiles,
            knowledge=narrowed.knowledge,
            specialisations=narrowed,
        ).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: {"NoSuchRole": "Thing"},
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == RoleNotOfAction.__name__

    def test_every_tool_reading_a_view_is_given_the_specialisations(self, narrowed):
        tools = DescriptionToolCatalogue(
            knowledge=narrowed.knowledge, specialisations=narrowed
        ).tools()

        view_tools = [tool for tool in tools if isinstance(tool, DescriptionViewTool)]
        assert len(view_tools) >= len(CausalToolCatalogue.tool_classes)
        assert all(tool.specialisations is narrowed for tool in view_tools)

    def test_a_sub_agent_passes_its_specialisations_to_the_tools_reading_a_view(
        self, narrowed, profiles
    ):
        agent = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=ScriptedToolClient(),
            description_knowledge=narrowed.knowledge,
            specialisations=narrowed,
        )

        view_tools = [
            tool for tool in agent.tools if isinstance(tool, DescriptionViewTool)
        ]
        assert view_tools
        assert all(tool.specialisations is narrowed for tool in view_tools)


# %% what the kinds change of the parts that exist once
class TestGoalsForKinds:
    """
    How the goals and objectives are narrowed: a part that exists once is stated anew in
    place of the one set aside, constraints stand beside one another.
    """

    @pytest.fixture
    def narrowed_goals(self, tmp_path, profiles, suite) -> Specialisations:
        """
        :return: Specialisations over a model stating the frame and the goals of a
            pouring, then the frame and what changes of the goals for pouring
            weissbier.
        """
        return specialisations_stating(
            tmp_path,
            profiles,
            suite,
            [
                frame_statement(),
                goal_statement(),
                narrow_frame_statement(),
                narrow_goal_statement(),
            ],
        )

    @staticmethod
    def weissbier_arguments() -> dict:
        """
        :return: The input asking a tool about pouring weissbier.
        """
        return {
            GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
            SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
        }

    def refusal_of_goals(self, profiles, suite, change) -> list[str]:
        """
        :param change: Changes the statement of what weissbier changes of the goals.
        :return: Why the changed statement is refused, with no repair allowed.
        """
        pouring = stated_pouring(profiles)
        writer_stating(profiles, suite, [goal_statement()]).write(
            stereotype=pouring, description_slice=DescriptionViews.goals_and_objectives
        )
        statement = narrow_goal_statement()
        change(statement)
        return refusal_problems(
            profiles,
            suite,
            pouring,
            SpecialisationViews.view_for_kinds(
                view=DescriptionViews.goals_and_objectives, kinds=weissbier_kinds()
            ),
            statement,
        )

    def test_the_model_is_told_that_parts_existing_once_are_stated_in_place(self):
        goals = SpecialisationViews.view_for_kinds(
            view=DescriptionViews.goals_and_objectives, kinds=weissbier_kinds()
        )
        causes = SpecialisationViews.view_for_kinds(
            view=DescriptionViews.causal_model, kinds=weissbier_kinds()
        )

        in_place = SpecialisationBriefFile.PARTS_IN_PLACE.read_text().strip()
        beside = SpecialisationBriefFile.ADDITIONS_BESIDE.read_text().strip()
        assert in_place in goals.brief and beside not in goals.brief
        assert beside in causes.brief and in_place not in causes.brief

    def test_a_part_stated_anew_holds_in_place_of_the_one_set_aside(
        self, narrowed_goals, profiles
    ):
        kept = narrowed_goals.current_specialisation(
            action_class_name=ActionName.POURING,
            kinds=weissbier_kinds(),
            views=[DescriptionViews.goals_and_objectives],
        )
        as_read = NarrowedReading(vocabulary=profiles.queries.vocabulary).narrowed(
            kept=kept
        )

        named = kept.stereotype.fragments_by_identifier()
        description = as_read.stereotype.description
        assert description.has_success_criterion is named[NarrowGoalName.SUCCESS]
        assert description.has_goal is named[GoalName.GOAL]
        assert named[GoalName.SUCCESS] not in as_read.stereotype.fragments
        queries = GoalQueries(stereotype=as_read.stereotype)
        assert queries.objective_set() is named[NarrowGoalName.OBJECTIVES]
        assert queries.terms_by_precedence() == [named[NarrowGoalName.LEAST_FOAM_SPILL]]
        assert queries.constraints() == [
            named[GoalName.SOURCE_HELD],
            named[NarrowGoalName.DESTINATION_HELD],
        ]

    def test_a_part_stated_in_place_without_setting_the_earlier_aside_is_refused(
        self, profiles, suite
    ):
        def keep_the_general_criterion(statement: dict) -> None:
            statement[FragmentKey.FRAGMENTS].remove(
                entry_named(statement, NarrowGoalName.SUCCESS_REPLACED)
            )

        problems = self.refusal_of_goals(profiles, suite, keep_the_general_criterion)

        assert any("PartInPlaceShape" in problem for problem in problems)

    def test_setting_aside_a_part_existing_once_with_none_in_its_place_is_refused(
        self, profiles, suite
    ):
        def state_no_criterion(statement: dict) -> None:
            statement[FragmentKey.FRAGMENTS].remove(
                entry_named(statement, NarrowGoalName.SUCCESS)
            )
            entry_named(statement, NarrowGoalName.SUCCESS_REPLACED)[
                "holds_instead"
            ] = []

        problems = self.refusal_of_goals(profiles, suite, state_no_criterion)

        assert any("HeldPartHoldsShape" in problem for problem in problems)

    def test_a_second_objective_set_beside_the_one_held_is_refused(
        self, profiles, suite
    ):
        def keep_the_general_objectives(statement: dict) -> None:
            statement[FragmentKey.FRAGMENTS].remove(
                entry_named(statement, NarrowGoalName.OBJECTIVES_REPLACED)
            )

        problems = self.refusal_of_goals(profiles, suite, keep_the_general_objectives)

        assert any("OneSetHoldsShape" in problem for problem in problems)

    def test_the_goal_tool_answers_of_the_narrower_action_and_of_the_general(
        self, narrowed_goals
    ):
        tool = DescribeActionGoal(
            profiles=narrowed_goals.knowledge.writer.profiles,
            knowledge=narrowed_goals.knowledge,
            specialisations=narrowed_goals,
        )

        for_weissbier = tool.run(arguments=self.weissbier_arguments()).content
        in_general = tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        ).content

        def labels(answered: dict) -> list[str]:
            return [
                constraint[GoalResultKey.LABEL]
                for constraint in answered[GoalResultKey.CONSTRAINTS]
            ]

        def label(name: str) -> str:
            return name.replace("_", " ")

        assert for_weissbier[GoalResultKey.SUCCESS_CRITERION][
            GoalResultKey.LABEL
        ] == label(NarrowGoalName.SUCCESS)
        assert in_general[GoalResultKey.SUCCESS_CRITERION][
            GoalResultKey.LABEL
        ] == label(GoalName.SUCCESS)
        assert labels(for_weissbier) == [
            label(GoalName.SOURCE_HELD),
            label(NarrowGoalName.DESTINATION_HELD),
        ]
        assert labels(in_general) == [
            label(GoalName.SOURCE_HELD),
            label(GoalName.WITHIN_MAXIMUM_TILT),
        ]

    def test_the_objectives_tool_answers_the_set_stated_anew(self, narrowed_goals):
        tool = ListActionObjectives(
            profiles=narrowed_goals.knowledge.writer.profiles,
            knowledge=narrowed_goals.knowledge,
            specialisations=narrowed_goals,
        )

        for_weissbier = tool.run(arguments=self.weissbier_arguments()).content
        in_general = tool.run(
            arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING}
        ).content

        assert len(for_weissbier[GoalResultKey.TERMS]) == 1
        assert len(in_general[GoalResultKey.TERMS]) == 2


# %% asking for a change twice
class TestKindsAskings:
    """
    How two askings of what the kinds change of a view are compared, and that the listed
    changes carry their grade.
    """

    @staticmethod
    def askings_stating(
        tmp_path, profiles, suite, narrowed, second_statement: dict
    ) -> KindsAskings:
        """
        :return: Askings for pouring weissbier whose second asking states that.
        """
        return KindsAskings(
            knowledge=narrowed.knowledge,
            second_writer=writer_stating(profiles, suite, [second_statement]),
            second_store=DescriptionStore(
                directory=tmp_path / "second", vocabulary=profiles.queries.vocabulary
            ),
            specialisations=narrowed,
            kinds=weissbier_kinds(),
        )

    @staticmethod
    def causal_arguments() -> dict:
        """
        :return: The input asking a tool about the causal view of pouring weissbier.
        """
        return {
            GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
            SpecialisationInputKey.KINDS: dict(weissbier_kinds().kind_by_role),
            ViewAskingInputKey.VIEW: ViewName.CAUSAL_MODEL,
        }

    def test_a_change_stated_alike_twice_agrees_and_is_written_once_more_only(
        self, tmp_path, profiles, suite, narrowed
    ):
        found = self.askings_stating(
            tmp_path, profiles, suite, narrowed, narrow_causal_statement()
        )

        compared = found.comparison(
            action_class_name=ActionName.POURING,
            description_slice=DescriptionViews.causal_model,
        )
        found.comparison(
            action_class_name=ActionName.POURING,
            description_slice=DescriptionViews.causal_model,
        )

        assert compared.slice_name == SpecialisationViews.name_for_kinds(
            view_name=ViewName.CAUSAL_MODEL
        )
        assert compared.agreement == 1.0
        assert compared.only_in_first == [] and compared.only_in_second == []
        assert len(found.second_writer.client.messages_seen) == 1
        assert len(narrowed.knowledge.writer.client.messages_seen) == 4

    def test_a_change_one_asking_states_and_the_other_does_not_is_named(
        self, tmp_path, profiles, suite, narrowed
    ):
        found = self.askings_stating(
            tmp_path, profiles, suite, narrowed, {FragmentKey.FRAGMENTS: []}
        )

        compared = found.comparison(
            action_class_name=ActionName.POURING,
            description_slice=DescriptionViews.causal_model,
        )

        named = compared.first.kept.stereotype.fragments_by_identifier()
        assert named[NarrowCausalName.FOAMING] in compared.only_in_first
        assert named[CausalName.OVERTILT_SPILLS] not in compared.only_in_first
        assert compared.only_in_second == [] and compared.stated_by_both == []
        assert compared.agreement == 0.0

    def test_the_tool_compares_the_changes_where_a_call_names_kinds(
        self, tmp_path, profiles, suite, narrowed
    ):
        found = self.askings_stating(
            tmp_path, profiles, suite, narrowed, {FragmentKey.FRAGMENTS: []}
        )
        tool = CompareViewAskings(
            profiles=profiles, askings=found, specialisations=narrowed
        )

        outcome = tool.run(arguments=self.causal_arguments())

        assert not outcome.is_error
        assert outcome.content[ViewAskingResultKey.AGREEMENT] == 0.0
        assert NarrowCausalName.FOAMING in [
            part[ViewAgreementResultKey.PART]
            for part in outcome.content[ViewAskingResultKey.ONLY_IN_FIRST]
        ]

    def test_kinds_asked_of_a_tool_given_no_specialisations_are_an_error_to_correct(
        self, tmp_path, profiles, suite, narrowed
    ):
        found = self.askings_stating(
            tmp_path, profiles, suite, narrowed, {FragmentKey.FRAGMENTS: []}
        )

        outcome = CompareViewAskings(profiles=profiles, askings=found).run(
            arguments=self.causal_arguments()
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == KindsNotAnswered.__name__

    def test_a_view_the_kinds_cannot_change_is_an_error_to_correct(
        self, tmp_path, profiles, suite, narrowed
    ):
        found = self.askings_stating(
            tmp_path, profiles, suite, narrowed, {FragmentKey.FRAGMENTS: []}
        )

        outcome = CompareViewAskings(
            profiles=profiles, askings=found, specialisations=narrowed
        ).run(
            arguments={
                **self.causal_arguments(),
                ViewAskingInputKey.VIEW: ViewName.PHASES,
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == ViewNotKnown.__name__

    def test_each_listed_change_carries_the_grade_of_the_specialisation(self, narrowed):
        answered = (
            ListChangesForKinds(
                profiles=narrowed.knowledge.writer.profiles, specialisations=narrowed
            )
            .run(arguments=self.causal_arguments())
            .content
        )

        kept = narrowed.current_specialisation(
            action_class_name=ActionName.POURING,
            kinds=weissbier_kinds(),
            views=[DescriptionViews.causal_model],
        )
        grade = kept.record.grade.value
        assert answered[SpecialisationResultKey.ADDED]
        assert all(
            part[GradedValueKey.GRADE] == grade
            for part in answered[SpecialisationResultKey.ADDED]
        )
        assert [
            narrowing[GradedValueKey.GRADE]
            for narrowing in answered[SpecialisationResultKey.SET_ASIDE]
        ] == [grade]


# %% the tool
class TestDescribeFrameForKinds:
    """
    The tool a model reads the frame of a narrower action by.
    """

    def tool(self, specialisations: Specialisations) -> DescribeFrameForKinds:
        """
        :return: The tool over those specialisations.
        """
        return DescribeFrameForKinds(
            profiles=specialisations.knowledge.writer.profiles,
            specialisations=specialisations,
        )

    def test_the_tool_is_named_for_its_definition_file(self, specialisations):
        assert (
            self.tool(specialisations).definition.name
            == SpecialisationToolFile.DESCRIBE_FRAME_FOR_KINDS.stem
        )

    def test_each_slot_comes_with_what_the_kinds_change_of_it(self, specialisations):
        kinds = weissbier_kinds()

        outcome = self.tool(specialisations).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: dict(kinds.kind_by_role),
            }
        )

        assert not outcome.is_error
        answered = outcome.content
        assert answered[SpecialisationResultKey.REQUESTED_KINDS] == dict(
            kinds.kind_by_role
        )
        slots = {
            slot[GradedValueKey.VALUE]: slot for slot in answered[FrameResultKey.SLOTS]
        }
        assert set(slots) == set(SlotKey)
        destination = slots[SlotKey.DESTINATION]
        assert destination[FrameResultKey.ASSUMED] == [NarrowKind.WEISSBIER_GLASS]
        assert destination[SpecialisationResultKey.ASSUMED_IN_GENERAL] == [
            AssumedKind.GLASS
        ]
        assert destination[SpecialisationResultKey.CHANGED] is True
        substance = slots[SlotKey.SUBSTANCE]
        assert substance[SpecialisationResultKey.GIVEN_KIND] == NarrowKind.WEISSBIER
        assert substance[FrameResultKey.ASSUMED] == []
        assert substance[SpecialisationResultKey.CHANGED] is False
        assert slots[SlotKey.SOURCE][FrameResultKey.ASSUMED] == []
        assert slots[SlotKey.SOURCE][SpecialisationResultKey.CHANGED] is True
        assert slots[SlotKey.MANIPULATOR][SpecialisationResultKey.CHANGED] is False
        assert [
            slot[GradedValueKey.VALUE]
            for slot in answered[SpecialisationResultKey.OWN_SLOTS]
        ] == [NarrowSlotKey.TILT_RATE]
        assert len(answered[FrameResultKey.FILLER_CONDITIONS]) == 1
        assert answered[SpecialisationResultKey.STATED_BY] == (
            ScriptedToolClient().identity
        )

    def test_a_kind_for_a_role_the_action_lacks_is_an_error_to_correct(
        self, specialisations
    ):
        outcome = self.tool(specialisations).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                SpecialisationInputKey.KINDS: {"NoSuchRole": "Thing"},
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == RoleNotOfAction.__name__

    def test_a_sub_agent_given_specialisations_is_offered_the_tool(
        self, specialisations, profiles
    ):
        with_them = GeneralKnowledgeSubAgent(
            profiles=profiles,
            client=ScriptedToolClient(),
            specialisations=specialisations,
        )
        without = GeneralKnowledgeSubAgent(
            profiles=profiles, client=ScriptedToolClient()
        )

        names = {tool_file.stem for tool_file in SpecialisationToolFile}
        assert names <= {tool.definition.name for tool in with_them.tools}
        assert not names & {tool.definition.name for tool in without.tools}
