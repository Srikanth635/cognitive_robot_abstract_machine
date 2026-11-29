"""
Tests of comparing two askings of one view: what both state is told apart from what only
one states, by content and not by the names or the words a model chose, and the second
asking is kept beside the first without changing it.
"""

from __future__ import annotations

import copy
import shutil

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.exceptions import (
    AskingBaseNotKept,
    ViewNotKnown,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.view_askings import (
    AskingComparison,
    ViewAskings,
)
from llm_reasoner.general_knowledge.description.views import DescriptionViews, ViewName
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.subagent import GeneralKnowledgeSubAgent
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementResultKey
from llm_reasoner.general_knowledge.view_asking_tools import (
    CompareViewAskings,
    ViewAskingInputKey,
    ViewAskingResultKey,
    ViewAskingToolFile,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.tools import ToolErrorKey
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    CausalModel,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement
from .pouring_force_dynamics import phase_name
from .pouring_phase_view import PouringPhaseView
from .tested_slices import entry_named, stated_pouring, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


def renamed(statement: dict, suffix: str) -> dict:
    """
    :return: The statement with every name it gives a fragment, and every reference
        to such a name, ending in the suffix: the same statement as another model
        would have named it.
    """
    given: set[str] = set()

    def collect(stated) -> None:
        if isinstance(stated, dict):
            if FragmentKey.IDENTIFIER in stated:
                given.add(str(stated[FragmentKey.IDENTIFIER]))
            for held in stated.values():
                collect(held)
        elif isinstance(stated, list):
            for held in stated:
                collect(held)

    def changed(stated):
        if isinstance(stated, dict):
            return {key: changed(held) for key, held in stated.items()}
        if isinstance(stated, list):
            return [changed(held) for held in stated]
        if isinstance(stated, str) and str(stated) in given:
            return str(stated) + suffix
        return stated

    collect(statement)
    return changed(statement)


def askings(
    tmp_path, profiles, suite, first: list[dict], second: list[dict]
) -> ViewAskings:
    """
    :return: The askings of a pouring's views over a model stating the first
        statements for the kept description and one stating the second for the
        second asking, each kept in a directory of its own.
    """
    vocabulary = profiles.queries.vocabulary
    return ViewAskings(
        knowledge=DescriptionKnowledge(
            writer=writer_stating(profiles, suite, copy.deepcopy(first)),
            store=DescriptionStore(directory=tmp_path / "kept", vocabulary=vocabulary),
        ),
        second_writer=writer_stating(profiles, suite, copy.deepcopy(second)),
        second_store=DescriptionStore(
            directory=tmp_path / "second", vocabulary=vocabulary
        ),
    )


def compared(found: ViewAskings) -> AskingComparison:
    """
    :return: The comparison of the two askings of a pouring's causal view.
    """
    return found.comparison(
        action_class_name=ActionName.POURING,
        description_slice=DescriptionViews.causal_model,
    )


# %% what two askings state
class TestAskingComparison:
    """
    What is told of two askings of one view.
    """

    def test_one_statement_under_other_names_agrees_in_everything(
        self, tmp_path, profiles, suite
    ):
        found = compared(
            askings(
                tmp_path,
                profiles,
                suite,
                [causal_statement()],
                [renamed(causal_statement(), "_again")],
            )
        )

        assert found.only_in_first == []
        assert found.only_in_second == []
        assert found.agreement == 1.0
        assert found.statements.share == 1.0
        assert {type(stated) for stated in found.stated_by_both} >= {
            CausalModel,
            CausalLink,
        }

    def test_other_words_for_a_part_with_content_do_not_make_it_differ(
        self, tmp_path, profiles, suite
    ):
        reworded = renamed(causal_statement(), "_again")
        entry_named(reworded, CausalName.OVERTILT_SPILLS + "_again")[
            FragmentKey.LABEL
        ] = "an overshooting stream lands outside"

        found = compared(
            askings(tmp_path, profiles, suite, [causal_statement()], [reworded])
        )

        assert found.agreement == 1.0

    def test_a_part_stated_otherwise_is_told_apart_from_what_both_state(
        self, tmp_path, profiles, suite
    ):
        placed_elsewhere = renamed(causal_statement(), "_again")
        entry_named(placed_elsewhere, CausalName.OVERTILT_SPILLS + "_again")[
            "applies_during"
        ] = [phase_name(PhaseKind.RETURN_UPRIGHT)]

        found = compared(
            askings(tmp_path, profiles, suite, [causal_statement()], [placed_elsewhere])
        )

        first = found.first.kept.stereotype.fragments_by_identifier()
        second = found.second.kept.stereotype.fragments_by_identifier()
        assert first[CausalName.OVERTILT_SPILLS] in found.only_in_first
        assert second[CausalName.OVERTILT_SPILLS + "_again"] in found.only_in_second
        assert first[CausalName.TILT_STARTS_FLOW] in found.stated_by_both
        assert first[CausalName.OVERTILT_SPILLS].antecedent in found.stated_by_both
        assert 0.0 < found.agreement < 1.0
        assert found.agreement < found.statements.share < 1.0
        assert found.statements.only_in_first == 0
        assert found.statements.only_in_second == 1

    def test_a_difference_two_references_away_does_not_make_a_part_differ(
        self, tmp_path, profiles, suite
    ):
        assuming_otherwise = renamed(causal_statement(), "_again")
        link = entry_named(assuming_otherwise, CausalName.OVERTILT_SPILLS + "_again")
        link["mechanism"]["assumption"][0][FragmentKey.LABEL] = "the source is full"

        found = compared(
            askings(
                tmp_path, profiles, suite, [causal_statement()], [assuming_otherwise]
            )
        )

        first = found.first.kept.stereotype.fragments_by_identifier()
        second = found.second.kept.stereotype.fragments_by_identifier()
        changed = second[CausalName.OVERTILT_SPILLS + "_again"]
        assert changed.mechanism in found.only_in_second
        assert changed in found.only_in_second
        assert first[CausalName.OVERTILT_SPILLS] in found.only_in_first
        assert first[CausalName.MODEL] in found.stated_by_both


# %% keeping the second asking
class TestViewAskings:
    """
    How the second asking is written and kept.
    """

    def test_the_second_asking_is_written_once_and_the_kept_one_stays_as_it_is(
        self, tmp_path, profiles, suite
    ):
        found = askings(
            tmp_path,
            profiles,
            suite,
            [causal_statement()],
            [renamed(causal_statement(), "_again")],
        )

        compared(found)
        again = compared(found)

        kept = found.knowledge.current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )
        assert again.agreement == 1.0
        assert len(found.second_writer.client.messages_seen) == 1
        assert [written.slice_name for written in kept.record.slices] == [
            ViewName.CAUSAL_MODEL
        ]
        assert CausalName.OVERTILT_SPILLS + "_again" not in (
            kept.stereotype.fragments_by_identifier()
        )

    def test_the_second_asking_starts_from_the_description_before_the_view(
        self, tmp_path, profiles, suite
    ):
        phases = PouringPhaseView(stereotype=stated_pouring(profiles))
        phase_statement = phases.statement(vocabulary=profiles.queries.vocabulary)
        found = askings(
            tmp_path,
            profiles,
            suite,
            [phase_statement, causal_statement()],
            [renamed(causal_statement(), "_again")],
        )
        found.knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[DescriptionViews.phases],
        )

        result = compared(found)

        given = result.second.kept.stereotype.fragments_by_identifier()
        assert phases.stereotype.identifier(fragment=phases.flow_starts) in given
        assert [written.slice_name for written in result.second.kept.record.slices] == [
            ViewName.PHASES,
            ViewName.CAUSAL_MODEL,
        ]
        assert result.agreement == 1.0

    def test_views_written_in_one_asking_each_keep_the_description_before_them(
        self, tmp_path, profiles, suite
    ):
        phases = PouringPhaseView(stereotype=stated_pouring(profiles))
        found = askings(
            tmp_path,
            profiles,
            suite,
            [
                phases.statement(vocabulary=profiles.queries.vocabulary),
                causal_statement(),
            ],
            [renamed(causal_statement(), "_again")],
        )
        found.knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[DescriptionViews.phases, DescriptionViews.causal_model],
        )

        assert compared(found).agreement == 1.0

    def test_a_view_whose_description_before_it_is_not_kept_cannot_be_asked_again(
        self, tmp_path, profiles, suite
    ):
        phases = PouringPhaseView(stereotype=stated_pouring(profiles))
        found = askings(
            tmp_path,
            profiles,
            suite,
            [
                phases.statement(vocabulary=profiles.queries.vocabulary),
                causal_statement(),
            ],
            [renamed(causal_statement(), "_again")],
        )
        found.knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[DescriptionViews.phases, DescriptionViews.causal_model],
        )
        store = found.knowledge.store
        before = store.latest_record_holding(
            action_class_name=ActionName.POURING,
            ontology_version=store.records()[-1].ontology_version,
            slice_names=[ViewName.PHASES],
        )
        shutil.rmtree(store.directory / before.record_id)

        with pytest.raises(AskingBaseNotKept):
            compared(found)


# %% the tool
class TestCompareViewAskings:
    """
    The tool a model compares two askings by.
    """

    def tool(self, found: ViewAskings) -> CompareViewAskings:
        """
        :return: The tool over those askings.
        """
        return CompareViewAskings(
            profiles=found.knowledge.writer.profiles, askings=found
        )

    def test_the_tool_is_named_for_its_definition_file(self, tmp_path, profiles, suite):
        tool = self.tool(askings(tmp_path, profiles, suite, [], []))

        assert tool.definition.name == ViewAskingToolFile.COMPARE_VIEW_ASKINGS.stem

    def test_there_is_a_view_for_every_name(self):
        assert [view.name for view in DescriptionViews.every_view] == list(ViewName)

    def test_what_only_one_asking_states_is_named_and_what_both_state_is_counted(
        self, tmp_path, profiles, suite
    ):
        placed_elsewhere = renamed(causal_statement(), "_again")
        entry_named(placed_elsewhere, CausalName.OVERTILT_SPILLS + "_again")[
            "applies_during"
        ] = [phase_name(PhaseKind.RETURN_UPRIGHT)]
        found = askings(
            tmp_path, profiles, suite, [causal_statement()], [placed_elsewhere]
        )

        outcome = self.tool(found).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                ViewAskingInputKey.VIEW: ViewName.CAUSAL_MODEL,
            }
        )

        assert not outcome.is_error
        answered = outcome.content
        expected = compared(found)
        assert answered[ViewAskingResultKey.AGREEMENT] == round(expected.agreement, 2)
        assert answered[ViewAskingResultKey.STATEMENT_AGREEMENT] == round(
            expected.statements.share, 2
        )
        assert answered[ViewAskingResultKey.STATED_BY_BOTH][CausalLink.__name__] == 2
        assert CausalName.OVERTILT_SPILLS in [
            part[ViewAgreementResultKey.PART]
            for part in answered[ViewAskingResultKey.ONLY_IN_FIRST]
        ]
        assert CausalName.OVERTILT_SPILLS + "_again" in [
            part[ViewAgreementResultKey.PART]
            for part in answered[ViewAskingResultKey.ONLY_IN_SECOND]
        ]
        assert (
            answered[ViewAskingResultKey.FIRST_STATED_BY]
            == answered[ViewAskingResultKey.SECOND_STATED_BY]
            == ScriptedToolClient().identity
        )

    def test_a_view_that_is_none_of_the_views_is_an_error_to_correct(
        self, tmp_path, profiles, suite
    ):
        outcome = self.tool(askings(tmp_path, profiles, suite, [], [])).run(
            arguments={
                GeneralKnowledgeInputKey.ACTION: ActionName.POURING,
                ViewAskingInputKey.VIEW: "no_such_view",
            }
        )

        assert outcome.is_error
        assert outcome.content[ToolErrorKey.ERROR] == ViewNotKnown.__name__

    def test_a_sub_agent_given_askings_is_offered_the_tool(
        self, tmp_path, profiles, suite
    ):
        found = askings(tmp_path, profiles, suite, [], [])

        with_askings = GeneralKnowledgeSubAgent(
            profiles=profiles, client=ScriptedToolClient(), view_askings=found
        )
        without = GeneralKnowledgeSubAgent(
            profiles=profiles, client=ScriptedToolClient()
        )

        name = self.tool(found).definition.name
        assert name in [tool.definition.name for tool in with_askings.tools]
        assert name not in [tool.definition.name for tool in without.tools]
