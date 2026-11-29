"""
Tests of what the views of a description say of one another about when things hold:
each disagreement that is found by comparing two views, and that nothing is reported
where the views agree.
"""

from __future__ import annotations

import copy

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.store import DescriptionStore
from llm_reasoner.general_knowledge.description.view_agreement import (
    DisagreementKind,
    ViewAgreement,
    ViewDisagreement,
)
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.general_knowledge.view_agreement_tools import (
    ListViewDisagreements,
    ViewAgreementResultKey,
    ViewAgreementToolFile,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    Negation,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity

from .action_names import ActionName
from .pouring_causal_model import CausalName, causal_statement
from .pouring_failures import FailureName
from .pouring_phase_view import PouringPhaseView
from .pouring_views import failures_resuming, phases_with_causes_and_failures
from .tested_slices import stated_pouring, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def suite(profiles: ActionProfiles) -> StereotypeSuite:
    return StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary)


@pytest.fixture
def view(profiles: ActionProfiles, suite: StereotypeSuite) -> PouringPhaseView:
    """
    :return: A new pouring whose phase view, causal view and failures agree on when
        things hold.
    """
    return phases_with_causes_and_failures(profiles, suite)


@pytest.fixture
def named(view: PouringPhaseView) -> dict[str, DescriptionEntity]:
    """
    :return: Every fragment of the pouring, by the name it was given.
    """
    return view.stereotype.fragments_by_identifier()


def disagreements(view: PouringPhaseView) -> list[ViewDisagreement]:
    """
    :return: Every disagreement between the views of the pouring.
    """
    return ViewAgreement(stereotype=view.stereotype).disagreements()


# %% the disagreements
class TestViewAgreement:
    """
    What is reported of views that say different things about when.
    """

    def test_views_that_agree_have_no_disagreement(self, view):
        assert disagreements(view) == []

    def test_a_description_without_phases_has_nothing_to_compare(self, profiles):
        bare = stated_pouring(profiles)

        assert ViewAgreement(stereotype=bare).disagreements() == []

    def test_a_link_placed_before_its_cause_comes_to_hold_is_reported(
        self, view, named
    ):
        link = named[CausalName.OVERTILT_SPILLS]
        link.antecedent = view.flow_starts.guard_condition
        link.applies_during = [view.tilting, view.pouring]

        assert disagreements(view) == [
            ViewDisagreement(
                kind=DisagreementKind.CAUSE_NOT_YET_HOLDING,
                parts=(link, view.flow_starts),
                phases=(view.tilting,),
            )
        ]

    def test_a_link_placed_outside_the_phase_whose_event_it_brings_about_is_reported(
        self, view, named
    ):
        link = named[CausalName.TILT_STARTS_FLOW]
        link.applies_during = [view.pouring]

        assert disagreements(view) == [
            ViewDisagreement(
                kind=DisagreementKind.EFFECT_OUTSIDE_ITS_EVENT_PHASE,
                parts=(link, view.flow_starts),
                phases=(view.tilting,),
            )
        ]

    def test_a_chain_running_against_the_order_of_the_phases_is_reported(
        self, view, named
    ):
        first = named[CausalName.TILT_STARTS_FLOW]
        following = named[CausalName.FLOW_FILLS_DESTINATION]
        first.applies_during = [view.returning]

        assert ViewDisagreement(
            kind=DisagreementKind.CHAIN_AGAINST_PHASE_ORDER,
            parts=(first, following),
            phases=(),
        ) in disagreements(view)

    def test_a_failure_placed_where_nothing_causes_it_is_reported(self, view, named):
        spilled = named[FailureName.SPILLED]
        spilled.may_occur_during = [view.pouring, view.approaching]

        assert disagreements(view) == [
            ViewDisagreement(
                kind=DisagreementKind.FAILURE_WITHOUT_CAUSE_IN_PHASE,
                parts=(spilled,),
                phases=(view.approaching,),
            )
        ]

    def test_two_claims_of_one_phase_denying_each_other_are_reported(self, view):
        entered = view.pouring.entry_condition
        denied = ConditionSpecification(
            has_expression=[Negation(has_operand=list(entered.has_expression))]
        )
        view.pouring.invariant_condition = [*view.pouring.invariant_condition, denied]

        assert disagreements(view) == [
            ViewDisagreement(
                kind=DisagreementKind.CONTRADICTION_WITHIN_PHASE,
                parts=(entered, denied),
                phases=(view.pouring,),
            )
        ]


# %% the tool
class TestListViewDisagreements:
    """
    The tool a model reads the disagreements by.
    """

    @pytest.fixture
    def knowledge(self, tmp_path, profiles, suite, view) -> DescriptionKnowledge:
        """
        :return: Knowledge keeping a pouring whose phase view, causal view and
            failures a model stated, in that order.
        """
        knowledge = DescriptionKnowledge(
            writer=writer_stating(
                profiles,
                suite,
                [
                    copy.deepcopy(
                        view.statement(vocabulary=profiles.queries.vocabulary)
                    ),
                    causal_statement(),
                    failures_resuming(view),
                ],
            ),
            store=DescriptionStore(
                directory=tmp_path, vocabulary=profiles.queries.vocabulary
            ),
        )
        knowledge.current_description(
            action_class_name=ActionName.POURING,
            description_slices=[
                DescriptionViews.phases,
                DescriptionViews.causal_model,
                DescriptionViews.failure_and_recovery,
            ],
        )
        return knowledge

    def asked(self, knowledge: DescriptionKnowledge) -> dict:
        """
        :return: What the tool answers about the pouring.
        """
        outcome = ListViewDisagreements(
            profiles=knowledge.writer.profiles, knowledge=knowledge
        ).run(arguments={GeneralKnowledgeInputKey.ACTION: ActionName.POURING})
        assert not outcome.is_error
        return outcome.content

    def test_the_tool_is_named_for_its_definition_file(self, knowledge):
        tool = ListViewDisagreements(
            profiles=knowledge.writer.profiles, knowledge=knowledge
        )

        assert (
            tool.definition.name == ViewAgreementToolFile.LIST_VIEW_DISAGREEMENTS.stem
        )

    def test_views_that_agree_are_reported_as_agreeing(self, knowledge):
        assert self.asked(knowledge)[ViewAgreementResultKey.DISAGREEMENTS] == []

    def test_a_disagreement_is_reported_with_its_phases_and_parts(
        self, knowledge, view
    ):
        kept = knowledge.current_description(
            action_class_name=ActionName.POURING, description_slices=[]
        )
        named = kept.stereotype.fragments_by_identifier()
        spilled = named[FailureName.SPILLED]
        approach = named[view.stereotype.identifier(fragment=view.approaching)]
        spilled.may_occur_during = [*spilled.may_occur_during, approach]
        knowledge.store.put(description=kept)

        answered = self.asked(knowledge)

        assert answered[ViewAgreementResultKey.DISAGREEMENTS] == [
            {
                ViewAgreementResultKey.KIND: (
                    DisagreementKind.FAILURE_WITHOUT_CAUSE_IN_PHASE
                ),
                ViewAgreementResultKey.PHASES: [
                    kept.stereotype.identifier(fragment=approach)
                ],
                ViewAgreementResultKey.PARTS: [
                    {
                        ViewAgreementResultKey.PART: FailureName.SPILLED,
                        ViewAgreementResultKey.TYPE: type(spilled).__name__,
                        ViewAgreementResultKey.LABEL: spilled.label,
                        ViewAgreementResultKey.SAYS: None,
                    }
                ],
            }
        ]
