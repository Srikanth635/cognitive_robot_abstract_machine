"""
Tests of what makes two conditions of a description say the same: the expression they
state, whatever the fragments stating it, the order of its parts and the direction a
comparison is written in.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.condition_meaning import (
    ConditionMeaning,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    FailureCriterion,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    Comparison,
    ComparisonOperator,
    Conjunction,
    Expression,
    Negation,
    ParameterReference,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationDefinition,
    RelationPattern,
)

from .pouring_causal_model import CausalName, causal_statement, quantity_name
from .tested_slices import RoleName, filler_names, stated_pouring, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles) -> ActionStereotype:
    """
    :return: A pouring with its causal view written by a model stating it.
    """
    stereotype = stated_pouring(profiles)
    writer_stating(
        profiles,
        StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary),
        [causal_statement()],
    ).write(stereotype=stereotype, description_slice=DescriptionViews.causal_model)
    return stereotype


@pytest.fixture(scope="module")
def meaning() -> ConditionMeaning:
    return ConditionMeaning()


# %% conditions built by hand over a stereotype's own fragments
def compared(
    pouring: ActionStereotype,
    left: ParameterDefinition,
    operator: ComparisonOperator,
    right: ParameterDefinition,
    scope: StateScope = StateScope.CURRENT_STATE,
) -> Comparison:
    """
    :return: A new comparison of two quantities of the pouring, read in that state.
    """
    named = pouring.fragments_by_identifier()
    left_operand, right_operand = (
        ParameterReference(parameter=named[quantity_name(quantity)], in_scope=[scope])
        for quantity in (left, right)
    )
    return Comparison(
        left_operand=left_operand, operator=operator, right_operand=right_operand
    )


def related(
    pouring: ActionStereotype, held: RelationDefinition, roles: list[RoleName]
) -> AtomicCondition:
    """
    :return: A new expression saying the relation holds of what fills the roles.
    """
    named = pouring.fragments_by_identifier()
    return AtomicCondition(
        in_scope=[StateScope.CURRENT_STATE],
        has_pattern=RelationPattern(
            uses_relation=held,
            has_argument_binding=[
                ArgumentBinding(
                    binds_argument=argument, binds_entity=named[filler_names()[role]]
                )
                for argument, role in zip(held.has_argument_definition, roles)
            ],
        ),
    )


def stating(expression: Expression, condition_type: type = ConditionSpecification):
    """
    :return: A new condition of the class stating the expression.
    """
    return condition_type(has_expression=[expression])


def overtilted(pouring: ActionStereotype, **options) -> Comparison:
    """
    :return: A new comparison saying the tilt is past its maximum.
    """
    return compared(
        pouring,
        ParameterDefinition.POURING_TILT_ANGLE,
        ComparisonOperator.GREATER_THAN,
        ParameterDefinition.MAXIMUM_TILT_ANGLE,
        **options,
    )


# %% what says the same
class TestConditionMeaning:
    """
    Which conditions say the same.
    """

    def test_one_expression_stated_by_two_fragments_says_the_same(
        self, pouring, meaning
    ):
        assert meaning.says_the_same(
            first=stating(overtilted(pouring)), second=stating(overtilted(pouring))
        )

    def test_the_class_of_a_condition_does_not_change_what_it_says(
        self, pouring, meaning
    ):
        assert meaning.says_the_same(
            first=stating(overtilted(pouring)),
            second=stating(overtilted(pouring), condition_type=FailureCriterion),
        )

    def test_a_comparison_says_the_same_written_from_either_side(
        self, pouring, meaning
    ):
        from_the_other_side = compared(
            pouring,
            ParameterDefinition.MAXIMUM_TILT_ANGLE,
            ComparisonOperator.LESS_THAN,
            ParameterDefinition.POURING_TILT_ANGLE,
        )

        assert meaning.says_the_same(
            first=stating(overtilted(pouring)), second=stating(from_the_other_side)
        )

    def test_another_operator_says_something_else(self, pouring, meaning):
        at_least = compared(
            pouring,
            ParameterDefinition.POURING_TILT_ANGLE,
            ComparisonOperator.GREATER_OR_EQUAL,
            ParameterDefinition.MAXIMUM_TILT_ANGLE,
        )

        assert not meaning.says_the_same(
            first=stating(overtilted(pouring)), second=stating(at_least)
        )

    def test_another_state_says_something_else(self, pouring, meaning):
        afterwards = overtilted(pouring, scope=StateScope.POST_STATE)

        assert not meaning.says_the_same(
            first=stating(overtilted(pouring)), second=stating(afterwards)
        )

    def test_the_order_of_what_is_combined_does_not_matter(self, pouring, meaning):
        held = [RoleName.MANIPULATOR, RoleName.SOURCE]
        one_way = Conjunction(
            has_operand=[
                overtilted(pouring),
                related(pouring, RelationDefinition.HOLDS, held),
            ]
        )
        other_way = Conjunction(
            has_operand=[
                related(pouring, RelationDefinition.HOLDS, held),
                overtilted(pouring),
            ]
        )

        assert meaning.says_the_same(first=stating(one_way), second=stating(other_way))

    def test_a_relation_of_other_things_says_something_else(self, pouring, meaning):
        in_source = related(
            pouring, RelationDefinition.CONTAINED_IN, [RoleName.THEME, RoleName.SOURCE]
        )
        in_destination = related(
            pouring,
            RelationDefinition.CONTAINED_IN,
            [RoleName.THEME, RoleName.DESTINATION],
        )

        assert not meaning.says_the_same(
            first=stating(in_source), second=stating(in_destination)
        )

    def test_a_condition_stating_no_expression_says_the_same_only_as_itself(
        self, meaning
    ):
        in_words = ConditionSpecification(label="the liquid flows freely")

        assert meaning.says_the_same(first=in_words, second=in_words)
        assert not meaning.says_the_same(
            first=in_words,
            second=ConditionSpecification(label="the liquid flows freely"),
        )

    def test_a_condition_and_its_negation_contradict(self, pouring, meaning):
        denied = Negation(has_operand=[overtilted(pouring)])

        assert meaning.contradict(
            first=stating(overtilted(pouring)), second=stating(denied)
        )

    def test_a_comparison_and_its_complement_contradict(self, pouring, meaning):
        at_most = compared(
            pouring,
            ParameterDefinition.POURING_TILT_ANGLE,
            ComparisonOperator.LESS_OR_EQUAL,
            ParameterDefinition.MAXIMUM_TILT_ANGLE,
        )

        assert meaning.contradict(
            first=stating(overtilted(pouring)), second=stating(at_most)
        )

    def test_conditions_that_can_hold_together_do_not_contradict(
        self, pouring, meaning
    ):
        at_least = compared(
            pouring,
            ParameterDefinition.POURING_TILT_ANGLE,
            ComparisonOperator.GREATER_OR_EQUAL,
            ParameterDefinition.MAXIMUM_TILT_ANGLE,
        )

        assert not meaning.contradict(
            first=stating(overtilted(pouring)), second=stating(at_least)
        )
        assert not meaning.contradict(
            first=stating(overtilted(pouring)), second=stating(overtilted(pouring))
        )


# %% joining and wording by what is said
class TestConditionsJoinedByMeaning:
    """
    The joins between views and the wording of a condition follow what it says.
    """

    def test_a_cause_written_from_the_other_side_still_finds_its_link(self, pouring):
        named = pouring.fragments_by_identifier()
        from_the_other_side = stating(
            compared(
                pouring,
                ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ComparisonOperator.LESS_THAN,
                ParameterDefinition.POURING_TILT_ANGLE,
            )
        )

        found = CausalQueries(stereotype=pouring).links_caused_by(
            cause=from_the_other_side
        )

        assert found == [named[CausalName.OVERTILT_SPILLS]]

    def test_what_is_combined_is_worded_in_one_order(self, pouring):
        wording = DescriptionWording(stereotype=pouring)
        held = related(
            pouring, RelationDefinition.HOLDS, [RoleName.MANIPULATOR, RoleName.SOURCE]
        )
        tilted = overtilted(pouring)

        assert wording.expression(
            stated=Conjunction(has_operand=[held, tilted])
        ) == wording.expression(stated=Conjunction(has_operand=[tilted, held]))
