"""
What a condition of a description says, as a value two conditions are compared by: the
expression it states, whatever the fragments stating it, the order of what it combines
and the side a comparison is written from.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity
from krrood.entity_query_language.predicate import symbolic_function
from typing_extensions import Any

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    Comparison,
    ComparisonOperator,
    Expression,
    Negation,
    ParameterReference,
    StateScope,
)


# %% what an expression says
@dataclass(frozen=True, kw_only=True)
class ExpressionMeaning:
    """
    What one expression says.

    Two expressions saying the same have equal meanings.
    """

    expression_class: type[Expression]
    """
    The class of the expression: a relation, a comparison, a combination and so on.
    """

    subject: Any
    """
    What the expression is about: the relation that holds, the operator compared by, or
    the quantity referred to; ``None`` for a combination.
    """

    parts: Any
    """
    What the expression is made of: the bound arguments of a relation, the two sides of
    a comparison, or what is combined, in an order only where the order matters.
    """

    states: frozenset[StateScope]
    """
    The states the expression is read in, other than the current one.
    """


# %% what a condition says
@dataclass(frozen=True, kw_only=True)
class ConditionMeaning:
    """
    Tells what conditions say and whether two say the same.
    """

    identified_by: Callable[[Any], Hashable] = id
    """
    Gives what an entity or a quantity a condition is about is told apart by.

    Within one description that is the fragment itself; across two descriptions it has
    to be something both share, such as the fragment's name.
    """

    def says_the_same(
        self, *, first: ConditionSpecification, second: ConditionSpecification
    ) -> bool:
        """
        :return: Whether both conditions are one fragment or state expressions saying
            the same. A condition stating no expression says the same only as itself.
        """
        if first is second:
            return True
        stated = self.stated_meaning(stated=first)
        return stated is not None and stated == self.stated_meaning(stated=second)

    def distinct_conditions(
        self, *, conditions: Iterable[ConditionSpecification | None]
    ) -> list[ConditionSpecification]:
        """
        :param conditions: Conditions, with ``None`` where a field holds none.
        :return: The conditions in their order, without those saying the same as an
            earlier one and without the missing ones.
        """
        distinct: list[ConditionSpecification] = []
        for condition in conditions:
            if condition is None or any(
                self.says_the_same(first=condition, second=kept) for kept in distinct
            ):
                continue
            distinct.append(condition)
        return distinct

    def fragments_stating(
        self,
        *,
        fragment: Any,
        stated_by_fragment: Any,
        condition: ConditionSpecification,
    ) -> list[Any]:
        """
        :param fragment: A variable of the entity query language ranging over
            fragments.
        :param stated_by_fragment: A condition of that variable, such as its cause.
        :param condition: A condition.
        :return: The fragments whose condition says the same as the given one.
        """
        said = self.stated_meaning(stated=condition)
        if said is None:
            return list(
                an(entity(fragment).where(stated_by_fragment == condition)).evaluate()
            )
        return list(
            an(
                entity(fragment).where(
                    symbolic_function(self.stated_meaning)(stated=stated_by_fragment)
                    == said
                )
            ).evaluate()
        )

    def contradict(
        self, *, first: ConditionSpecification, second: ConditionSpecification
    ) -> bool:
        """
        :return: Whether the two conditions, each stating one expression, cannot hold
            together: one is the negation of the other, or they are a comparison and
            its complement, such as ``a > b`` and ``a <= b``.
        """
        said = [self.stated_meaning(stated=stated) for stated in (first, second)]
        if any(stated is None or len(stated) != 1 for stated in said):
            return False
        (one,), (other,) = said
        return self._denies(denying=one, denied=other) or self._denies(
            denying=other, denied=one
        )

    @staticmethod
    def _denies(*, denying: ExpressionMeaning, denied: ExpressionMeaning) -> bool:
        """
        :return: Whether the first meaning is the negation of the second, or the
            comparison holding exactly when the second does not.
        """
        if denying.expression_class is Negation:
            return denying.parts == (denied,)
        if denying.expression_class is not Comparison:
            return False
        if denied.expression_class is not Comparison:
            return False
        complements = {
            ComparisonOperator.LESS_THAN: ComparisonOperator.LESS_OR_EQUAL,
            ComparisonOperator.LESS_OR_EQUAL: ComparisonOperator.LESS_THAN,
            ComparisonOperator.EQUAL: ComparisonOperator.NOT_EQUAL,
            ComparisonOperator.NOT_EQUAL: ComparisonOperator.EQUAL,
        }
        if denying.subject is not complements[denied.subject]:
            return False
        if isinstance(denied.parts, frozenset):
            return denying.parts == denied.parts
        return denying.parts == denied.parts[::-1]

    def stated_meaning(
        self, *, stated: ConditionSpecification | None
    ) -> frozenset[ExpressionMeaning] | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: What the condition says, equal for conditions saying the same;
            ``None`` for no condition and for one stating no expression.
        """
        if stated is None or not stated.has_expression:
            return None
        return frozenset(
            self.expression_meaning(stated=expression)
            for expression in stated.has_expression
        )

    def expression_meaning(self, *, stated: Expression) -> ExpressionMeaning:
        """
        :param stated: An expression of a condition.
        :return: What the expression says.
        """
        if isinstance(stated, AtomicCondition):
            return self._relation_meaning(stated=stated)
        if isinstance(stated, ParameterReference):
            return ExpressionMeaning(
                expression_class=ParameterReference,
                subject=self.identified_by(stated.parameter),
                parts=None,
                states=self._states(stated=stated),
            )
        if isinstance(stated, Comparison):
            return self._comparison_meaning(stated=stated)
        combined = (
            self.expression_meaning(stated=operand) for operand in stated.has_operand
        )
        return ExpressionMeaning(
            expression_class=type(stated),
            subject=None,
            parts=tuple(combined)
            if isinstance(stated, Negation)
            else frozenset(combined),
            states=frozenset(),
        )

    def _relation_meaning(self, *, stated: AtomicCondition) -> ExpressionMeaning:
        """
        :return: What a relation said to hold of entities says: the relation and which
            entity is bound to which of its arguments.
        """
        pattern = stated.has_pattern
        return ExpressionMeaning(
            expression_class=AtomicCondition,
            subject=None if pattern is None else pattern.uses_relation,
            parts=(
                frozenset()
                if pattern is None
                else frozenset(
                    (binding.binds_argument, self.identified_by(binding.binds_entity))
                    for binding in pattern.has_argument_binding
                )
            ),
            states=self._states(stated=stated),
        )

    def _comparison_meaning(self, *, stated: Comparison) -> ExpressionMeaning:
        """
        :return: What a comparison says, the same from whichever side it is written:
            a greater-than is read as the less-than of its sides swapped, and the
            sides of an equality or an inequality have no order.
        """
        mirrored = {
            ComparisonOperator.GREATER_THAN: ComparisonOperator.LESS_THAN,
            ComparisonOperator.GREATER_OR_EQUAL: ComparisonOperator.LESS_OR_EQUAL,
        }
        sides = tuple(
            self.expression_meaning(stated=side)
            for side in (stated.left_operand, stated.right_operand)
        )
        operator = mirrored.get(stated.operator, stated.operator)
        if stated.operator in mirrored:
            sides = sides[::-1]
        unordered = operator in (ComparisonOperator.EQUAL, ComparisonOperator.NOT_EQUAL)
        return ExpressionMeaning(
            expression_class=Comparison,
            subject=operator,
            parts=frozenset(sides) if unordered else sides,
            states=frozenset(),
        )

    @staticmethod
    def _states(*, stated: Expression) -> frozenset[StateScope]:
        """
        :return: The states the expression is read in, other than the current one.
        """
        return frozenset(stated.in_scope) - {StateScope.CURRENT_STATE}
