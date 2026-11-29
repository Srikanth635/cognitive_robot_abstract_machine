"""
Reading which of an action's named quantities a condition refers to.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    BooleanExpression,
    Comparison,
    Expression,
    ParameterReference,
)


# %% the quantities of a condition
@dataclass(frozen=True, kw_only=True)
class ConditionQuantities:
    """
    The parameters the expressions of conditions compare.
    """

    def referred_parameters(
        self, *, stated: ConditionSpecification | None
    ) -> list[ParameterSpecification]:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The parameters the condition's expressions refer to, each once, in
            the order met; none for no condition.
        """
        if stated is None:
            return []
        found: dict[int, ParameterSpecification] = {}
        for expression in stated.has_expression:
            for parameter in self._parameters_in(expression=expression):
                found.setdefault(id(parameter), parameter)
        return list(found.values())

    def _parameters_in(self, *, expression: Expression) -> list[ParameterSpecification]:
        """
        :param expression: An expression of a condition.
        :return: The parameters the expression refers to, in the order met.
        """
        if isinstance(expression, ParameterReference):
            return [expression.parameter]
        if isinstance(expression, Comparison):
            return [
                parameter
                for operand in (expression.left_operand, expression.right_operand)
                for parameter in self._parameters_in(expression=operand)
            ]
        if isinstance(expression, BooleanExpression):
            return [
                parameter
                for operand in expression.has_operand
                for parameter in self._parameters_in(expression=operand)
            ]
        return []
