"""
The entities the relations of a condition hold of, for finding what a description says
of one thing whatever view says it.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    BooleanExpression,
    Expression,
)


# %% the entities of a condition
@dataclass(frozen=True, kw_only=True)
class ConditionEntities:
    """
    The entities the expressions of conditions say relations of.
    """

    def bound_entities(
        self, *, stated: ConditionSpecification | None
    ) -> list[EntitySpecification]:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The entities the condition's relations are said to hold of, each
            once, in the order met; none for no condition.
        """
        if stated is None:
            return []
        found: dict[int, EntitySpecification] = {}
        for expression in stated.has_expression:
            for bound in self._entities_in(expression=expression):
                found.setdefault(id(bound), bound)
        return list(found.values())

    def _entities_in(self, *, expression: Expression) -> list[EntitySpecification]:
        """
        :param expression: An expression of a condition.
        :return: The entities its relations are said to hold of, in the order met.
        """
        if isinstance(expression, AtomicCondition):
            pattern = expression.has_pattern
            return (
                []
                if pattern is None
                else [
                    binding.binds_entity
                    for binding in pattern.has_argument_binding
                    if binding.binds_entity is not None
                ]
            )
        if isinstance(expression, BooleanExpression):
            return [
                bound
                for operand in expression.has_operand
                for bound in self._entities_in(expression=operand)
            ]
        return []
