"""
Putting the fragments of a description into words a reader follows without the
description at hand: an entity by the role it fills, a quantity by its name, a condition
as the relation or the comparison it states.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
    ParameterSpecification,
    RoleSpecification,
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
    ArgumentDefinition,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, TermName


# %% the wording
@dataclass(kw_only=True)
class DescriptionWording:
    """
    Writes the fragments of one stereotype as a reader is told them.
    """

    stereotype: ActionStereotype
    """
    The stereotype whose fragments are put into words.
    """

    def fragment_name(self, *, fragment: DescriptionEntity) -> str:
        """
        :param fragment: A fragment of the stereotype.
        :return: The name the stereotype refers to the fragment by.
        """
        return self.stereotype.identifier(fragment=fragment)

    def entity(self, *, specified: EntitySpecification) -> str:
        """
        :param specified: The specification of an entity.
        :return: The name of the class of the role the entity fills; for an entity
            filling no role, its label, or its name where it has none.
        """
        specification = variable(RoleSpecification, domain=self.stereotype.fragments)
        filled = list(
            an(
                entity(specification).where(
                    specification.has_entity_specification == specified
                )
            ).evaluate()
        )
        if filled:
            return type(filled[0].specifies_role).__name__
        return specified.label or self.fragment_name(fragment=specified)

    @staticmethod
    def quantity(*, parameter: ParameterSpecification) -> str:
        """
        :param parameter: A parameter of the description.
        :return: The name of the quantity it names, or its label when it names none.
        """
        if parameter.has_parameter_definition is None:
            return parameter.label
        return TermName(iri=parameter.has_parameter_definition.value).local_name

    def condition(self, *, stated: ConditionSpecification | None) -> str | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The condition as the expression it states; ``None`` for no condition
            and for one stating no expression.
        """
        if stated is None or not stated.has_expression:
            return None
        return " and ".join(
            sorted(
                self.expression(stated=expression)
                for expression in stated.has_expression
            )
        )

    def expression(self, *, stated: Expression) -> str:
        """
        :param stated: An expression of a condition.
        :return: The expression in words: a relation with its arguments, a comparison
            of two quantities, or a negation or a combination of such. What is
            combined comes in alphabetical order, whatever order it was stated in.
        """
        if isinstance(stated, AtomicCondition):
            return self._relation(pattern=stated.has_pattern) + self._scope(
                stated=stated
            )
        if isinstance(stated, Comparison):
            return (
                f"{self.expression(stated=stated.left_operand)} "
                f"{self._operator(operator=stated.operator)} "
                f"{self.expression(stated=stated.right_operand)}"
            )
        if isinstance(stated, ParameterReference):
            return self.quantity(parameter=stated.parameter) + self._scope(
                stated=stated
            )
        operands = sorted(
            self.expression(stated=operand) for operand in stated.has_operand
        )
        if isinstance(stated, Negation):
            return f"not ({operands[0]})"
        joined = " and " if isinstance(stated, Conjunction) else " or "
        return "(" + joined.join(operands) + ")"

    def _relation(self, *, pattern: RelationPattern) -> str:
        """
        :param pattern: A relation said to hold of entities.
        :return: The relation by its name, with each argument by what the ontologies
            call it and the entity bound to it.
        """
        meanings = AttributeDocstrings(
            described_class=ArgumentDefinition
        ).by_member_name()
        bound = sorted(
            pattern.has_argument_binding,
            key=lambda binding: binding.binds_argument.value,
        )
        arguments = ", ".join(
            f"{meanings.get(binding.binds_argument.name, binding.binds_argument.name)}"
            f": {self.entity(specified=binding.binds_entity)}"
            for binding in bound
        )
        return f"{TermName(iri=pattern.uses_relation.value).local_name}({arguments})"

    @staticmethod
    def _scope(*, stated: Expression) -> str:
        """
        :param stated: An expression read in one or more states.
        :return: The states it is read in, in brackets after a space; nothing for
            an expression read in the current state alone or in none.
        """
        scopes = [
            TermName(iri=scope.value).local_name
            for scope in stated.in_scope
            if scope is not StateScope.CURRENT_STATE
        ]
        return f" [{', '.join(scopes)}]" if scopes else ""

    @staticmethod
    def _operator(*, operator: ComparisonOperator) -> str:
        """
        :param operator: The operator of a comparison.
        :return: The sign the operator is written with.
        """
        return {
            ComparisonOperator.EQUAL: "=",
            ComparisonOperator.NOT_EQUAL: "!=",
            ComparisonOperator.LESS_THAN: "<",
            ComparisonOperator.LESS_OR_EQUAL: "<=",
            ComparisonOperator.GREATER_THAN: ">",
            ComparisonOperator.GREATER_OR_EQUAL: ">=",
        }[operator]
