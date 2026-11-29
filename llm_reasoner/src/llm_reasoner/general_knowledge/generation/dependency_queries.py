"""
The predefined queries over the dependencies between an action's quantities, each asked
in the entity query language.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, in_, not_, variable

from llm_reasoner.general_knowledge.generation.dependencies import (
    QuantityDependencies,
    QuantityDependency,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)


# %% the queries
@dataclass(kw_only=True)
class DependencyQueries:
    """
    The questions asked of the dependencies between the quantities of one action.
    """

    dependencies: QuantityDependencies
    """
    The dependencies asked about.
    """

    def input_dependencies(
        self, *, quantity: ParameterDefinition
    ) -> list[QuantityDependency]:
        """
        :param quantity: A quantity.
        :return: The dependencies stating what the quantity directly follows from.
        """
        dependency = variable(QuantityDependency, domain=self.dependencies.dependencies)
        return list(
            an(entity(dependency).where(dependency.quantity == quantity)).evaluate()
        )

    def output_dependencies(
        self, *, quantity: ParameterDefinition
    ) -> list[QuantityDependency]:
        """
        :param quantity: A quantity.
        :return: The dependencies stating what directly follows from the quantity.
        """
        dependency = variable(QuantityDependency, domain=self.dependencies.dependencies)
        return list(
            an(entity(dependency).where(dependency.depends_on == quantity)).evaluate()
        )

    def independent_quantities(
        self, *, quantities: list[ParameterDefinition]
    ) -> list[ParameterDefinition]:
        """
        :param quantities: The quantities of the action.
        :return: Those of them that follow from no other quantity, in their order.
        """
        following = {
            dependency.quantity for dependency in self.dependencies.dependencies
        }
        if not following:
            return list(quantities)
        quantity = variable(ParameterDefinition, domain=quantities)
        return list(
            an(entity(quantity).where(not_(in_(quantity, list(following))))).evaluate()
        )

    def indirect_inputs(
        self, *, quantity: ParameterDefinition
    ) -> list[ParameterDefinition]:
        """
        :param quantity: A quantity.
        :return: The quantities the quantity follows from only through others, in the
            order they are reached.
        """
        direct = [
            dependency.depends_on
            for dependency in self.input_dependencies(quantity=quantity)
        ]
        reached: list[ParameterDefinition] = []
        pending = list(direct)
        while pending:
            for dependency in self.input_dependencies(quantity=pending.pop(0)):
                further = dependency.depends_on
                if further not in direct and further not in reached:
                    reached.append(further)
                    pending.append(further)
        return reached
