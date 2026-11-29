"""
The predefined queries over the physical and dynamical model of a stereotype, each asked
in the entity query language: the variables by their role, the equations, which variable
follows from which, and which property of which thing gives a quantity its value.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, in_, not_, variable
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
    ParameterDefinition,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.dynamics_control import (
    DynamicalModelSpecification,
    VariableAssignment,
    VariableRole,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    ModelEquation,
    ModelVariable,
    PhysicalPropertySpecification,
)


# %% the queries
@dataclass(kw_only=True)
class DynamicalModelQueries:
    """
    The questions asked of the physical and dynamical model of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    # %% the model and its variables
    def model(self) -> DynamicalModelSpecification:
        """
        :return: The dynamical model of the action.
        :raises ViewNotStated: When the stereotype states none.
        """
        stated = variable(DynamicalModelSpecification, domain=self.stereotype.fragments)
        found = list(an(entity(stated)).evaluate())
        if not found:
            raise ViewNotStated(
                required_class_name=DynamicalModelSpecification.__name__,
                action_class_name=self.stereotype.action_class_name,
            )
        return found[0]

    def assignment(self, *, model_variable: ModelVariable) -> VariableAssignment | None:
        """
        :param model_variable: A variable of the model.
        :return: What gives the variable its role, ``None`` for a variable given none.
        """
        assignment = variable(VariableAssignment, domain=self.stereotype.fragments)
        found = list(
            an(
                entity(assignment).where(assignment.variable == model_variable)
            ).evaluate()
        )
        return found[0] if found else None

    def variables_in_role(self, *, role: VariableRole) -> list[ModelVariable]:
        """
        :param role: A role, such as state or input.
        :return: The variables given the role, in the order of their positions.
        """
        assignment = variable(VariableAssignment, domain=self.stereotype.fragments)
        found = an(entity(assignment).where(assignment.role == role)).evaluate()
        return [
            placed.variable
            for placed in sorted(found, key=lambda placed: placed.position or 0)
        ]

    def variables_standing_for(
        self, *, quantity: ParameterDefinition
    ) -> list[ModelVariable]:
        """
        :param quantity: A quantity of the action.
        :return: The variables standing for the quantity.
        """
        stated = self._variable()
        return list(
            an(
                entity(stated).where(
                    stated.parameter.has_parameter_definition == quantity
                )
            ).evaluate()
        )

    def variables_without_quantity(self) -> list[ModelVariable]:
        """
        :return: The variables standing for no quantity of the action: what the model
            needs and the action does not name.
        """
        return [
            stated for stated in self.model().has_variable if stated.parameter is None
        ]

    # %% the equations and what follows from what
    def equation_determining(
        self, *, model_variable: ModelVariable
    ) -> ModelEquation | None:
        """
        :param model_variable: A variable of the model.
        :return: The equation giving the variable, ``None`` for one no equation gives.
        """
        equation = self._equation()
        found = list(
            an(
                entity(equation).where(equation.determines_variable == model_variable)
            ).evaluate()
        )
        return found[0] if found else None

    def direct_inputs(self, *, model_variable: ModelVariable) -> list[ModelVariable]:
        """
        :param model_variable: A variable of the model.
        :return: The other variables its equation uses: what it directly follows from.
        """
        equation = self.equation_determining(model_variable=model_variable)
        if equation is None:
            return []
        return [used for used in equation.uses_variable if used is not model_variable]

    def indirect_inputs(self, *, model_variable: ModelVariable) -> list[ModelVariable]:
        """
        :param model_variable: A variable of the model.
        :return: The variables it follows from only through others, each once, in the
            order reached.
        """
        direct = self.direct_inputs(model_variable=model_variable)
        settled = {id(known) for known in (model_variable, *direct)}
        reached: list[ModelVariable] = []
        pending = list(direct)
        while pending:
            for further in self.direct_inputs(model_variable=pending.pop(0)):
                if id(further) in settled:
                    continue
                settled.add(id(further))
                reached.append(further)
                pending.append(further)
        return reached

    def variables_following_from(
        self, *, model_variable: ModelVariable
    ) -> list[ModelVariable]:
        """
        :param model_variable: A variable of the model.
        :return: The other variables whose equation uses it: what directly follows
            from it.
        """
        equation = self._equation()
        found = an(
            entity(equation).where(in_(model_variable, equation.uses_variable))
        ).evaluate()
        return [
            using.determines_variable
            for using in found
            if using.determines_variable is not None
            and using.determines_variable is not model_variable
        ]

    def independent_variables(self) -> list[ModelVariable]:
        """
        :return: The variables no equation determines: what the model takes from
            outside.
        """
        determined = [
            equation.determines_variable
            for equation in self.model().has_equation
            if equation.determines_variable is not None
        ]
        stated = self._variable()
        return list(an(entity(stated).where(not_(in_(stated, determined)))).evaluate())

    # %% the physical properties
    def properties(self) -> list[PhysicalPropertySpecification]:
        """
        :return: Every physical property the stereotype states.
        """
        return list(an(entity(self._property())).evaluate())

    def properties_describing(
        self, *, described: EntitySpecification
    ) -> list[PhysicalPropertySpecification]:
        """
        :param described: The specification of an entity.
        :return: The physical properties stated of the entity.
        """
        stated = self._property()
        return list(
            an(entity(stated).where(stated.describes_entity == described)).evaluate()
        )

    def properties_giving(
        self, *, parameter: ParameterSpecification
    ) -> list[PhysicalPropertySpecification]:
        """
        :param parameter: A quantity of the action.
        :return: The physical properties giving the quantity its value.
        """
        stated = self._property()
        return list(
            an(entity(stated).where(stated.value_parameter == parameter)).evaluate()
        )

    # %% what the queries range over
    def _variable(self) -> Any:
        """
        :return: A variable ranging over the model variables of the stereotype.
        """
        return variable(ModelVariable, domain=self.stereotype.fragments)

    def _equation(self) -> Any:
        """
        :return: A variable ranging over the equations of the stereotype.
        """
        return variable(ModelEquation, domain=self.stereotype.fragments)

    def _property(self) -> Any:
        """
        :return: A variable ranging over the physical properties of the stereotype.
        """
        return variable(PhysicalPropertySpecification, domain=self.stereotype.fragments)
