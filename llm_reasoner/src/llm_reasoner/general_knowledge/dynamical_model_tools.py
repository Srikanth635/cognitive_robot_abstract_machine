"""
The tools reading the physical and dynamical model of an action: its variables by their
role, its equations, what a quantity follows from, and which property of which thing
gives a quantity its value, as a language model stated it.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.dynamical_model_queries import (
    DynamicalModelQueries,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.general_knowledge.exceptions import QuantityNotOfAction
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeInputKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.dynamics_control import (
    VariableRole,
)
from llm_reasoner.ontology.vocabulary.generated.physics_control.physical_models import (
    ModelEquation,
    ModelVariable,
    PhysicalPropertySpecification,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolOutcome


# %% names
class DynamicalModelToolFile(PathEnumeration):
    """
    The files defining the tools reading the physical and dynamical model, each named
    for its tool.
    """

    DESCRIBE_DYNAMICAL_MODEL = (
        Path(__file__).parent / "tool_definitions" / "describe_dynamical_model.json"
    )
    """
    The variables by their role, with what the model assumes and represents.
    """

    LIST_MODEL_EQUATIONS = (
        Path(__file__).parent / "tool_definitions" / "list_model_equations.json"
    )
    """
    The equations, each with what it determines and what it uses.
    """

    LIST_QUANTITY_DEPENDENCIES = (
        Path(__file__).parent / "tool_definitions" / "list_quantity_dependencies.json"
    )
    """
    What one quantity follows from and what follows from it.
    """

    LIST_PHYSICAL_PROPERTIES = (
        Path(__file__).parent / "tool_definitions" / "list_physical_properties.json"
    )
    """
    Which property of which thing gives a quantity its value.
    """


class DynamicalModelInputKey(StrEnum):
    """
    The keys of the inputs the tools take beside the action.
    """

    QUANTITY = "quantity"
    """
    The name of the quantity asked about.
    """


class EquationKind(StrEnum):
    """
    What an equation of a dynamical model gives.
    """

    CHANGE = "change"
    """
    How a state changes over time.
    """

    OUTPUT = "output"
    """
    An output from the states and inputs.
    """

    ALGEBRAIC = "algebraic"
    """
    One quantity from others, at one time.
    """


class DynamicalModelResultKey(StrEnum):
    """
    The keys of what the tools reading the physical and dynamical model answer.
    """

    STATES = "states"
    """
    The variables that change over time.
    """

    INPUTS = "inputs"
    """
    The variables the robot sets.
    """

    OUTPUTS = "outputs"
    """
    The variables observed and judged.
    """

    DISTURBANCES = "disturbances"
    """
    The variables acting from outside.
    """

    CONSTANTS = "constants"
    """
    The variables keeping one value while the action runs.
    """

    SYMBOL = "symbol"
    """
    The symbol a variable is written by.
    """

    QUANTITY = "quantity"
    """
    The name of the quantity a variable stands for.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    PYTHON_FIELD = "python_field"
    """
    The field of the executed action that sets a quantity.
    """

    ASSUMPTIONS = "assumptions"
    """
    What the model takes for granted.
    """

    APPLIES_WHEN = "applies_when"
    """
    Where the model applies.
    """

    REPRESENTS = "represents"
    """
    The causal mechanisms the model represents, by their labels.
    """

    WITHOUT_QUANTITY = "without_quantity"
    """
    The variables standing for no quantity of the action.
    """

    EQUATIONS = "equations"
    """
    The equations of the model.
    """

    KIND = "kind"
    """
    What an equation gives.
    """

    DETERMINES = "determines"
    """
    The variable an equation gives.
    """

    USES = "uses"
    """
    The variables an equation takes.
    """

    INDEPENDENT = "independent"
    """
    The variables no equation determines.
    """

    VARIABLES = "variables"
    """
    The variables standing for the quantity asked about.
    """

    ROLE = "role"
    """
    The role a variable plays in the system.
    """

    DETERMINED_BY = "determined_by"
    """
    The text of the equation giving a variable.
    """

    FOLLOWS_FROM = "follows_from"
    """
    The variables a variable directly follows from.
    """

    INDIRECTLY_FROM = "indirectly_from"
    """
    The variables a variable follows from only through others.
    """

    LEADS_TO = "leads_to"
    """
    The variables directly following from a variable.
    """

    PROPERTIES = "properties"
    """
    The physical properties of the action's things.
    """

    OF = "of"
    """
    The thing a property is a property of.
    """

    GIVES = "gives"
    """
    The quantity a property gives its value.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where the value of a quantity has to come from.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class DynamicalModelAnswers(ViewAnswers):
    """
    The physical and dynamical model of one kept description, as the tools state its
    parts.
    """

    @property
    def queries(self) -> DynamicalModelQueries:
        """
        The queries over the description's physical and dynamical model.
        """
        return DynamicalModelQueries(stereotype=self.kept.stereotype)

    def quantity_name(self, *, model_variable: ModelVariable) -> str | None:
        """
        :param model_variable: A variable of the model.
        :return: The name of the quantity it stands for, ``None`` for one standing for
            none.
        """
        if model_variable.parameter is None:
            return None
        return self.wording.quantity(parameter=model_variable.parameter)

    def named_variable(self, *, model_variable: ModelVariable) -> dict[str, Any]:
        """
        :param model_variable: A variable of the model.
        :return: The variable by its symbol and the quantity it stands for.
        """
        return {
            DynamicalModelResultKey.SYMBOL: model_variable.symbol,
            DynamicalModelResultKey.QUANTITY: self.quantity_name(
                model_variable=model_variable
            ),
        }

    def described_variable(self, *, model_variable: ModelVariable) -> dict[str, Any]:
        """
        :param model_variable: A variable of the model.
        :return: The variable: its symbol with its grade, its quantity, its label and
            the field of the executed action that sets the quantity.
        """
        parameter = model_variable.parameter
        return {
            **self.graded(value=model_variable.symbol),
            DynamicalModelResultKey.QUANTITY: self.quantity_name(
                model_variable=model_variable
            ),
            DynamicalModelResultKey.LABEL: model_variable.label,
            DynamicalModelResultKey.PYTHON_FIELD: (
                None
                if parameter is None
                else self.setting_field_name(parameter=parameter)
            ),
        }

    def equation_kind(self, *, equation: ModelEquation) -> EquationKind:
        """
        :param equation: An equation of the model.
        :return: What the equation gives, by how the model lists it.
        """
        model = self.queries.model()
        if any(equation is listed for listed in model.evolution_equation):
            return EquationKind.CHANGE
        if any(equation is listed for listed in model.output_equation):
            return EquationKind.OUTPUT
        return EquationKind.ALGEBRAIC

    def equation(self, *, stated: ModelEquation) -> dict[str, Any]:
        """
        :param stated: An equation of the model.
        :return: The equation: its text with its grade, its label, what it gives, the
            variable it determines and the variables it uses.
        """
        determined = stated.determines_variable
        return {
            **self.graded(value=stated.expression_text),
            DynamicalModelResultKey.LABEL: stated.label,
            DynamicalModelResultKey.KIND: self.equation_kind(equation=stated),
            DynamicalModelResultKey.DETERMINES: (
                None
                if determined is None
                else self.named_variable(model_variable=determined)
            ),
            DynamicalModelResultKey.USES: [
                self.named_variable(model_variable=used)
                for used in stated.uses_variable
            ],
        }

    def dependence(self, *, model_variable: ModelVariable) -> dict[str, Any]:
        """
        :param model_variable: A variable of the model.
        :return: The variable: its symbol with its grade, its role, the equation
            giving it, what it follows from directly and through others, and what
            follows from it.
        """
        queries = self.queries
        assignment = queries.assignment(model_variable=model_variable)
        equation = queries.equation_determining(model_variable=model_variable)
        return {
            **self.graded(value=model_variable.symbol),
            DynamicalModelResultKey.ROLE: (
                None
                if assignment is None or assignment.role is None
                else TermName(iri=assignment.role.value).local_name
            ),
            DynamicalModelResultKey.DETERMINED_BY: (
                None if equation is None else equation.expression_text
            ),
            DynamicalModelResultKey.FOLLOWS_FROM: [
                self.named_variable(model_variable=direct)
                for direct in queries.direct_inputs(model_variable=model_variable)
            ],
            DynamicalModelResultKey.INDIRECTLY_FROM: [
                self.named_variable(model_variable=indirect)
                for indirect in queries.indirect_inputs(model_variable=model_variable)
            ],
            DynamicalModelResultKey.LEADS_TO: [
                self.named_variable(model_variable=following)
                for following in queries.variables_following_from(
                    model_variable=model_variable
                )
            ],
        }

    def physical_property(
        self, *, stated: PhysicalPropertySpecification
    ) -> dict[str, Any]:
        """
        :param stated: A physical property.
        :return: The property: its kind with its grade, the thing it is a property of,
            the quantity it gives its value, where that value has to come from, and
            its label.
        """
        parameter = stated.value_parameter
        return {
            **self.graded(
                value=(
                    None
                    if stated.property_kind is None
                    else TermName(iri=stated.property_kind.value).local_name
                )
            ),
            DynamicalModelResultKey.OF: (
                None
                if stated.describes_entity is None
                else self.wording.entity(specified=stated.describes_entity)
            ),
            DynamicalModelResultKey.GIVES: (
                None
                if parameter is None
                else self.wording.quantity(parameter=parameter)
            ),
            DynamicalModelResultKey.REQUIRED_ORIGIN: (
                None
                if parameter is None
                else self.required_origin_name(parameter=parameter)
            ),
            DynamicalModelResultKey.LABEL: stated.label,
        }


# %% the tools
@dataclass(kw_only=True)
class DynamicalModelTool(DescriptionViewTool):
    """
    A tool answering from the physical and dynamical model, which names the mechanisms
    of the causal view it represents and so has that view written first.
    """

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.causal_model, DescriptionViews.dynamical_model)


@dataclass(kw_only=True)
class QuantityAskingTool(DescriptionViewTool, ABC):
    """
    A tool answering about one quantity of one action. A call naming a quantity the
    action's profile does not declare returns that as an error the model can correct.
    """

    def quantity_asked_about(
        self, *, arguments: Mapping[str, Any]
    ) -> ParameterDefinition | ToolOutcome:
        """
        :param arguments: The input of a call.
        :return: The quantity the call names, or, for a quantity the action's profile
            does not declare, that as an error the model can correct.
        """
        action_class_name = arguments[GeneralKnowledgeInputKey.ACTION]
        declared = {
            TermName(iri=quantity.iri).local_name: ParameterDefinition(quantity.iri)
            for quantity in self.profiles.profile_of(
                action_class_name=action_class_name
            ).quantities
        }
        quantity_name = arguments[DynamicalModelInputKey.QUANTITY]
        if quantity_name not in declared:
            return ToolOutcome.from_exception(
                error=QuantityNotOfAction(
                    quantity_name=quantity_name,
                    action_class_name=action_class_name,
                    declared_quantity_names=list(declared),
                )
            )
        return declared[quantity_name]


@dataclass(kw_only=True)
class DescribeDynamicalModel(DynamicalModelTool):
    """
    Answers which variables the action has as a dynamical system and what its model
    assumes and represents.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DynamicalModelToolFile.DESCRIBE_DYNAMICAL_MODEL

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = DynamicalModelAnswers(kept=kept)
        queries = answers.queries
        model = queries.model()
        by_role = {
            DynamicalModelResultKey.STATES: VariableRole.STATE,
            DynamicalModelResultKey.INPUTS: VariableRole.INPUT,
            DynamicalModelResultKey.OUTPUTS: VariableRole.OUTPUT,
            DynamicalModelResultKey.DISTURBANCES: VariableRole.DISTURBANCE,
            DynamicalModelResultKey.CONSTANTS: VariableRole.CONSTANT,
        }
        return {
            **{
                key: [
                    answers.described_variable(model_variable=in_role)
                    for in_role in queries.variables_in_role(role=role)
                ]
                for key, role in by_role.items()
            },
            DynamicalModelResultKey.ASSUMPTIONS: [
                answers.condition_words(stated=assumed) for assumed in model.assumption
            ],
            DynamicalModelResultKey.APPLIES_WHEN: [
                answers.condition_words(stated=applying)
                for applying in model.has_applicability
            ],
            DynamicalModelResultKey.REPRESENTS: [
                mechanism.label for mechanism in model.realizes_mechanism
            ],
            DynamicalModelResultKey.WITHOUT_QUANTITY: [
                unnamed.symbol for unnamed in queries.variables_without_quantity()
            ],
        }


@dataclass(kw_only=True)
class ListModelEquations(DynamicalModelTool):
    """
    Answers which equations the model of an action has and which variables none of
    them determines.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DynamicalModelToolFile.LIST_MODEL_EQUATIONS

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = DynamicalModelAnswers(kept=kept)
        queries = answers.queries
        return {
            DynamicalModelResultKey.EQUATIONS: [
                answers.equation(stated=stated)
                for stated in queries.model().has_equation
            ],
            DynamicalModelResultKey.INDEPENDENT: [
                answers.named_variable(model_variable=independent)
                for independent in queries.independent_variables()
            ],
        }


@dataclass(kw_only=True)
class ListQuantityDependencies(QuantityAskingTool, DynamicalModelTool):
    """
    Answers what one quantity of an action follows from and what follows from it, by
    the equations of its model. A call naming a quantity the action's profile does not
    declare returns that as an error the model can correct.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DynamicalModelToolFile.LIST_QUANTITY_DEPENDENCIES

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        quantity = self.quantity_asked_about(arguments=arguments)
        if isinstance(quantity, ToolOutcome):
            return quantity
        answers = DynamicalModelAnswers(kept=kept)
        return {
            DynamicalModelResultKey.QUANTITY: arguments[
                DynamicalModelInputKey.QUANTITY
            ],
            DynamicalModelResultKey.VARIABLES: [
                answers.dependence(model_variable=standing)
                for standing in answers.queries.variables_standing_for(
                    quantity=quantity
                )
            ],
        }


@dataclass(kw_only=True)
class ListPhysicalProperties(DynamicalModelTool):
    """
    Answers which physical property of which thing gives a quantity of an action its
    value.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DynamicalModelToolFile.LIST_PHYSICAL_PROPERTIES

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = DynamicalModelAnswers(kept=kept)
        return {
            DynamicalModelResultKey.PROPERTIES: [
                answers.physical_property(stated=stated)
                for stated in answers.queries.properties()
            ]
        }


# %% the catalogue
@dataclass(kw_only=True)
class DynamicalModelToolCatalogue:
    """
    The tools reading the physical and dynamical model of an action.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[DescriptionViewTool]] = [
            DescribeDynamicalModel,
            ListModelEquations,
            ListQuantityDependencies,
            ListPhysicalProperties,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
