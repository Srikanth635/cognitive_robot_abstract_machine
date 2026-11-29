"""
The tools reading the dependencies between an action's quantities, which a language
model stated and which are kept as hypotheses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.exceptions import QuantityNotOfAction
from llm_reasoner.general_knowledge.generation.dependencies import (
    DependencyJudge,
    QuantityDependency,
)
from llm_reasoner.general_knowledge.generation.dependency_queries import (
    DependencyQueries,
)
from llm_reasoner.general_knowledge.generation.knowledge import DependencyKnowledge
from llm_reasoner.general_knowledge.generation.store import GeneratedDependencies
from llm_reasoner.general_knowledge.profiles import ActionProfile
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.tools import ToolOutcome


# %% names
class DependencyToolFile(PathEnumeration):
    """
    The files defining the tools reading dependencies, each named for its tool.
    """

    LIST_QUANTITY_INPUTS = (
        Path(__file__).parent / "tool_definitions" / "list_quantity_inputs.json"
    )
    """
    What a quantity follows from.
    """

    LIST_DEPENDENT_QUANTITIES = (
        Path(__file__).parent / "tool_definitions" / "list_dependent_quantities.json"
    )
    """
    What follows from a quantity.
    """

    LIST_INDEPENDENT_QUANTITIES = (
        Path(__file__).parent / "tool_definitions" / "list_independent_quantities.json"
    )
    """
    The quantities following from no other.
    """


class DependencyInputKey(StrEnum):
    """
    The key of the input the tools reading dependencies take beyond the action.
    """

    QUANTITY = "quantity"
    """
    The name of the quantity asked about.
    """


class DependencyResultKey(StrEnum):
    """
    The keys of what the tools reading dependencies answer.
    """

    QUANTITY = "quantity"
    """
    The quantity asked about.
    """

    INPUTS = "inputs"
    """
    The quantities a quantity follows from directly.
    """

    INDIRECT_INPUTS = "indirect_inputs"
    """
    The quantities a quantity follows from only through others.
    """

    DEPENDENTS = "dependents"
    """
    The quantities following directly from a quantity.
    """

    INDEPENDENT_QUANTITIES = "independent_quantities"
    """
    The quantities following from no other.
    """

    REASON = "reason"
    """
    Why one quantity follows from another, as it was stated.
    """

    STATED_BY = "stated_by"
    """
    The model that stated the dependencies.
    """


# %% the tools' common ground
@dataclass(kw_only=True)
class DependencyTool(GeneralKnowledgeTool, ABC):
    """
    A tool answering from the dependencies kept for an action, which a model is asked
    for when none are kept.
    """

    knowledge: DependencyKnowledge
    """
    Gives the dependencies between an action's quantities.
    """

    @staticmethod
    def quantities(*, profile: ActionProfile) -> list[ParameterDefinition]:
        """
        :param profile: The profile of an action.
        :return: The quantities the profile declares, in its order.
        """
        return [ParameterDefinition(quantity.iri) for quantity in profile.quantities]

    def graded(
        self, *, quantity: ParameterDefinition, hypothesis: GeneratedDependencies
    ) -> dict[str, Any]:
        """
        :param quantity: A quantity a dependency of the hypothesis names.
        :param hypothesis: The hypothesis naming it.
        :return: The quantity by its name, with the grade the hypothesis is backed by.
        """
        return {
            GradedValueKey.VALUE: DependencyJudge.written_name(quantity=quantity),
            GradedValueKey.GRADE: hypothesis.record.grade.value,
        }


@dataclass(kw_only=True)
class QuantityDependencyTool(DependencyTool, ABC):
    """
    A tool answering about one quantity of one action. A call naming a quantity the
    action's profile does not declare returns that as an error the model can correct.
    """

    @abstractmethod
    def answer_about_quantity(
        self, *, quantity: ParameterDefinition, hypothesis: GeneratedDependencies
    ) -> dict[str, Any]:
        """
        :param quantity: The quantity the call names.
        :param hypothesis: The dependencies kept for the action.
        :return: What the tool answers about the quantity.
        """

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        by_name = {
            DependencyJudge.written_name(quantity=quantity): quantity
            for quantity in self.quantities(profile=profile)
        }
        quantity_name = arguments[DependencyInputKey.QUANTITY]
        if quantity_name not in by_name:
            return ToolOutcome.from_exception(
                error=QuantityNotOfAction(
                    quantity_name=quantity_name,
                    action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
                    declared_quantity_names=list(by_name),
                )
            )
        hypothesis = self.knowledge.current_hypothesis(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION]
        )
        return ToolOutcome(
            content={
                DependencyResultKey.QUANTITY: quantity_name,
                **self.answer_about_quantity(
                    quantity=by_name[quantity_name], hypothesis=hypothesis
                ),
                DependencyResultKey.STATED_BY: hypothesis.record.client_identity,
            }
        )

    def stated(
        self,
        *,
        named: ParameterDefinition,
        dependency: QuantityDependency,
        hypothesis: GeneratedDependencies,
    ) -> dict[str, Any]:
        """
        :param named: The quantity of the dependency the answer names.
        :param dependency: A dependency of the hypothesis.
        :param hypothesis: The hypothesis stating it.
        :return: That quantity with its grade and the reason the dependency was stated
            with.
        """
        return {
            **self.graded(quantity=named, hypothesis=hypothesis),
            DependencyResultKey.REASON: dependency.reason,
        }


# %% the tools
@dataclass(kw_only=True)
class ListQuantityInputs(QuantityDependencyTool):
    """
    Answers what the value of a quantity follows from, directly and through others.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DependencyToolFile.LIST_QUANTITY_INPUTS

    def answer_about_quantity(
        self, *, quantity: ParameterDefinition, hypothesis: GeneratedDependencies
    ) -> dict[str, Any]:
        queries = DependencyQueries(dependencies=hypothesis.dependencies)
        return {
            DependencyResultKey.INPUTS: [
                self.stated(
                    named=dependency.depends_on,
                    dependency=dependency,
                    hypothesis=hypothesis,
                )
                for dependency in queries.input_dependencies(quantity=quantity)
            ],
            DependencyResultKey.INDIRECT_INPUTS: [
                self.graded(quantity=reached, hypothesis=hypothesis)
                for reached in queries.indirect_inputs(quantity=quantity)
            ],
        }


@dataclass(kw_only=True)
class ListDependentQuantities(QuantityDependencyTool):
    """
    Answers which quantities follow directly from a quantity.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DependencyToolFile.LIST_DEPENDENT_QUANTITIES

    def answer_about_quantity(
        self, *, quantity: ParameterDefinition, hypothesis: GeneratedDependencies
    ) -> dict[str, Any]:
        queries = DependencyQueries(dependencies=hypothesis.dependencies)
        return {
            DependencyResultKey.DEPENDENTS: [
                self.stated(
                    named=dependency.quantity,
                    dependency=dependency,
                    hypothesis=hypothesis,
                )
                for dependency in queries.output_dependencies(quantity=quantity)
            ]
        }


@dataclass(kw_only=True)
class ListIndependentQuantities(DependencyTool):
    """
    Answers which quantities of an action follow from no other. No model is asked about
    an action whose profile declares no quantity.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DependencyToolFile.LIST_INDEPENDENT_QUANTITIES

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        quantities = self.quantities(profile=profile)
        if not quantities:
            return ToolOutcome(
                content={
                    DependencyResultKey.INDEPENDENT_QUANTITIES: [],
                    DependencyResultKey.STATED_BY: None,
                }
            )
        hypothesis = self.knowledge.current_hypothesis(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION]
        )
        queries = DependencyQueries(dependencies=hypothesis.dependencies)
        return ToolOutcome(
            content={
                DependencyResultKey.INDEPENDENT_QUANTITIES: [
                    self.graded(quantity=quantity, hypothesis=hypothesis)
                    for quantity in queries.independent_quantities(
                        quantities=quantities
                    )
                ],
                DependencyResultKey.STATED_BY: hypothesis.record.client_identity,
            }
        )


# %% the catalogue
@dataclass(kw_only=True)
class DependencyToolCatalogue:
    """
    The tools reading the dependencies between an action's quantities.
    """

    knowledge: DependencyKnowledge
    """
    Gives the dependencies the tools answer from.
    """

    def tools(self) -> list[DependencyTool]:
        """
        :return: One tool per lookup of dependencies, in the order of the files
            defining them.
        """
        tool_classes: list[type[DependencyTool]] = [
            ListQuantityInputs,
            ListDependentQuantities,
            ListIndependentQuantities,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
