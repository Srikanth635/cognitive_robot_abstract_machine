"""
What the tools reading a view of an action's description have in common, and the tool
saying which parts of a description are not written yet.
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
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.terms import FieldLinkKind, TermName
from llm_reasoner.tools import ToolOutcome


# %% names
class DescriptionToolFile(PathEnumeration):
    """
    The files defining the tools reading a description as a whole.
    """

    LIST_OPEN_DESCRIPTION_PARTS = (
        Path(__file__).parent / "tool_definitions" / "list_open_description_parts.json"
    )
    """
    What the description does not state yet.
    """


class DescriptionResultKey(StrEnum):
    """
    The keys every tool reading a description answers with.
    """

    STATED_BY = "stated_by"
    """
    The model that stated what a tool answers from.
    """

    WRITTEN_VIEWS = "written_views"
    """
    The views written into a description so far.
    """

    VIEW = "view"
    """
    The name of a view.
    """

    OPEN_PARTS = "open_parts"
    """
    What a description does not state yet.
    """

    FIELD = "field"
    """
    The field of the description an open part belongs in.
    """

    BROKEN_RULES = "broken_rules"
    """
    The kept parts of a description that break a rule of the ontologies.
    """

    RULE = "rule"
    """
    The name of a rule a part breaks.
    """

    PART = "part"
    """
    The name the description refers to a part by.
    """

    REASON = "reason"
    """
    What a part fails to meet, in the words of the rule.
    """

    NEEDS = "needs"
    """
    What an open part has to be.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class ViewAnswers:
    """
    One kept description, as the tools reading a view of it state its parts.
    """

    kept: KeptDescription
    """
    The description answered from.
    """

    @property
    def wording(self) -> DescriptionWording:
        """
        Puts the description's fragments into words.
        """
        return DescriptionWording(stereotype=self.kept.stereotype)

    def graded(self, *, value: Any) -> dict[str, Any]:
        """
        :param value: A value the description states.
        :return: The value with the grade the description is backed by.
        """
        return {
            GradedValueKey.VALUE: value,
            GradedValueKey.GRADE: self.kept.record.grade.value,
        }

    def condition(self, *, stated: ConditionSpecification | None) -> dict | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The condition in words with its grade; ``None`` for no condition and
            for one stating no expression.
        """
        worded = self.wording.condition(stated=stated)
        return None if worded is None else self.graded(value=worded)

    def condition_words(self, *, stated: ConditionSpecification | None) -> str | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The condition as the expression it states, or, for a condition
            stating none, as its label; ``None`` for no condition and for one
            stating neither.
        """
        if stated is None:
            return None
        return self.wording.condition(stated=stated) or stated.label or None

    @staticmethod
    def setting_field_name(*, parameter: ParameterSpecification) -> str | None:
        """
        :param parameter: A parameter of the description.
        :return: The Python name of the field of the executed action that takes the
            parameter's value; ``None`` for a quantity no field takes.
        """
        definition = parameter.has_parameter_definition
        if definition is None:
            return None
        fields = [
            link.field.python_field_name
            for link in definition.field_links
            if link.kind is FieldLinkKind.GIVES_VALUE
        ]
        return fields[0] if fields else None

    @staticmethod
    def required_origin_name(*, parameter: ParameterSpecification) -> str | None:
        """
        :param parameter: A parameter of the description.
        :return: The name of where the parameter's value has to come from; ``None``
            for a parameter naming no quantity.
        """
        definition = parameter.has_parameter_definition
        if definition is None:
            return None
        return TermName(iri=definition.required_origin.value).local_name


# %% the tools' common ground
@dataclass(kw_only=True)
class DescriptionViewTool(GeneralKnowledgeTool, ABC):
    """
    A tool answering from views kept for an action, which a model is asked to write
    where one is not kept.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action with the views asked for.
    """

    @classproperty
    @abstractmethod
    def views(cls) -> tuple[DescriptionSlice, ...]:
        """
        The views the tool answers from.
        """

    @abstractmethod
    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        """
        :param kept: The description of the action the call names, with the tool's
            views written into it.
        :param arguments: The input of the call.
        :return: What the tool answers, or an error as data the model can correct.
        """

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kept = self.knowledge.current_description(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slices=list(self.views),
        )
        answered = self.answer_about_description(kept=kept, arguments=arguments)
        if isinstance(answered, ToolOutcome):
            return answered
        view_names = [view.name for view in self.views]
        writers = dict.fromkeys(
            written.client_identity
            for written in kept.record.slices
            if written.slice_name in view_names
        )
        return ToolOutcome(
            content={**answered, DescriptionResultKey.STATED_BY: ", ".join(writers)}
        )


# %% what is still open
@dataclass(kw_only=True)
class ListOpenDescriptionParts(GeneralKnowledgeTool):
    """
    Answers which parts the ontologies require of an action's description are not
    stated yet, and which kept parts break a rule. It asks no model: it reads what is
    kept, or what the ontologies state.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action as it is kept.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DescriptionToolFile.LIST_OPEN_DESCRIPTION_PARTS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kept = self.knowledge.current_description(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slices=[],
        )
        assessment = self.knowledge.writer.suite.assess(stereotype=kept.stereotype)
        return ToolOutcome(
            content={
                DescriptionResultKey.WRITTEN_VIEWS: [
                    {
                        DescriptionResultKey.VIEW: written.slice_name,
                        DescriptionResultKey.STATED_BY: written.client_identity,
                    }
                    for written in kept.record.slices
                ],
                DescriptionResultKey.OPEN_PARTS: [
                    {
                        DescriptionResultKey.FIELD: part.field_name,
                        DescriptionResultKey.NEEDS: (
                            part.requirement
                            if part.required_class is None
                            else part.required_class.__name__
                        ),
                    }
                    for part in assessment.open_parts
                    if part.fragment is kept.stereotype.description
                ],
                DescriptionResultKey.BROKEN_RULES: [
                    {
                        DescriptionResultKey.RULE: fault.rule,
                        DescriptionResultKey.PART: kept.stereotype.identifiers.get(
                            id(fault.fragment)
                        ),
                        DescriptionResultKey.REASON: fault.reason,
                    }
                    for fault in assessment.faults
                ],
            }
        )
