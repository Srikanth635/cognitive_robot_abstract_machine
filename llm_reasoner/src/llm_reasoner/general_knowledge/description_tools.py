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
from llm_reasoner.general_knowledge.description.assessment import OpenPart
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.narrowed_reading import (
    NarrowedReading,
)
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.exceptions import (
    KindsNotAnswered,
    RoleNotOfAction,
)
from llm_reasoner.general_knowledge.profiles import ActionProfile
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    ParameterSpecification,
)
from llm_reasoner.ontology.acceptance.rules import Violation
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


class SpecialisationInputKey(StrEnum):
    """
    The key of the input by which a tool is asked about an action for the kinds a
    request names.
    """

    KINDS = "kinds"
    """
    The kind a request names for a role, by the name of the role.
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
    def open_part(*, part: OpenPart) -> dict[str, Any]:
        """
        :param part: Something the ontologies require that is not stated.
        :return: The field it belongs in and what it has to be.
        """
        return {
            DescriptionResultKey.FIELD: part.field_name,
            DescriptionResultKey.NEEDS: (
                part.requirement
                if part.required_class is None
                else part.required_class.__name__
            ),
        }

    def broken_rule(self, *, fault: Violation) -> dict[str, Any]:
        """
        :param fault: A rule of the ontologies a kept part breaks.
        :return: The rule, the name of the part and what the part fails to meet.
        """
        return {
            DescriptionResultKey.RULE: fault.rule,
            DescriptionResultKey.PART: self.kept.stereotype.identifiers.get(
                id(fault.fragment)
            ),
            DescriptionResultKey.REASON: fault.reason,
        }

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


# %% asking for kinds
@dataclass(kw_only=True)
class KindsAsking:
    """
    Reads the kinds a call names for what fills roles of an action. A call naming a
    kind for a role the action lacks is answered with that as an error the model can
    correct.
    """

    @staticmethod
    def kinds_asked_about(
        *, profile: ActionProfile, arguments: Mapping[str, Any]
    ) -> RequestedKinds | ToolOutcome:
        """
        :param profile: The profile of the action the call names.
        :param arguments: The input of the call, which names kinds.
        :return: The kinds the call names, or, where it names a kind for a role the
            action lacks, that as an error the model can correct.
        """
        kinds = RequestedKinds(kind_by_role=arguments[SpecialisationInputKey.KINDS])
        declared = [role.local_name for role in profile.roles]
        for role_name in kinds.kind_by_role:
            if role_name not in declared:
                return ToolOutcome.from_exception(
                    error=RoleNotOfAction(
                        role_name=role_name,
                        action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
                        role_names=declared,
                    )
                )
        return kinds


# %% the tools' common ground
@dataclass(kw_only=True)
class DescriptionViewTool(GeneralKnowledgeTool, KindsAsking, ABC):
    """
    A tool answering from views kept for an action, which a model is asked to write
    where one is not kept.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action with the views asked for.
    """

    specialisations: Specialisations | None = None
    """
    Gives the description for the kinds a request names; ``None`` for a tool
    answering of actions in general only.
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
        kept = self._description_asked_about(profile=profile, arguments=arguments)
        if isinstance(kept, ToolOutcome):
            return kept
        answered = self.answer_about_description(kept=kept, arguments=arguments)
        if isinstance(answered, ToolOutcome):
            return answered
        slice_names = [
            name
            for view in self.views
            for name in (
                view.name,
                SpecialisationViews.name_for_kinds(view_name=view.name),
            )
        ]
        writers = dict.fromkeys(
            written.client_identity
            for written in kept.record.slices
            if written.slice_name in slice_names
        )
        return ToolOutcome(
            content={**answered, DescriptionResultKey.STATED_BY: ", ".join(writers)}
        )

    def _description_asked_about(
        self, *, profile: ActionProfile, arguments: Mapping[str, Any]
    ) -> KeptDescription | ToolOutcome:
        """
        :param profile: The profile of the action the call names.
        :param arguments: The input of the call.
        :return: The description the tool answers from, with its views written: of
            the action in general, or, where the call names kinds, of the narrower
            action, read without what the kinds set aside. An error the model can
            correct where the kinds cannot be answered for.
        """
        action_class_name = arguments[GeneralKnowledgeInputKey.ACTION]
        if SpecialisationInputKey.KINDS not in arguments:
            return self.knowledge.current_description(
                action_class_name=action_class_name,
                description_slices=list(self.views),
            )
        if self.specialisations is None:
            return ToolOutcome.from_exception(
                error=KindsNotAnswered(tool_name=self.definition.name)
            )
        kinds = self.kinds_asked_about(profile=profile, arguments=arguments)
        if isinstance(kinds, ToolOutcome):
            return kinds
        specialised = self.specialisations.current_specialisation(
            action_class_name=action_class_name, kinds=kinds, views=self.views
        )
        return NarrowedReading(
            vocabulary=self.knowledge.writer.profiles.queries.vocabulary
        ).narrowed(kept=specialised)


# %% the tools of one view
@dataclass(kw_only=True)
class ViewToolCatalogue(ABC):
    """
    The tools reading one view of an action's description.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    specialisations: Specialisations | None = None
    """
    Gives the descriptions for the kinds a request names; ``None`` where the tools
    answer of actions in general only.
    """

    @classproperty
    @abstractmethod
    def tool_classes(cls) -> tuple[type[DescriptionViewTool], ...]:
        """
        The classes of the tools, in the order of the files defining them.
        """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles,
                knowledge=self.knowledge,
                specialisations=self.specialisations,
            )
            for tool_class in self.tool_classes
        ]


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
        answers = ViewAnswers(kept=kept)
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
                    answers.open_part(part=part)
                    for part in assessment.open_parts
                    if part.fragment is kept.stereotype.description
                ],
                DescriptionResultKey.BROKEN_RULES: [
                    answers.broken_rule(fault=fault) for fault in assessment.faults
                ],
            }
        )
