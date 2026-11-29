"""
The tools a language model asks the general knowledge by: each answers what the profile
of an action states, as data, taking the action by the name of its class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.profiles import (
    ActionProfile,
    ActionProfiles,
    FieldLink,
)
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome


# %% names
class GeneralKnowledgeToolFile(PathEnumeration):
    """
    The files defining the general knowledge's tools, each named for the tool it defines.
    """

    LIST_DESCRIBED_ACTIONS = (
        Path(__file__).parent / "tool_definitions" / "list_described_actions.json"
    )
    """
    The actions the ontologies describe.
    """

    DESCRIBE_ACTION = (
        Path(__file__).parent / "tool_definitions" / "describe_action.json"
    )
    """
    An overview of one action.
    """

    LIST_ACTION_ROLES = (
        Path(__file__).parent / "tool_definitions" / "list_action_roles.json"
    )
    """
    The roles of an action.
    """

    LIST_ACTION_QUANTITIES = (
        Path(__file__).parent / "tool_definitions" / "list_action_quantities.json"
    )
    """
    The named quantities of an action.
    """

    LIST_ACTION_PHASE_KINDS = (
        Path(__file__).parent / "tool_definitions" / "list_action_phase_kinds.json"
    )
    """
    The kinds of phase of an action.
    """


class GeneralKnowledgeInputKey(StrEnum):
    """
    The keys of the inputs the general knowledge's tools take.
    """

    ACTION = "action"
    """
    The name of the class of the action asked about.
    """


class GeneralKnowledgeResultKey(StrEnum):
    """
    The keys of what the general knowledge's tools answer.
    """

    ACTIONS = "actions"
    """
    The actions the ontologies describe.
    """

    NAME = "name"
    """
    The name of an action's class, or of a term within its ontology.
    """

    TASK = "task"
    """
    The task an action carries out.
    """

    TASK_DEFINITION = "task_definition"
    """
    What the ontologies say the task is.
    """

    PROFILE_VERSION = "profile_version"
    """
    The version the profile's ontology states of itself.
    """

    ROLES = "roles"
    """
    The roles of an action.
    """

    QUANTITIES = "quantities"
    """
    The named quantities of an action.
    """

    QUANTITY_COUNT = "quantity_count"
    """
    How many named quantities an action has.
    """

    PHASE_KINDS = "phase_kinds"
    """
    The kinds of phase of an action.
    """

    EXCLUDED_FIELDS = "excluded_fields"
    """
    The fields of the executed action no description covers.
    """

    DEFINITION = "definition"
    """
    What the ontologies say a term means.
    """

    SPECIALISES = "specialises"
    """
    The more general roles a role is one of.
    """

    FILLED_BY_KINDS = "filled_by_kinds"
    """
    The kinds of thing that alone may fill a role.
    """

    UNIT = "unit"
    """
    The unit a quantity's value is given in.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where a quantity's value has to come from.
    """

    FIELDS = "fields"
    """
    The fields of the executed action a role or a quantity is tied to.
    """

    FIELD = "field"
    """
    A field of the executed action, as the ontologies name it.
    """

    PYTHON_FIELD = "python_field"
    """
    The same field as the class of the executed action names it.
    """

    LINK = "link"
    """
    How a field and a role or a quantity belong together.
    """


# %% the tools' common ground
@dataclass(kw_only=True)
class GeneralKnowledgeTool(Tool, ABC):
    """
    A tool answering from the profiles of the described actions.
    """

    profiles: ActionProfiles
    """
    The profiles the tool answers from.
    """

    @classproperty
    @abstractmethod
    def definition_file(cls) -> Path:
        """
        The file defining the tool.
        """

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=self.definition_file)

    def _profile_asked_about(
        self, *, arguments: Mapping[str, Any]
    ) -> ActionProfile | ToolOutcome:
        """
        :param arguments: The input of a call naming an action.
        :return: The profile of that action, or, for an action no profile describes,
            the error asking for its profile would raise, as data the model can correct.
        """
        action_class_name = arguments[GeneralKnowledgeInputKey.ACTION]
        described = self.profiles.ontology_iris_by_action_class_name
        if action_class_name not in described:
            return ToolOutcome.from_exception(
                error=ActionWithoutProfile(
                    action_class_name=action_class_name,
                    described_action_class_names=sorted(described),
                )
            )
        return self.profiles.profile_of(action_class_name=action_class_name)

    @staticmethod
    def _fields(*, field_links: list[FieldLink]) -> list[dict[str, str]]:
        """
        :param field_links: The ties of a role or a quantity to fields.
        :return: Each tie as a tool states it: the field, and how it belongs to the
            role or the quantity.
        """
        return [
            {
                GeneralKnowledgeResultKey.FIELD: link.field.local_name,
                GeneralKnowledgeResultKey.PYTHON_FIELD: link.field.python_field_name,
                GeneralKnowledgeResultKey.LINK: link.kind.name,
            }
            for link in field_links
        ]


@dataclass(kw_only=True)
class ActionTool(GeneralKnowledgeTool, ABC):
    """
    A tool answering about one action. A call naming an action no profile describes
    returns the error asking for its profile would raise, as data the model can correct.
    """

    @abstractmethod
    def answer_about_profile(self, *, profile: ActionProfile) -> dict[str, Any]:
        """
        :param profile: The profile of the action the call names.
        :return: What the tool answers about it.
        """

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        return ToolOutcome(content=self.answer_about_profile(profile=profile))


# %% actions
@dataclass(kw_only=True)
class ListDescribedActions(GeneralKnowledgeTool):
    """
    Answers the actions the ontologies describe, each with the task it carries out.
    """

    @classproperty
    def definition_file(cls) -> GeneralKnowledgeToolFile:
        return GeneralKnowledgeToolFile.LIST_DESCRIBED_ACTIONS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        described = self.profiles.ontology_iris_by_action_class_name
        actions = []
        for action_class_name in sorted(described):
            reading = self.profiles.reading(ontology_iri=described[action_class_name])
            actions.extend(
                {
                    GeneralKnowledgeResultKey.NAME: action_class_name,
                    GeneralKnowledgeResultKey.TASK: executed.task.local_name,
                }
                for executed in reading.executed_actions()
                if executed.action_class.local_name == action_class_name
            )
        return ToolOutcome(content={GeneralKnowledgeResultKey.ACTIONS: actions})


@dataclass(kw_only=True)
class DescribeAction(ActionTool):
    """
    Answers an overview of one action: its task and what its profile holds.
    """

    @classproperty
    def definition_file(cls) -> GeneralKnowledgeToolFile:
        return GeneralKnowledgeToolFile.DESCRIBE_ACTION

    def answer_about_profile(self, *, profile: ActionProfile) -> dict[str, Any]:
        return {
            GeneralKnowledgeResultKey.NAME: profile.action_class.local_name,
            GeneralKnowledgeResultKey.TASK: profile.task.local_name,
            GeneralKnowledgeResultKey.TASK_DEFINITION: profile.task.definition,
            GeneralKnowledgeResultKey.PROFILE_VERSION: profile.version,
            GeneralKnowledgeResultKey.ROLES: [
                role.local_name for role in profile.roles
            ],
            GeneralKnowledgeResultKey.QUANTITY_COUNT: len(profile.quantities),
            GeneralKnowledgeResultKey.PHASE_KINDS: [
                phase.local_name for phase in profile.phase_kinds
            ],
            GeneralKnowledgeResultKey.EXCLUDED_FIELDS: [
                {
                    GeneralKnowledgeResultKey.FIELD: excluded.local_name,
                    GeneralKnowledgeResultKey.PYTHON_FIELD: excluded.python_field_name,
                }
                for excluded in profile.excluded_fields
            ],
        }


# %% roles, quantities and phases
@dataclass(kw_only=True)
class ListActionRoles(ActionTool):
    """
    Answers the roles of an action, each with what may fill it and the field its filler
    is given through.
    """

    @classproperty
    def definition_file(cls) -> GeneralKnowledgeToolFile:
        return GeneralKnowledgeToolFile.LIST_ACTION_ROLES

    def answer_about_profile(self, *, profile: ActionProfile) -> dict[str, Any]:
        return {
            GeneralKnowledgeResultKey.ROLES: [
                {
                    GeneralKnowledgeResultKey.NAME: role.local_name,
                    GeneralKnowledgeResultKey.DEFINITION: role.definition,
                    GeneralKnowledgeResultKey.SPECIALISES: [
                        general.local_name for general in role.specialised_roles
                    ],
                    GeneralKnowledgeResultKey.FILLED_BY_KINDS: [
                        kind.local_name for kind in role.classified_kinds
                    ],
                    GeneralKnowledgeResultKey.FIELDS: self._fields(
                        field_links=role.field_links
                    ),
                }
                for role in profile.roles
            ]
        }


@dataclass(kw_only=True)
class ListActionQuantities(ActionTool):
    """
    Answers the named quantities of an action, each with its unit, where its value has
    to come from and the field that takes it.
    """

    @classproperty
    def definition_file(cls) -> GeneralKnowledgeToolFile:
        return GeneralKnowledgeToolFile.LIST_ACTION_QUANTITIES

    def answer_about_profile(self, *, profile: ActionProfile) -> dict[str, Any]:
        return {
            GeneralKnowledgeResultKey.QUANTITIES: [
                {
                    GeneralKnowledgeResultKey.NAME: quantity.local_name,
                    GeneralKnowledgeResultKey.DEFINITION: quantity.definition,
                    GeneralKnowledgeResultKey.UNIT: quantity.canonical_unit_iri,
                    GeneralKnowledgeResultKey.REQUIRED_ORIGIN: (
                        quantity.required_origin.local_name
                    ),
                    GeneralKnowledgeResultKey.FIELDS: self._fields(
                        field_links=quantity.field_links
                    ),
                }
                for quantity in profile.quantities
            ]
        }


@dataclass(kw_only=True)
class ListActionPhaseKinds(ActionTool):
    """
    Answers the kinds of phase an action goes through.
    """

    @classproperty
    def definition_file(cls) -> GeneralKnowledgeToolFile:
        return GeneralKnowledgeToolFile.LIST_ACTION_PHASE_KINDS

    def answer_about_profile(self, *, profile: ActionProfile) -> dict[str, Any]:
        return {
            GeneralKnowledgeResultKey.PHASE_KINDS: [
                {
                    GeneralKnowledgeResultKey.NAME: phase.local_name,
                    GeneralKnowledgeResultKey.DEFINITION: phase.definition,
                }
                for phase in profile.phase_kinds
            ]
        }


# %% the catalogue
@dataclass(kw_only=True)
class GeneralKnowledgeToolCatalogue:
    """
    Every tool the general knowledge is asked by, over one set of profiles.
    """

    profiles: ActionProfiles
    """
    The profiles the tools answer from.
    """

    def tools(self) -> list[GeneralKnowledgeTool]:
        """
        :return: One tool per lookup of the general knowledge, in the order of the
            files defining them.
        """
        tool_classes: list[type[GeneralKnowledgeTool]] = [
            ListDescribedActions,
            DescribeAction,
            ListActionRoles,
            ListActionQuantities,
            ListActionPhaseKinds,
        ]
        return [tool_class(profiles=self.profiles) for tool_class in tool_classes]
