"""
Tests of the tools a model asks the general knowledge by: each answers what the profile
of an action states, as data, and states what is wrong with a call it cannot answer.
"""

from __future__ import annotations

import json

import pytest

from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.profiles import ActionProfile, ActionProfiles
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeResultKey,
    GeneralKnowledgeToolCatalogue,
    GeneralKnowledgeToolFile,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.tools import ToolBox, ToolOutcome, ToolRequest


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles) -> ActionProfile:
    return profiles.profile_of(action_class_name="PouringAction")


@pytest.fixture(scope="module")
def toolbox(profiles: ActionProfiles) -> ToolBox:
    return ToolBox(tools=GeneralKnowledgeToolCatalogue(profiles=profiles).tools())


def outcome(
    toolbox: ToolBox, tool_file: GeneralKnowledgeToolFile, arguments: dict
) -> ToolOutcome:
    """
    :return: What a model's call of the tool the file defines returns.
    """
    request = ToolRequest(
        call_id=tool_file.stem, tool_name=tool_file.stem, arguments=arguments
    )
    return toolbox.call(request=request).outcome


def about_pouring(toolbox: ToolBox, tool_file: GeneralKnowledgeToolFile) -> dict:
    """
    :return: What the tool answers about the pouring action.
    """
    return outcome(
        toolbox, tool_file, {GeneralKnowledgeInputKey.ACTION: "PouringAction"}
    ).content


def by_name(entries: list[dict]) -> dict[str, dict]:
    """
    :return: The entries of an answer by their names.
    """
    return {entry[GeneralKnowledgeResultKey.NAME]: entry for entry in entries}


# %% the catalogue
class TestCatalogue:
    def test_every_definition_file_has_its_tool(self, toolbox):
        assert [tool.definition_file for tool in toolbox.tools] == list(
            GeneralKnowledgeToolFile
        )

    def test_a_tool_is_called_by_the_name_of_its_file(self, toolbox):
        for tool in toolbox.tools:
            assert tool.definition.name == tool.definition_file.stem

    def test_a_tool_takes_nothing_but_the_inputs_it_declares(self, toolbox):
        for tool in toolbox.tools:
            schema = tool.definition.input_schema
            assert set(schema["properties"]) <= set(GeneralKnowledgeInputKey)
            assert set(schema["required"]) == set(schema["properties"])
            assert schema["additionalProperties"] is False

    @pytest.mark.parametrize("tool_file", list(GeneralKnowledgeToolFile))
    def test_an_answer_is_json_data(self, toolbox, tool_file):
        schema = toolbox.tools[
            list(GeneralKnowledgeToolFile).index(tool_file)
        ].definition.input_schema
        arguments = {key: "PouringAction" for key in schema["properties"]}
        content = outcome(toolbox, tool_file, arguments).content
        assert json.loads(json.dumps(content)) == content


# %% actions
class TestActions:
    def test_the_described_actions_are_those_with_a_profile(self, toolbox, profiles):
        content = outcome(
            toolbox, GeneralKnowledgeToolFile.LIST_DESCRIBED_ACTIONS, {}
        ).content
        listed = content[GeneralKnowledgeResultKey.ACTIONS]
        assert [entry[GeneralKnowledgeResultKey.NAME] for entry in listed] == sorted(
            profiles.ontology_iris_by_action_class_name
        )

    def test_an_action_is_described_by_its_task_and_what_its_profile_holds(
        self, toolbox, pouring
    ):
        content = about_pouring(toolbox, GeneralKnowledgeToolFile.DESCRIBE_ACTION)
        assert content == {
            GeneralKnowledgeResultKey.NAME: pouring.action_class.local_name,
            GeneralKnowledgeResultKey.TASK: pouring.task.local_name,
            GeneralKnowledgeResultKey.TASK_DEFINITION: pouring.task.definition,
            GeneralKnowledgeResultKey.PROFILE_VERSION: pouring.version,
            GeneralKnowledgeResultKey.ROLES: [
                role.local_name for role in pouring.roles
            ],
            GeneralKnowledgeResultKey.QUANTITY_COUNT: len(pouring.quantities),
            GeneralKnowledgeResultKey.PHASE_KINDS: [
                phase.local_name for phase in pouring.phase_kinds
            ],
            GeneralKnowledgeResultKey.EXCLUDED_FIELDS: [
                {
                    GeneralKnowledgeResultKey.FIELD: field.local_name,
                    GeneralKnowledgeResultKey.PYTHON_FIELD: field.python_field_name,
                }
                for field in pouring.excluded_fields
            ],
        }

    @pytest.mark.parametrize(
        "tool_file",
        [
            tool_file
            for tool_file in GeneralKnowledgeToolFile
            if tool_file is not GeneralKnowledgeToolFile.LIST_DESCRIBED_ACTIONS
        ],
    )
    def test_an_action_no_profile_describes_is_stated_with_those_described(
        self, toolbox, profiles, tool_file
    ):
        answered = outcome(
            toolbox, tool_file, {GeneralKnowledgeInputKey.ACTION: "TeleportAction"}
        )
        assert answered == ToolOutcome.from_exception(
            error=ActionWithoutProfile(
                action_class_name="TeleportAction",
                described_action_class_names=sorted(
                    profiles.ontology_iris_by_action_class_name
                ),
            )
        )


# %% roles, quantities and phases
class TestRolesQuantitiesAndPhases:
    def test_every_role_is_listed_with_its_kind_and_its_field(self, toolbox, pouring):
        content = about_pouring(toolbox, GeneralKnowledgeToolFile.LIST_ACTION_ROLES)
        roles = by_name(content[GeneralKnowledgeResultKey.ROLES])
        assert list(roles) == [role.local_name for role in pouring.roles]
        assert roles["PouringSourceRole"] == {
            GeneralKnowledgeResultKey.NAME: "PouringSourceRole",
            GeneralKnowledgeResultKey.DEFINITION: (
                "The source of a pouring: the held container the material is poured "
                "from."
            ),
            GeneralKnowledgeResultKey.SPECIALISES: ["SourceRole"],
            GeneralKnowledgeResultKey.FILLED_BY_KINDS: ["Tool"],
            GeneralKnowledgeResultKey.FIELDS: [
                {
                    GeneralKnowledgeResultKey.FIELD: "hasSourceContainer",
                    GeneralKnowledgeResultKey.PYTHON_FIELD: "source_container",
                    GeneralKnowledgeResultKey.LINK: "FILLED_BY_VALUE",
                }
            ],
        }

    def test_every_quantity_is_listed_with_its_unit_origin_and_field(
        self, toolbox, pouring
    ):
        content = about_pouring(
            toolbox, GeneralKnowledgeToolFile.LIST_ACTION_QUANTITIES
        )
        quantities = by_name(content[GeneralKnowledgeResultKey.QUANTITIES])
        assert list(quantities) == [
            quantity.local_name for quantity in pouring.quantities
        ]
        assert quantities["PouringTiltAngle"] == {
            GeneralKnowledgeResultKey.NAME: "PouringTiltAngle",
            GeneralKnowledgeResultKey.DEFINITION: quantities["PouringTiltAngle"][
                GeneralKnowledgeResultKey.DEFINITION
            ],
            GeneralKnowledgeResultKey.UNIT: "http://qudt.org/vocab/unit/RAD",
            GeneralKnowledgeResultKey.REQUIRED_ORIGIN: "LLMGeneration",
            GeneralKnowledgeResultKey.FIELDS: [
                {
                    GeneralKnowledgeResultKey.FIELD: "hasTiltAngle",
                    GeneralKnowledgeResultKey.PYTHON_FIELD: "tilt_angle",
                    GeneralKnowledgeResultKey.LINK: "GIVES_VALUE",
                }
            ],
        }
        assert quantities["MaterialViscosity"][GeneralKnowledgeResultKey.FIELDS] == []

    def test_every_kind_of_phase_is_listed_with_its_definition(self, toolbox, pouring):
        content = about_pouring(
            toolbox, GeneralKnowledgeToolFile.LIST_ACTION_PHASE_KINDS
        )
        assert content == {
            GeneralKnowledgeResultKey.PHASE_KINDS: [
                {
                    GeneralKnowledgeResultKey.NAME: phase.local_name,
                    GeneralKnowledgeResultKey.DEFINITION: phase.definition,
                }
                for phase in pouring.phase_kinds
            ]
        }
