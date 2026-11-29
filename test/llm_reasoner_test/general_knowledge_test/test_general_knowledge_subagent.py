"""
Tests of the general knowledge's sub-agent: the agent it is, the tool an orchestrator
asks it by, and a question in words answered from what a profile states.
"""

from __future__ import annotations

import pytest

from llm_reasoner.agent import AgentPromptSection, AgentRuleName, FindingNotInResult
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.subagent import (
    GeneralKnowledgeRuleName,
    GeneralKnowledgeSubAgent,
    GeneralKnowledgeSubAgentFile,
)
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeToolFile,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.subagents import SubAgentInputKey, SubAgentName
from llm_reasoner.tools import ToolRequest

from ..prompt_sections import RenderedPrompt
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding


# %% helpers
def subagent_whose_model_takes(
    *turns: ModelTurn, **settings
) -> GeneralKnowledgeSubAgent:
    """
    :return: The sub-agent over the shipped profiles, whose model takes those turns.
    """
    return GeneralKnowledgeSubAgent(
        profiles=ActionProfiles(registry=OntologyRegistry.from_shipped_files()),
        client=ScriptedToolClient(turns=list(turns)),
        **settings,
    )


def listing_roles_of_pouring() -> ModelTurn:
    """
    :return: A turn in which the model asks for the roles of the pouring action.
    """
    tool_name = GeneralKnowledgeToolFile.LIST_ACTION_ROLES.stem
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=tool_name,
                tool_name=tool_name,
                arguments={GeneralKnowledgeInputKey.ACTION: "PouringAction"},
            )
        ]
    )


@pytest.fixture
def subagent() -> GeneralKnowledgeSubAgent:
    return subagent_whose_model_takes()


# %% the agent the sub-agent is
class TestAgentOfItsOwn:
    def test_its_tools_are_the_general_knowledges_catalogue(self, subagent):
        assert [tool.definition_file for tool in subagent.tools] == list(
            GeneralKnowledgeToolFile
        )
        assert all(tool.profiles is subagent.profiles for tool in subagent.tools)

    def test_its_role_is_the_one_its_file_states(self, subagent):
        prompt = RenderedPrompt(text=subagent.conversation.system_prompt)
        assert prompt.bodies(section=AgentPromptSection.ROLE) == [
            GeneralKnowledgeSubAgentFile.ROLE.read_text().strip()
        ]

    def test_it_answers_by_every_agents_rules_and_then_its_own(self, subagent):
        assert [rule.name for rule in subagent.rules()] == [
            *AgentRuleName,
            *GeneralKnowledgeRuleName,
        ]


# %% the tool an orchestrator asks it by
class TestAskedByAnOrchestrator:
    def test_the_subagent_speaks_for_the_general_knowledge(self, subagent):
        assert subagent.name is SubAgentName.GENERAL_KNOWLEDGE
        assert subagent.definition.name == (
            GeneralKnowledgeSubAgentFile.DEFINITION.stem
        )
        assert subagent.definition.input_schema["required"] == [
            SubAgentInputKey.QUESTION
        ]

    def test_it_holds_and_names_no_individual(self, subagent, jug):
        assert not subagent.answers_about(individual=jug)
        assert subagent.handles.individuals_by_handle == {}


# %% questions in words
class TestAskedInWords:
    def test_an_answer_rests_on_what_the_profile_states(self):
        subagent = subagent_whose_model_takes(
            listing_roles_of_pouring(),
            answering(
                finding("PouringSourceRole", call=1),
                finding("source_container", call=1),
            ),
        )
        answer = subagent.ask(question="Through which field is the source given?")
        assert [found.value for found in answer.findings] == [
            "PouringSourceRole",
            "source_container",
        ]

    def test_a_field_the_profile_does_not_state_is_refused(self):
        subagent = subagent_whose_model_takes(
            listing_roles_of_pouring(),
            answering(finding("pouring_speed", call=1)),
            max_repairs=0,
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            subagent.ask(question="Through which field is the speed given?")
        assert raised.value.last_rejection == FindingNotInResult(
            call=1, value="pouring_speed"
        )
