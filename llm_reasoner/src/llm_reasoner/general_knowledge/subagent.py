"""
The general knowledge's sub-agent: an agent of its own that an orchestrator asks, in
words, what an action of a kind needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.designator import (
    ComprehensiveDesignators,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.view_askings import ViewAskings
from llm_reasoner.general_knowledge.designator_tools import DescribeActionDesignator
from llm_reasoner.general_knowledge.description_tool_catalogue import (
    DescriptionToolCatalogue,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.specialisation_tools import (
    DescribeFrameForKinds,
    ListChangesForKinds,
)
from llm_reasoner.general_knowledge.view_asking_tools import CompareViewAskings
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeToolCatalogue,
    GeneralKnowledgeToolFile,
)
from llm_reasoner.prompt_structure import PromptRule
from llm_reasoner.subagents import SubAgent, SubAgentName
from llm_reasoner.tools import Tool
from llm_reasoner.world.naming import HandleRegistry


# %% names
class GeneralKnowledgeSubAgentFile(PathEnumeration):
    """
    The files holding what the sub-agent's model is told of itself, and what an
    orchestrator's model is told of the sub-agent.
    """

    ROLE = Path(__file__).parent / "prompts" / "role.md"
    """
    What the sub-agent is, what it is asked and how it goes about answering.
    """

    DEFINITION = (
        Path(__file__).parent / "tool_definitions" / "ask_general_knowledge.json"
    )
    """
    The tool the sub-agent is asked by: what it knows and what it does not.
    """


class GeneralKnowledgeRuleName(StrEnum):
    """
    The rules the sub-agent's model answers by beyond those of every agent.
    """

    ACTIONS = "actions"
    """
    How an action is named.
    """

    SCOPE = "scope"
    """
    What the sub-agent answers and what it leaves to others.
    """

    TERMS = "terms"
    """
    How the terms of an answer are written.
    """

    HYPOTHESES = "hypotheses"
    """
    How what a model stated is told apart from what the ontologies state.
    """


# %% the sub-agent
@dataclass(kw_only=True)
class GeneralKnowledgeSubAgent(SubAgent):
    """
    Answers what an action of a kind needs, from what the ontologies state of it: its
    roles, its quantities, its kinds of phase and the fields they are tied to.

    It holds no individual of any scene and gives no value.
    """

    profiles: ActionProfiles
    """
    The profiles of the described actions.
    """

    specialisations: Specialisations | None = None
    """
    Gives the description of an action specialised for the kinds a request names;
    ``None`` for a sub-agent answering of actions in general only.
    """

    view_askings: ViewAskings | None = None
    """
    Has a view written a second time and compares the two askings; ``None`` for a
    sub-agent that does not compare askings.
    """

    description_knowledge: DescriptionKnowledge | None = None
    """
    Gives the description of an action with the views a model writes of it, such as
    its phases; ``None`` for a sub-agent answering only what the ontologies state.
    """

    role: str = field(init=False)
    """
    What the sub-agent is, as :attr:`GeneralKnowledgeSubAgentFile.ROLE` states it.
    """

    tools: list[Tool] = field(init=False)
    """
    The tools of the general knowledge's catalogue over :attr:`profiles`, those
    reading the views of a description when :attr:`description_knowledge` is given,
    the tool comparing two askings of a view when :attr:`view_askings` is, and the
    tools reading a description for requested kinds when :attr:`specialisations` is.
    """

    designator_tool: DescribeActionDesignator | None = field(default=None, init=False)
    """
    The tool giving the comprehensive designator of an action, which keeps those it
    gave; ``None`` for a sub-agent given no :attr:`specialisations`.
    """

    def __post_init__(self) -> None:
        """
        Takes the sub-agent's role and tools, then starts its first conversation.
        """
        self.role = GeneralKnowledgeSubAgentFile.ROLE.read_text().strip()
        self.tools = GeneralKnowledgeToolCatalogue(profiles=self.profiles).tools()
        if self.description_knowledge is not None:
            self.tools.extend(
                DescriptionToolCatalogue(
                    knowledge=self.description_knowledge,
                    specialisations=self.specialisations,
                ).tools()
            )
        if self.view_askings is not None:
            self.tools.append(
                CompareViewAskings(
                    profiles=self.profiles,
                    askings=self.view_askings,
                    specialisations=self.specialisations,
                )
            )
        if self.specialisations is not None:
            self.tools.extend(
                tool_class(profiles=self.profiles, specialisations=self.specialisations)
                for tool_class in (DescribeFrameForKinds, ListChangesForKinds)
            )
            self.designator_tool = DescribeActionDesignator(
                profiles=self.profiles,
                designators=ComprehensiveDesignators(
                    specialisations=self.specialisations,
                    view_askings=self.view_askings,
                ),
            )
            self.tools.append(self.designator_tool)
        super().__post_init__()

    def start_conversation(self) -> None:
        """
        Beyond :meth:`llm_reasoner.agent.Agent.start_conversation`, forgets the
        designators given in the conversation before.
        """
        super().start_conversation()
        if self.designator_tool is not None:
            self.designator_tool.given.clear()

    def carried_knowledge(self) -> list[Any]:
        """
        Unlike :meth:`llm_reasoner.subagents.SubAgent.carried_knowledge`, gives the
        designators the sub-agent answered from in its conversation.
        """
        if self.designator_tool is None:
            return []
        return list(self.designator_tool.given)

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.GENERAL_KNOWLEDGE

    @classproperty
    def definition_file(cls) -> Path:
        return GeneralKnowledgeSubAgentFile.DEFINITION

    @cached_property
    def handles(self) -> HandleRegistry:
        return HandleRegistry()

    def answers_about(self, *, individual: Any) -> bool:
        return False

    def rules(self) -> list[PromptRule]:
        """
        Adds to :meth:`llm_reasoner.agent.Agent.rules` how an action is named, what the
        general knowledge answers and what it leaves to others, how terms are written,
        and how a model's hypothesis is told apart.
        """
        list_described_actions = GeneralKnowledgeToolFile.LIST_DESCRIBED_ACTIONS.stem
        return [
            *super().rules(),
            PromptRule(
                name=GeneralKnowledgeRuleName.ACTIONS,
                text="name an action by the name of its class, such as "
                f"PouringAction; call {list_described_actions} first when you do not "
                "know what an action is called here.",
            ),
            PromptRule(
                name=GeneralKnowledgeRuleName.SCOPE,
                text="you answer only what the ontologies state of a kind of action; "
                "which things are in a scene, where they are, and the value of any "
                "quantity are not yours to answer, so list them as unknown and say "
                "where the value has to come from when a tool states it.",
            ),
            PromptRule(
                name=GeneralKnowledgeRuleName.TERMS,
                text="write the name of a role, a quantity, a kind of phase, an "
                "origin or a field exactly as a tool returned it, one name to a "
                "finding.",
            ),
            PromptRule(
                name=GeneralKnowledgeRuleName.HYPOTHESES,
                text=f'a result with the "{GradedValueKey.GRADE}" '
                f"{EvidenceGrade.GENERATED} is what a language model stated, not "
                "what the ontologies state; say in your answer that it is a "
                "hypothesis.",
            ),
        ]
