"""
The belief state's sub-agent: an agent of its own that an orchestrator asks, in words,
about the world as the robot believes it now.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.belief_state.description_checks import GraspFrameCheck
from llm_reasoner.belief_state.tools import (
    BeliefStateResultKey,
    BeliefStateToolCatalogue,
    BeliefStateToolFile,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.prompt_structure import PromptRule
from llm_reasoner.subagents import (
    DescriptionCheck,
    StatementForm,
    SubAgent,
    SubAgentName,
)
from llm_reasoner.tools import Tool
from llm_reasoner.world.naming import HandleRegistry


# %% names
class BeliefStateSubAgentFile(PathEnumeration):
    """
    The files holding what the sub-agent's model is told of itself, and what an
    orchestrator's model is told of the sub-agent.
    """

    ROLE = Path(__file__).parent / "prompts" / "role.md"
    """
    What the sub-agent is, what it is asked and how it goes about answering.
    """

    DEFINITION = Path(__file__).parent / "tool_definitions" / "ask_belief_state.json"
    """
    The tool the sub-agent is asked by: what it knows and what it does not.
    """


class BeliefStateRuleName(StrEnum):
    """
    The rules the sub-agent's model answers by beyond those of every agent.
    """

    HANDLES = "handles"
    """
    Where the handles naming individuals come from.
    """

    SCOPE = "scope"
    """
    What the sub-agent answers and what it leaves to others.
    """

    CANDIDATES = "candidates"
    """
    What to answer when several individuals fit what is asked.
    """

    NAMES = "names"
    """
    What the name of an individual is good for.
    """

    WHOLE_VALUES = "whole_values"
    """
    How a structured value a tool returns, such as a pose, is reported.
    """


# %% the sub-agent
@dataclass(kw_only=True)
class BeliefStateSubAgent(SubAgent):
    """
    Answers about the believed world by lookups and algorithms on it: which individuals
    exist now, what they are, how they relate and what follows from their geometry.

    Its role and its tools are its own: the role its file states, and one tool per
    capability of the belief state it is given.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now.
    """

    role: str = field(init=False)
    """
    What the sub-agent is, as :attr:`BeliefStateSubAgentFile.ROLE` states it.
    """

    tools: list[Tool] = field(init=False)
    """
    The tools of the belief state's catalogue over :attr:`belief_state`.
    """

    def __post_init__(self) -> None:
        """
        Takes the sub-agent's role and tools, then starts its first conversation.
        """
        self.role = BeliefStateSubAgentFile.ROLE.read_text().strip()
        self.tools = BeliefStateToolCatalogue(belief_state=self.belief_state).tools()
        super().__post_init__()

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.BELIEF_STATE

    @classproperty
    def definition_file(cls) -> Path:
        return BeliefStateSubAgentFile.DEFINITION

    @property
    def handles(self) -> HandleRegistry:
        return self.belief_state.handles

    @property
    def statement_form(self) -> StatementForm:
        """
        Differs from :attr:`~llm_reasoner.subagents.SubAgent.statement_form` in stating
        poses as the belief state states them.
        """
        return self.belief_state.statement_form

    @property
    def description_check(self) -> DescriptionCheck:
        """
        Differs from :attr:`~llm_reasoner.subagents.SubAgent.description_check` in
        checking the frame of a grasp against the thing it takes hold of.
        """
        return GraspFrameCheck()

    def candidates_added(self, *, candidates: list[Any]) -> list[Any]:
        """
        Differs from :meth:`~llm_reasoner.subagents.SubAgent.candidates_added` in
        adding the grasps kept since for the things the candidates are grasps of.
        """
        return self.belief_state.grasps.grasps_kept_beside(grasps=candidates)

    def answers_about(self, *, individual: Any) -> bool:
        return any(
            individual is known for known in self.belief_state.source.individuals()
        )

    def rules(self) -> list[PromptRule]:
        """
        Adds to :meth:`Agent.rules` where handles come from, what the belief state
        answers and what it leaves to others, what to answer when several individuals
        fit, what a name is good for, and that a structured value is reported whole.
        """
        list_kinds = BeliefStateToolFile.LIST_KINDS.stem
        list_individuals = BeliefStateToolFile.LIST_INDIVIDUALS.stem
        return [
            *super().rules(),
            PromptRule(
                name=BeliefStateRuleName.HANDLES,
                text="name an individual only by a handle one of your tools gave you "
                f"in this conversation; get handles with {list_individuals}, and call "
                f"{list_kinds} first when you do not know what a kind is called "
                "here. A finding about an individual may cite the call you asked "
                "about it, also when that call returned nothing.",
            ),
            PromptRule(
                name=BeliefStateRuleName.SCOPE,
                text="you answer only what holds in the world now; what an action "
                "needs, what would happen, and what is usual or sensible are not "
                "yours to answer, so list them as unknown.",
            ),
            PromptRule(
                name=BeliefStateRuleName.CANDIDATES,
                text="when several individuals fit what is asked, report every one of "
                "them; narrow them down only by what the question states and your "
                "tools return.",
            ),
            PromptRule(
                name=BeliefStateRuleName.NAMES,
                text="a name is the label the world gives an individual; report it "
                "beside the handle so that the individual can be recognised, but "
                "never use it in place of a handle, and never take it as a fact "
                "about what the individual is or holds.",
            ),
            PromptRule(
                name=BeliefStateRuleName.WHOLE_VALUES,
                text="a structured value a tool returns, such as a "
                f"{BeliefStateResultKey.GRASP_POSE}, is one finding whose value is the "
                "whole object exactly as the tool gave it, its frame included; where "
                f"the tool grades it, that object is what stands under "
                f'"{GradedValueKey.VALUE}". Never '
                "split it into its numbers or report its parts as separate findings.",
            ),
        ]
