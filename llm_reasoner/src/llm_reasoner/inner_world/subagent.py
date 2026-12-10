"""
The inner world's sub-agent: an agent of its own that an orchestrator asks, in words,
what would happen if the robot acted, and that answers by trials in hypothetical worlds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.belief_state.description_checks import GraspFrameCheck
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.tools import InnerWorldToolCatalogue
from llm_reasoner.inner_world.trials import TrialRunner
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule
from llm_reasoner.trial_policy import KeepsTrialPolicy
from llm_reasoner.subagents import (
    SubAgentInputKey,
    DescriptionCheck,
    StatementForm,
    SubAgent,
    SubAgentName,
)
from llm_reasoner.tools import Tool, ToolOutcome
from llm_reasoner.world.naming import HandleRegistry


# %% names
class InnerWorldSubAgentFile(PathEnumeration):
    """
    The files holding what the sub-agent's model is told of itself, and what an
    orchestrator's model is told of the sub-agent.
    """

    ROLE = Path(__file__).parent / "prompts" / "role.md"
    """
    What the sub-agent is, what it is asked and how it goes about answering.
    """

    DEFINITION = Path(__file__).parent / "tool_definitions" / "ask_inner_world.json"
    """
    The tool the sub-agent is asked by: what it finds out and what it does not.
    """


class InnerWorldQuestionKey(StrEnum):
    """
    What an orchestrator states beside the words of a question to the inner world.
    """

    FIXED = "fixed"
    """
    The handles of the individuals the question fixes.
    """

    ANSWERS_WANTED = "answers_wanted"
    """
    How many answers that work the asker needs.
    """

    TRIALS_WORTH = "trials_worth"
    """
    How many trials the question is worth to the asker.
    """


class InnerWorldQuestionSection(StrEnum):
    """
    The sections a question to the inner world is told to its model in.
    """

    QUESTION = "question"
    """
    The question, in words.
    """

    ASKED_FOR = "asked_for"
    """
    What the asker fixes, wants and holds the question worth.
    """


class InnerWorldRuleName(StrEnum):
    """
    The rules the sub-agent's model answers by beyond those of every agent.
    """

    HANDLES = "handles"
    """
    Where the handles naming individuals and frames come from.
    """

    SCOPE = "scope"
    """
    What the sub-agent answers and what it leaves to others.
    """

    TRIALS = "trials"
    """
    What an outcome of a trial says, and what to report with it.
    """


# %% the sub-agent
@dataclass(kw_only=True)
class InnerWorldSubAgent(KeepsTrialPolicy, SubAgent):
    """
    Answers what would happen if the robot acted by running actions in hypothetical
    worlds that start as the robot believes the world is now.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now, whose handles name individuals.
    """

    runner: TrialRunner
    """
    Runs the trials and keeps them.
    """

    role: str = field(init=False)
    """
    What the sub-agent is, as :attr:`InnerWorldSubAgentFile.ROLE` states it.
    """

    tools: list[Tool] = field(init=False)
    """
    The tools of the inner world's catalogue over :attr:`belief_state` and
    :attr:`runner`.
    """

    def __post_init__(self) -> None:
        """
        Takes the sub-agent's role and tools, then starts its first conversation.
        """
        self.role = InnerWorldSubAgentFile.ROLE.read_text().strip()
        self.tools = InnerWorldToolCatalogue(
            belief_state=self.belief_state, runner=self.runner
        ).tools()
        super().__post_init__()

    @classproperty
    def name(cls) -> SubAgentName:
        return SubAgentName.INNER_WORLD

    @classproperty
    def definition_file(cls) -> Path:
        return InnerWorldSubAgentFile.DEFINITION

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

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        """
        Differs from :meth:`~llm_reasoner.subagents.SubAgent.run` in telling the model,
        beside the question, what the asker fixes, wants and holds it worth, and in
        refusing a question that fixes a handle naming no individual.
        """
        for handle in arguments[InnerWorldQuestionKey.FIXED]:
            naming_error = self.handles.naming_error(handle=handle)
            if naming_error is not None:
                return ToolOutcome.from_exception(error=naming_error)
        asked = Prompt(
            blocks=[
                PromptBlock(
                    section=InnerWorldQuestionSection.QUESTION,
                    body=arguments[SubAgentInputKey.QUESTION],
                ),
                PromptBlock(
                    section=InnerWorldQuestionSection.ASKED_FOR,
                    body=json.dumps(
                        {key: arguments[key] for key in InnerWorldQuestionKey}
                    ),
                ),
            ]
        )
        return ToolOutcome(content=self.ask(question=asked.render()).to_statement())

    def answers_about(self, *, individual: Any) -> bool:
        return any(
            individual is known for known in self.belief_state.source.individuals()
        )

    def rules(self) -> list[PromptRule]:
        """
        Adds to :meth:`Agent.rules` where handles come from, what the inner world
        answers and what it leaves to others, and what an outcome of a trial says.
        """
        return [
            *super().rules(),
            PromptRule(
                name=InnerWorldRuleName.HANDLES,
                text="name an individual only by a handle the question gave you or "
                "one of your tools returned, and never make one up; a pose's frame is "
                "the handle of a body, left out for the world's own frame.",
            ),
            PromptRule(
                name=InnerWorldRuleName.SCOPE,
                text="you answer only what your trials showed; what the world holds "
                "now you read with the belief state's tools only to choose what to "
                "try, and what an action usually needs is not yours to answer, so "
                "list both as unknown unless a trial showed them.",
            ),
            PromptRule(
                name=InnerWorldRuleName.TRIALS,
                text="a trial is one simulated run: report its outcome as what "
                "happened in that hypothetical world, never as certain for the real "
                "one, and say which values each trial tried.",
            ),
        ]
