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
from llm_reasoner.belief_state.tools import BeliefStateTool
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.rejections import (
    FixedBeyondTheRequest,
    TrialOfWhatWasNotMeasured,
    TrialRestsOnNoCall,
    TrialsBeyondWorth,
)
from llm_reasoner.inner_world.tools import (
    InnerWorldInputKey,
    InnerWorldToolCatalogue,
    InnerWorldToolFile,
)
from llm_reasoner.rejection import Rejection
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
from llm_reasoner.tools import Tool, ToolCall, ToolOutcome, ToolRequest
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

    _trials_worth: int | None = field(default=None, init=False)
    """
    How many trials the question being answered is worth to its asker; ``None`` for a
    question whose asker stated no number.
    """

    _trials_run_before_question: int = field(default=0, init=False)
    """
    How many trials :attr:`runner` had run when the question being answered was asked.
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
        refusing a question that fixes a handle naming no individual or one the
        request being resolved does not fix.
        """
        for handle in arguments[InnerWorldQuestionKey.FIXED]:
            naming_error = self.handles.naming_error(handle=handle)
            if naming_error is not None:
                return ToolOutcome.from_exception(error=naming_error)
        if self.handles_request_fixes is not None:
            beyond_request = [
                handle
                for handle in arguments[InnerWorldQuestionKey.FIXED]
                if handle not in self.handles_request_fixes
            ]
            if beyond_request:
                return ToolOutcome.from_rejection(
                    rejection=FixedBeyondTheRequest(
                        handles=beyond_request,
                        request_fixes=self.handles_request_fixes,
                    )
                )
        self._trials_worth = arguments[InnerWorldQuestionKey.TRIALS_WORTH]
        self._trials_run_before_question = len(self.runner.trials)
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

    def _call_refusal(self, *, request: ToolRequest) -> Rejection | None:
        """
        Differs from :meth:`~llm_reasoner.agent.Agent._call_refusal` in refusing trials
        that rest on a call never made, trials of an individual a tool measures that
        rest neither on its measure nor on an earlier trial of it, and trials beyond
        what the question being answered is worth.
        """
        if request.tool_name != InnerWorldToolFile.TRY_ACTIONS.stem:
            return None
        trials = request.arguments.get(InnerWorldInputKey.TRIALS, [])
        calls_made = len(self._numbered_calls())
        for trial in trials:
            for cited_call in trial.get(InnerWorldInputKey.RESTS_ON, []):
                if cited_call > calls_made:
                    return TrialRestsOnNoCall(
                        cited_call=cited_call, calls_made=calls_made
                    )
        for trial in trials:
            unmeasured = self._unmeasured_individual(trial=trial)
            if unmeasured is not None:
                return unmeasured
        if self._trials_worth is None:
            return None
        trials_run = len(self.runner.trials) - self._trials_run_before_question
        if trials_run + len(trials) > self._trials_worth:
            return TrialsBeyondWorth(
                trials_worth=self._trials_worth,
                trials_run=trials_run,
                trials_asked=len(trials),
            )
        return None

    def _unmeasured_individual(
        self, *, trial: Mapping[str, Any]
    ) -> TrialOfWhatWasNotMeasured | None:
        """
        :param trial: A trial as the model states it, resting on calls that were made.
        :return: The first individual the trial tries that a tool of the sub-agent
            measures while no call the trial rests on measured or tried it; ``None``
            when there is none.
        """
        cited_calls = [
            self._numbered_calls()[number]
            for number in trial.get(InnerWorldInputKey.RESTS_ON, [])
        ]
        for handle in self._handles_tried(trial=trial):
            individual = self.handles.individual_of(handle=handle)
            for tool in self.tools:
                if not isinstance(tool, BeliefStateTool):
                    continue
                measured = tool.measured_input
                if measured is None or not isinstance(
                    individual, measured.accepted_kinds
                ):
                    continue
                if not any(
                    self._tells_of_trying(call=call, handle=handle, measuring_tool=tool)
                    for call in cited_calls
                ):
                    return TrialOfWhatWasNotMeasured(
                        handle=handle, measuring_tool=tool.definition.name
                    )
        return None

    def _handles_tried(self, *, trial: Mapping[str, Any]) -> list[str]:
        """
        :param trial: A trial as the model states it.
        :return: The values of the fields of the trial's actions that are handles
            naming an individual, in the order stated.
        """
        return [
            value
            for action in trial.get(InnerWorldInputKey.ACTIONS, [])
            for value in action.get(InnerWorldInputKey.FIELDS, {}).values()
            if isinstance(value, str)
            and self.handles.naming_error(handle=value) is None
        ]

    def _tells_of_trying(
        self, *, call: ToolCall, handle: str, measuring_tool: BeliefStateTool
    ) -> bool:
        """
        :param call: A call made in the conversation.
        :param handle: The handle of an individual the measuring tool measures.
        :return: Whether the call answered a measure of the individual by that tool,
            or trials one of which tried it.
        """
        if call.outcome.is_error:
            return False
        arguments = call.request.arguments
        if call.request.tool_name == measuring_tool.definition.name:
            return arguments[measuring_tool.measured_input.key] == handle
        if call.request.tool_name != InnerWorldToolFile.TRY_ACTIONS.stem:
            return False
        return any(
            handle in self._handles_tried(trial=earlier_trial)
            for earlier_trial in arguments[InnerWorldInputKey.TRIALS]
        )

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
