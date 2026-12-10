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

from llm_reasoner.agent import AgentAnswer, GiveAnswer
from llm_reasoner.belief_state.description_checks import GraspFrameCheck
from llm_reasoner.belief_state.tools import BeliefStateTool
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.rejections import (
    FixedBeyondTheRequest,
    JudgedTrialsNotRun,
    TrialOfWhatWasNotMeasured,
    TrialRestsOnNoCall,
    TrialsLeftUnjudged,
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
    TriedValues,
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

    TRIALS_JUDGED = (
        Path(__file__).parent / "tool_definitions" / "answer_trials_judged.json"
    )
    """
    The entry of the sub-agent's answer that judges the trials it ran.
    """


class InnerWorldAnswerKey(StrEnum):
    """
    What the sub-agent's answer holds beside the entries of every agent's answer.
    """

    TRIALS_JUDGED = "trials_judged"
    """
    Every trial run for the question, judged.
    """

    TRIAL = "trial"
    """
    The number of a trial judged.
    """

    DID_WHAT_WAS_ASKED = "did_what_was_asked"
    """
    Whether the trial did what the question asks for.
    """

    WHY = "why"
    """
    What in the trial's report the judgement rests on.
    """

    TRIALS_LEFT = "trials_left"
    """
    How many trials the request being resolved is still worth.
    """


@dataclass(frozen=True, kw_only=True)
class TrialJudgingAnswer(AgentAnswer):
    """
    The inner world's answer: beside what every answer holds, how it judged each trial
    it ran for the question.
    """

    trials_judged: list[dict[str, Any]]
    """
    The judgements, as the model stated them: the trial's number, whether it did what
    was asked, and why.
    """

    trials_left: int | None
    """
    How many trials the request being resolved is still worth; ``None`` when no number
    was stated for it.
    """

    def to_statement(self) -> dict[str, Any]:
        """
        Differs from :meth:`~llm_reasoner.agent.AgentAnswer.to_statement` in also
        stating the judgements and, where a number was stated, the trials left.
        """
        statement = {
            **super().to_statement(),
            InnerWorldAnswerKey.TRIALS_JUDGED: list(self.trials_judged),
        }
        if self.trials_left is not None:
            statement[InnerWorldAnswerKey.TRIALS_LEFT] = self.trials_left
        return statement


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
    What the asker fixes and wants, and how many trials the request is still worth
    where a number was stated for it.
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

    _tried_values: list[TriedValues] = field(default_factory=list, init=False)
    """
    The values of every action tried since the conversation started, with how the
    trial was judged.
    """

    _trials_run_before_request: int = field(default=0, init=False)
    """
    How many trials :attr:`runner` had run when the conversation started.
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
        beside the question, what the asker fixes and wants and the trials the request
        is still worth, and in refusing a question that fixes a handle naming no
        individual or one the request being resolved does not fix.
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
        asked_for = {key: arguments[key] for key in InnerWorldQuestionKey}
        if self.trials_left is not None:
            asked_for[InnerWorldAnswerKey.TRIALS_LEFT] = self.trials_left
        asked = Prompt(
            blocks=[
                PromptBlock(
                    section=InnerWorldQuestionSection.QUESTION,
                    body=arguments[SubAgentInputKey.QUESTION],
                ),
                PromptBlock(
                    section=InnerWorldQuestionSection.ASKED_FOR,
                    body=json.dumps(asked_for),
                ),
            ]
        )
        return ToolOutcome(content=self.ask(question=asked.render()).to_statement())

    @classproperty
    def answer_tool(cls) -> Tool:
        """
        Unlike :attr:`~llm_reasoner.agent.Agent.answer_tool`, also takes how each trial
        run for the question is judged.
        """
        return GiveAnswer(further_entries_file=InnerWorldSubAgentFile.TRIALS_JUDGED)

    def start_conversation(self) -> None:
        """
        Differs from :meth:`~llm_reasoner.agent.Agent.start_conversation` in also
        forgetting the trials judged in the last one and counting trials anew.
        """
        super().start_conversation()
        self._tried_values = []
        self._trials_run_before_request = len(self.runner.trials)

    @property
    def trials_left(self) -> int | None:
        """
        How many trials the request being resolved is still worth; ``None`` when no
        number was stated for it.
        """
        if self.trials_worth_of_request is None:
            return None
        trials_run = len(self.runner.trials) - self._trials_run_before_request
        return self.trials_worth_of_request - trials_run

    def tried_values(self) -> list[TriedValues]:
        """
        Differs from :meth:`~llm_reasoner.subagents.SubAgent.tried_values` in
        answering the values of every action of a trial judged in this conversation.
        """
        return list(self._tried_values)

    def _judged(self, *, stated: Mapping[str, Any]) -> AgentAnswer | Rejection:
        """
        Differs from :meth:`~llm_reasoner.agent.Agent._judged` in refusing an answer
        that leaves a trial run for the question unjudged, or judges one that was not
        run for it, and in keeping how each trial was judged.
        """
        trials = {
            trial.number: trial
            for trial in self.runner.trials[self._trials_run_before_request :]
            if not any(kept.trial_number == trial.number for kept in self._tried_values)
        }
        judgements = stated[InnerWorldAnswerKey.TRIALS_JUDGED]
        numbers_judged = [
            judgement[InnerWorldAnswerKey.TRIAL] for judgement in judgements
        ]
        not_run = [
            number
            for position, number in enumerate(numbers_judged)
            if number not in trials or number in numbers_judged[:position]
        ]
        if not_run:
            return JudgedTrialsNotRun(trial_numbers=not_run)
        unjudged = [number for number in trials if number not in numbers_judged]
        if unjudged:
            return TrialsLeftUnjudged(trial_numbers=unjudged)
        judged = super()._judged(stated=stated)
        if isinstance(judged, Rejection):
            return judged
        for judgement in judgements:
            self._tried_values.extend(
                TriedValues(
                    described_type=type(tried.action),
                    values_by_attribute={
                        name: self._individual_stated(value=value)
                        for name, value in tried.stated_fields.items()
                    },
                    trial_number=judgement[InnerWorldAnswerKey.TRIAL],
                    did_what_was_asked=judgement[
                        InnerWorldAnswerKey.DID_WHAT_WAS_ASKED
                    ],
                )
                for tried in trials[judgement[InnerWorldAnswerKey.TRIAL]].tried_actions
            )
        return TrialJudgingAnswer(
            answer=judged.answer,
            findings=judged.findings,
            unknown=judged.unknown,
            trials_judged=list(judgements),
            trials_left=self.trials_left,
        )

    def _individual_stated(self, *, value: Any) -> Any:
        """
        :param value: The value of a field as a model stated it.
        :return: The individual it names when it is a handle naming one, otherwise the
            value as stated.
        """
        if isinstance(value, str) and self.handles.naming_error(handle=value) is None:
            return self.handles.individual_of(handle=value)
        return value

    def _call_refusal(self, *, request: ToolRequest) -> Rejection | None:
        """
        Differs from :meth:`~llm_reasoner.agent.Agent._call_refusal` in refusing trials
        that rest on a call never made, trials of an individual a tool measures that
        rest neither on its measure nor on an earlier trial of it, and trials beyond
        what the request being resolved is worth.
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
        if self.trials_left is None or len(trials) <= self.trials_left:
            return None
        return TrialsBeyondWorth(
            trials_worth=self.trials_worth_of_request,
            trials_run=self.trials_worth_of_request - self.trials_left,
            trials_asked=len(trials),
        )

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
