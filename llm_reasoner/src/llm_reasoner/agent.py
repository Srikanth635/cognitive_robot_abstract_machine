"""
An agent: a language model with a role, tools of its own and a conversation it keeps,
which answers a question by calling its tools and stating what its answer rests on.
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

from llm_reasoner.clients.conversation import (
    Conversation,
    ModelTurn,
    ToolCallingClient,
    ToolResults,
    UserMessage,
)
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.exceptions import AnswerRepairsExhausted, ToolTurnsExhausted
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import (
    Tool,
    ToolBox,
    ToolCall,
    ToolDefinition,
    ToolOutcome,
    ToolRequest,
)


# %% names
class AgentDefinitionFile(PathEnumeration):
    """
    The files defining the tools every agent has.
    """

    GIVE_ANSWER = Path(__file__).parent / "tool_definitions" / "give_answer.json"
    """
    What a model is told about giving its answer.
    """


class AnswerKey(StrEnum):
    """
    The keys of the answer a model gives.
    """

    ANSWER = "answer"
    """
    The answer to the question, in words.
    """

    FINDINGS = "findings"
    """
    Every handle and value the answer rests on.
    """

    UNKNOWN = "unknown"
    """
    What the question asks that the agent's tools do not tell.
    """


class FindingKey(StrEnum):
    """
    The keys of one finding of an answer.
    """

    STATEMENT = "statement"
    """
    What was found, in words.
    """

    VALUE = "value"
    """
    The handle or value found.
    """

    CALL = "call"
    """
    The number of the call whose result holds the value.
    """


class ToolResultKey(StrEnum):
    """
    The keys of what a model is shown of a call's result.
    """

    CALL = "call"
    """
    The number of the call within its conversation, which a finding cites.
    """

    RESULT = "result"
    """
    What the tool returned.
    """

    ACCEPTED = "accepted"
    """
    Whether an answer was accepted.
    """


class AgentPromptSection(StrEnum):
    """
    The sections of what an agent tells its model.
    """

    ROLE = "role"
    """
    What the agent is and what it answers about.
    """

    RULES = "rules"
    """
    How the model answers.
    """

    REJECTION = "rejection"
    """
    Why what the model wrote was refused, as data.
    """


class AgentRuleName(StrEnum):
    """
    The rules an agent's model answers by, each named for what it governs.
    """

    TOOLS = "tools"
    """
    What an answer may be taken from.
    """

    ANSWER = "answer"
    """
    How the answer is given.
    """

    FINDINGS = "findings"
    """
    How what the answer rests on is stated.
    """

    UNKNOWN = "unknown"
    """
    How to say that the tools do not tell.
    """

    REPAIR = "repair"
    """
    How a refused answer is given again.
    """


# %% answers
@dataclass(frozen=True, kw_only=True)
class Finding:
    """
    One thing an answer rests on, traced to the tool call that returned it.
    """

    statement: str
    """
    What was found, in words.
    """

    value: Any
    """
    The handle or value found, as the tool returned it.
    """

    call: ToolCall
    """
    The call whose result holds the value.
    """

    grade: EvidenceGrade | None
    """
    How well the value is backed, when the tool states it with a grade.
    """

    def to_statement(self) -> dict[str, Any]:
        """
        :return: The finding as a tool states it to a model, as JSON data: what was
            found, the value, and its grade when it has one.
        """
        statement = {
            FindingKey.STATEMENT: self.statement,
            FindingKey.VALUE: self.value,
        }
        if self.grade is not None:
            statement[GradedValueKey.GRADE] = self.grade
        return statement


@dataclass(frozen=True, kw_only=True)
class AgentAnswer:
    """
    An agent's answer to a question, with what it rests on and what it leaves open.
    """

    answer: str
    """
    The answer, in words.
    """

    findings: list[Finding]
    """
    Every handle and value the answer rests on, each checked against a tool result.
    """

    unknown: list[str]
    """
    What the question asks that the agent's tools do not tell.
    """

    def to_statement(self) -> dict[str, Any]:
        """
        :return: The answer as a tool states it to a model, as JSON data: the answer in
            words, every finding and what is left unknown.
        """
        return {
            AnswerKey.ANSWER: self.answer,
            AnswerKey.FINDINGS: [finding.to_statement() for finding in self.findings],
            AnswerKey.UNKNOWN: list(self.unknown),
        }


# %% refused answers
@dataclass(frozen=True, kw_only=True)
class AnswerNotGiven(Rejection):
    """
    The model wrote text and called no tool, so it gave no answer.
    """

    answer_tool: str
    """
    The tool an answer is given by.
    """


@dataclass(frozen=True, kw_only=True)
class AnswerGivenWithOtherCalls(Rejection):
    """
    The model answered in the same turn in which it called other tools, before it could
    read their results.
    """

    answer_tool: str
    """
    The tool an answer is given by, which is called alone.
    """


@dataclass(frozen=True, kw_only=True)
class FindingCitesUnknownCall(Rejection):
    """
    A finding cites a call that was not made in the conversation.
    """

    call: int
    """
    The number the finding cites.
    """

    calls_made: int
    """
    How many calls have been made, numbered from 1.
    """


@dataclass(frozen=True, kw_only=True)
class FindingCitesFailedCall(Rejection):
    """
    A finding cites a call that returned an error, which states nothing.
    """

    call: int
    """
    The number the finding cites.
    """


@dataclass(frozen=True, kw_only=True)
class FindingNotInResult(Rejection):
    """
    A finding states a value that the result of the call it cites does not hold.
    """

    call: int
    """
    The number the finding cites.
    """

    value: Any
    """
    The value the finding states.
    """


# %% the result a finding cites
@dataclass(frozen=True, kw_only=True)
class CitedResult:
    """
    The result of a tool call, as a finding citing it is checked against.
    """

    call: ToolCall
    """
    The call cited.
    """

    def states(self, *, value: Any) -> bool:
        """
        :param value: A handle or value a finding states.
        :return: Whether the result holds that value anywhere in its data.
        """
        return any(self._is_same(node, value) for node in self._nodes())

    def grade_of(self, *, value: Any) -> EvidenceGrade | None:
        """
        :param value: A value a finding states.
        :return: The grade the result states the value with, or ``None`` when it states
            it with none.
        """
        for node in self._nodes():
            if not isinstance(node, Mapping):
                continue
            if GradedValueKey.VALUE not in node or GradedValueKey.GRADE not in node:
                continue
            is_graded = node[GradedValueKey.GRADE] in list(EvidenceGrade)
            if is_graded and self._is_same(node[GradedValueKey.VALUE], value):
                return EvidenceGrade(node[GradedValueKey.GRADE])
        return None

    def _nodes(self) -> list[Any]:
        """
        :return: Every piece of what the tool returned: the data itself, and whatever
            its objects and arrays hold at any depth. The number of the call is no part
            of it.
        """
        nodes, unvisited = [], [self.call.outcome.content[ToolResultKey.RESULT]]
        while unvisited:
            node = unvisited.pop()
            nodes.append(node)
            if isinstance(node, Mapping):
                unvisited.extend(node.values())
            elif isinstance(node, list):
                unvisited.extend(node)
        return nodes

    @staticmethod
    def _is_same(found: Any, stated: Any) -> bool:
        """
        :return: Whether two pieces of JSON data are the same; a truth value is never
            the same as a number.
        """
        if isinstance(found, bool) != isinstance(stated, bool):
            return False
        return found == stated


# %% the answer tool
class SchemaKey(StrEnum):
    """
    The keys of a JSON schema an answer's shape is extended by.
    """

    PROPERTIES = "properties"
    """
    The entries an object takes, by name.
    """

    REQUIRED = "required"
    """
    The names of the entries an object has to give.
    """


@dataclass(kw_only=True)
class GiveAnswer(Tool):
    """
    The tool a model gives its answer by. Its agent judges the answer; the tool only
    gives the answer a shape that is checked like any other call.
    """

    definition_file: Path = AgentDefinitionFile.GIVE_ANSWER
    """
    The file defining the tool, and with it the shape of an answer.
    """

    further_entries_file: Path | None = None
    """
    A file holding entries an answer takes beside those of :attr:`definition_file`, as
    the properties of a JSON schema and those of them required; ``None`` for none.
    """

    @property
    def definition(self) -> ToolDefinition:
        definition = ToolDefinition.from_file(path=self.definition_file)
        if self.further_entries_file is None:
            return definition
        further = json.loads(self.further_entries_file.read_text())
        schema = definition.input_schema
        return ToolDefinition(
            name=definition.name,
            description=definition.description,
            input_schema={
                **schema,
                SchemaKey.PROPERTIES: {
                    **schema[SchemaKey.PROPERTIES],
                    **further[SchemaKey.PROPERTIES],
                },
                SchemaKey.REQUIRED: [
                    *schema[SchemaKey.REQUIRED],
                    *further[SchemaKey.REQUIRED],
                ],
            },
        )

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(content={ToolResultKey.ACCEPTED: True})


# %% the agent
@dataclass(kw_only=True)
class Agent:
    """
    A language model with a role and tools of its own. Asked a question, it calls its
    tools as it sees fit and answers with what every part of the answer rests on.

    .. note:: A value the model states without a tool result holding it is refused, so
        an answer never rests on the model's own guess.
    """

    role: str
    """
    What the agent is and what it answers about, as its model is told.
    """

    tools: list[Tool]
    """
    The tools the model may call to answer.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    max_turns: int = 12
    """
    How many turns the model may take over one question before the agent gives up.
    """

    max_repairs: int = 1
    """
    How often a refused answer is sent back for one question before the agent gives up.
    """

    conversation: Conversation = field(init=False)
    """
    The conversation with the model, kept across questions until a new one is started.
    """

    def __post_init__(self) -> None:
        """
        Starts the agent's first conversation.
        """
        self.start_conversation()

    @classproperty
    def answer_tool(cls) -> Tool:
        """
        The tool the agent's model gives its answer by.
        """
        return GiveAnswer()

    def start_conversation(self) -> None:
        """
        Starts a new conversation, in which the model remembers nothing of the last.
        """
        self.conversation = Conversation(system_prompt=self.system_prompt().render())

    # %% what the model is told
    def system_prompt(self) -> Prompt:
        """
        :return: The agent's system prompt: its role and the rules it answers by.
        """
        return Prompt(
            blocks=[
                PromptBlock(section=AgentPromptSection.ROLE, body=self.role),
                PromptBlock(
                    section=AgentPromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    def rules(self) -> list[PromptRule]:
        """
        :return: The rules every agent's model answers by, in the order they are stated.
        """
        answer_tool = self.answer_tool.definition.name
        return [
            PromptRule(
                name=AgentRuleName.TOOLS,
                text="answer only from what your tools return in this conversation; "
                "what you know of the subject yourself is no answer.",
            ),
            PromptRule(
                name=AgentRuleName.ANSWER,
                text=f"give your answer by calling {answer_tool}, alone in its turn "
                "and after the results it rests on have come back; never answer in "
                "plain text.",
            ),
            PromptRule(
                name=AgentRuleName.FINDINGS,
                text=f'list under "{AnswerKey.FINDINGS}" every handle and value your '
                "answer rests on, each copied exactly from a tool result, with the "
                f'"{ToolResultKey.CALL}" number that result carries; one finding '
                "holds one handle or one value, so several handles are several "
                "findings, never a list or a text joining them.",
            ),
            PromptRule(
                name=AgentRuleName.UNKNOWN,
                text=f'list under "{AnswerKey.UNKNOWN}" whatever the '
                "question asks that your tools do not tell you; never fill it in "
                "yourself.",
            ),
            PromptRule(
                name=AgentRuleName.REPAIR,
                text="a refused answer says what was wrong with it; correct that and "
                "answer again.",
            ),
        ]

    # %% asking
    def ask(self, *, question: str) -> AgentAnswer:
        """
        :param question: What the agent is asked, in words.
        :return: The model's answer, every finding checked against the tool result it
            cites.
        :raises AnswerRepairsExhausted: When the model gives a refused answer after the
            repairs allowed.
        :raises ToolTurnsExhausted: When the model gives no accepted answer within the
            turns allowed.
        """
        self.conversation.messages.append(UserMessage(text=question))
        toolbox = ToolBox(tools=[*self.tools, self.answer_tool])
        repairs = 0
        for _ in range(self.max_turns):
            turn = self.client.next_turn(
                conversation=self.conversation, tools=toolbox.definitions()
            )
            self.conversation.messages.append(turn)
            judged = self._turn_taken(turn=turn, toolbox=toolbox)
            if isinstance(judged, AgentAnswer):
                return judged
            if judged is None:
                continue
            if repairs == self.max_repairs:
                raise AnswerRepairsExhausted(repairs=repairs, last_rejection=judged)
            repairs += 1
        raise ToolTurnsExhausted(turns=self.max_turns)

    def _turn_taken(
        self, *, turn: ModelTurn, toolbox: ToolBox
    ) -> AgentAnswer | Rejection | None:
        """
        Runs what the model's turn asks for and tells the model what came of it.

        :return: The answer when the turn gives one that is accepted, why it is refused
            when it gives one that is not, and ``None`` when the model goes on working.
        """
        answer_tool = self.answer_tool.definition.name
        answering = [
            request
            for request in turn.tool_requests
            if request.tool_name == answer_tool
        ]
        if not turn.tool_requests:
            rejection = AnswerNotGiven(answer_tool=answer_tool)
            self.conversation.messages.append(
                self._refusal_message(rejection=rejection)
            )
            return rejection
        if not answering:
            self._tell_results(calls=self._calls_run(turn=turn, toolbox=toolbox))
            return None
        if len(turn.tool_requests) > 1:
            rejection = AnswerGivenWithOtherCalls(answer_tool=answer_tool)
            self._tell_results(
                calls=self._calls_run(turn=turn, toolbox=toolbox, refusing=rejection)
            )
            return rejection
        return self._answer_given(request=answering[0], toolbox=toolbox)

    def _answer_given(
        self, *, request: ToolRequest, toolbox: ToolBox
    ) -> AgentAnswer | Rejection | None:
        """
        :param request: The model's call of the answer tool, alone in its turn.
        :return: The answer when it is accepted, why it is refused when its findings do
            not hold, and ``None`` when it misses the shape of an answer, which the
            model is told like any other call that breaks its tool's schema.
        """
        checked = toolbox.call(request=request)
        if checked.outcome.is_error:
            self._tell_results(calls=[checked])
            return None
        judged = self._judged(stated=request.arguments)
        if isinstance(judged, Rejection):
            self._tell_results(calls=[self._refused(request=request, rejection=judged)])
            return judged
        self._tell_results(calls=[checked])
        return judged

    # %% running tools
    def _calls_run(
        self, *, turn: ModelTurn, toolbox: ToolBox, refusing: Rejection | None = None
    ) -> list[ToolCall]:
        """
        :param refusing: Why an answer given in the turn is refused, when it holds one.
        :return: Every call of the turn with its outcome: a tool's result under the
            number a finding cites it by, and a refused answer with why.
        """
        answer_tool = self.answer_tool.definition.name
        calls: list[ToolCall] = []
        next_number = len(self._numbered_calls()) + 1
        for request in turn.tool_requests:
            if request.tool_name == answer_tool:
                calls.append(self._refused(request=request, rejection=refusing))
                continue
            refusal = self._call_refusal(request=request)
            outcome = (
                toolbox.call(request=request).outcome
                if refusal is None
                else ToolOutcome.from_rejection(rejection=refusal)
            )
            numbered = ToolOutcome(
                content={
                    ToolResultKey.CALL: next_number,
                    ToolResultKey.RESULT: outcome.content,
                },
                is_error=outcome.is_error,
            )
            calls.append(ToolCall(request=request, outcome=numbered))
            next_number += 1
        return calls

    def _call_refusal(self, *, request: ToolRequest) -> Rejection | None:
        """
        :param request: A call of one of the agent's tools its model asks for.
        :return: Why the agent does not let the call run, or ``None`` when it does;
            every call runs unless an agent says otherwise.
        """
        return None

    def _tell_results(self, *, calls: list[ToolCall]) -> None:
        """
        Tells the model what the calls of its latest turn returned.
        """
        self.conversation.messages.append(ToolResults(calls=calls))

    def _numbered_calls(self) -> dict[int, ToolCall]:
        """
        :return: The calls of the conversation a finding may cite, by their number:
            every call but those of the answer tool, counted from 1 in the order made.
        """
        answer_tool = self.answer_tool.definition.name
        citable = [
            call
            for call in self.conversation.tool_calls()
            if call.request.tool_name != answer_tool
        ]
        return dict(enumerate(citable, start=1))

    # %% judging an answer
    def _judged(self, *, stated: Mapping[str, Any]) -> AgentAnswer | Rejection:
        """
        :param stated: An answer as the model gave it, of the shape of an answer.
        :return: The answer with every finding traced to its call, or why the first
            finding that does not hold is refused.
        """
        numbered = self._numbered_calls()
        findings: list[Finding] = []
        for finding in stated[AnswerKey.FINDINGS]:
            rejection = self._finding_rejection(finding=finding, numbered=numbered)
            if rejection is not None:
                return rejection
            findings.append(
                self._traced_finding(
                    finding=finding, call=numbered[finding[FindingKey.CALL]]
                )
            )
        return AgentAnswer(
            answer=stated[AnswerKey.ANSWER],
            findings=findings,
            unknown=list(stated[AnswerKey.UNKNOWN]),
        )

    def _traced_finding(self, *, finding: Mapping[str, Any], call: ToolCall) -> Finding:
        """
        :param finding: One finding as the model stated it, which is not refused.
        :param call: The call the finding cites.
        :return: The finding traced to that call, with the grade its result states the
            value with.
        """
        return Finding(
            statement=finding[FindingKey.STATEMENT],
            value=finding[FindingKey.VALUE],
            call=call,
            grade=self._cited_result(call=call).grade_of(
                value=finding[FindingKey.VALUE]
            ),
        )

    def _cited_result(self, *, call: ToolCall) -> CitedResult:
        """
        :param call: A call a finding cites.
        :return: The result of the call, as a finding citing it is checked against.
        """
        return CitedResult(call=call)

    def _finding_rejection(
        self, *, finding: Mapping[str, Any], numbered: dict[int, ToolCall]
    ) -> Rejection | None:
        """
        :param finding: One finding as the model stated it.
        :param numbered: The calls a finding may cite, by their number.
        :return: Why the finding is refused, or ``None`` when the result of the call it
            cites holds the value it states.
        """
        number = finding[FindingKey.CALL]
        if number not in numbered:
            return FindingCitesUnknownCall(call=number, calls_made=len(numbered))
        if numbered[number].outcome.is_error:
            return FindingCitesFailedCall(call=number)
        if not self._cited_result(call=numbered[number]).states(
            value=finding[FindingKey.VALUE]
        ):
            return FindingNotInResult(call=number, value=finding[FindingKey.VALUE])
        return None

    # %% refusing
    @staticmethod
    def _refused(*, request: ToolRequest, rejection: Rejection) -> ToolCall:
        """
        :return: The model's call of the answer tool, answered with why the answer is
            refused.
        """
        return ToolCall(
            request=request,
            outcome=ToolOutcome.from_rejection(rejection=rejection),
        )

    @staticmethod
    def _refusal_message(*, rejection: Rejection) -> UserMessage:
        """
        :return: A message telling the model, as data, why what it wrote was refused.
        """
        block = PromptBlock(
            section=AgentPromptSection.REJECTION,
            body=json.dumps({type(rejection).__name__: rejection.details()}),
        )
        return UserMessage(text=block.render())
