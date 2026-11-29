"""
Having a language model state something through one tool and sending back what does
not hold, until a statement is accepted or the repairs allowed are used up.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any

from llm_reasoner.agent import AnswerNotGiven
from llm_reasoner.clients.conversation import (
    Conversation,
    ModelTurn,
    ToolCallingClient,
    ToolResults,
    UserMessage,
)
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.prompt_structure import PromptBlock
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import Tool, ToolBox, ToolCall, ToolOutcome, ToolRequest


# %% names
class StatementSection(StrEnum):
    """
    The sections a dialogue adds to what its model is told.
    """

    REJECTION = "rejection"
    """
    Why what the model wrote was refused.
    """


# %% what a dialogue finds
@dataclass(frozen=True, kw_only=True)
class StatementNotRead(Rejection):
    """
    A call could not be read as a statement: it did not fit the tool's schema, or
    called a tool that was not offered.
    """

    error: Any
    """
    What was wrong with the call, as the model was told.
    """


@dataclass(frozen=True, kw_only=True)
class SeveralStatementsInOneTurn(Rejection):
    """
    The model called tools several times in one turn, where a statement is one call;
    none of the calls was judged.
    """

    statement_tool: str
    """
    The tool a statement is made by, which is called once in a turn.
    """

    calls_made: int
    """
    How many calls the turn held.
    """


@dataclass(frozen=True, kw_only=True)
class AcceptedStatement:
    """
    What a model stated, as its judge read it, with what it took to get it.
    """

    value: Any
    """
    The statement as the judge read it.
    """

    repairs: int
    """
    How many refused statements were sent back before this one was accepted.
    """


# %% the dialogue
@dataclass(kw_only=True)
class StatementDialogue:
    """
    Asks a model for one statement through one tool, judges each statement and sends a
    refused one back with why.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    statement_tool: Tool
    """
    The tool the model states by.
    """

    max_repairs: int = 2
    """
    How often a refused statement is sent back before the dialogue gives up.
    """

    def accepted_statement(
        self, *, conversation: Conversation, judge: Callable[..., Any]
    ) -> AcceptedStatement:
        """
        :param conversation: The conversation holding what the model is asked.
        :param judge: Reads the arguments of a statement, given as ``stated``, and
            returns what it reads or a :class:`Rejection`.
        :return: The first statement the judge accepts.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed.
        """
        toolbox = ToolBox(tools=[self.statement_tool])
        for repairs in range(self.max_repairs + 1):
            turn = self.client.next_turn(
                conversation=conversation, tools=toolbox.definitions()
            )
            conversation.messages.append(turn)
            judged = self._turn_judged(
                turn=turn, toolbox=toolbox, judge=judge, conversation=conversation
            )
            if not isinstance(judged, Rejection):
                return AcceptedStatement(value=judged, repairs=repairs)
        raise AnswerRepairsExhausted(repairs=self.max_repairs, last_rejection=judged)

    def _turn_judged(
        self,
        *,
        turn: ModelTurn,
        toolbox: ToolBox,
        judge: Callable[..., Any],
        conversation: Conversation,
    ) -> Any:
        """
        Judges what the model's turn states and tells the model what came of it.

        :return: What the judge read when the turn states something that holds,
            otherwise why the turn is refused.
        """
        tool_name = self.statement_tool.definition.name
        if not turn.tool_requests:
            rejection = AnswerNotGiven(answer_tool=tool_name)
            block = PromptBlock(
                section=StatementSection.REJECTION,
                body=json.dumps({type(rejection).__name__: rejection.details()}),
            )
            conversation.messages.append(UserMessage(text=block.render()))
            return rejection
        if len(turn.tool_requests) > 1:
            rejection = SeveralStatementsInOneTurn(
                statement_tool=tool_name, calls_made=len(turn.tool_requests)
            )
            conversation.messages.append(
                ToolResults(
                    calls=[
                        self._refused_call(request=request, rejection=rejection)
                        for request in turn.tool_requests
                    ]
                )
            )
            return rejection
        (request,) = turn.tool_requests
        checked = toolbox.call(request=request)
        if checked.outcome.is_error:
            conversation.messages.append(ToolResults(calls=[checked]))
            return StatementNotRead(error=checked.outcome.content)
        judged = judge(stated=request.arguments)
        if isinstance(judged, Rejection):
            checked = self._refused_call(request=request, rejection=judged)
        conversation.messages.append(ToolResults(calls=[checked]))
        return judged

    @staticmethod
    def _refused_call(*, request: ToolRequest, rejection: Rejection) -> ToolCall:
        """
        :return: The call answered with why it is refused.
        """
        return ToolCall(
            request=request,
            outcome=ToolOutcome.from_error(
                kind=type(rejection).__name__, details=rejection.details()
            ),
        )
