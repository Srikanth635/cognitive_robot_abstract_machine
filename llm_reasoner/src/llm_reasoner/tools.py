"""
Tools a language model may call, whichever provider serves the model: what a tool is,
how a call is checked and run, and the record of a call with what it returned.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from jsonschema import Draft202012Validator
from typing_extensions import TYPE_CHECKING, Any

from llm_reasoner.exceptions import ToolNameTaken
from llm_reasoner.rejection import Rejection

if TYPE_CHECKING:
    from krrood.exceptions import DataclassException


# %% what a model is told about a tool
class ToolDefinitionKey(StrEnum):
    """
    The keys of a tool definition, as its file stores it.
    """

    NAME = "name"
    """
    The name the model calls the tool by.
    """

    DESCRIPTION = "description"
    """
    What the tool is for, in labelled parts.
    """

    INPUT_SCHEMA = "input_schema"
    """
    The JSON schema of the input the tool takes.
    """


class ToolDescriptionKey(StrEnum):
    """
    The parts of a tool's description, each stated on a line of its own.
    """

    PURPOSE = "purpose"
    """
    What the tool does.
    """

    RETURNS = "returns"
    """
    What a call answers.
    """

    USE_WHEN = "use_when"
    """
    When to call the tool.
    """

    AVOID = "avoid"
    """
    When not to call it, and what to do instead.
    """


@dataclass(frozen=True, kw_only=True)
class ToolDescription:
    """
    What a model is told a tool is for, in labelled parts.
    """

    purpose: str
    """
    What the tool does.
    """

    returns: str
    """
    What a call answers.
    """

    use_when: str | None = None
    """
    When to call the tool, if that needs saying.
    """

    avoid: str | None = None
    """
    When not to call it, and what to do instead, if that needs saying.
    """

    @classmethod
    def from_json(cls, *, stored: Mapping[str, Any]) -> ToolDescription:
        """
        :param stored: The description as a JSON object of its parts.
        :return: The description.
        """
        return cls(
            purpose=stored[ToolDescriptionKey.PURPOSE],
            returns=stored[ToolDescriptionKey.RETURNS],
            use_when=stored.get(ToolDescriptionKey.USE_WHEN),
            avoid=stored.get(ToolDescriptionKey.AVOID),
        )

    def render(self) -> str:
        """
        :return: The description as the model reads it, one labelled part per line.
        """
        parts = {
            ToolDescriptionKey.PURPOSE: self.purpose,
            ToolDescriptionKey.RETURNS: self.returns,
            ToolDescriptionKey.USE_WHEN: self.use_when,
            ToolDescriptionKey.AVOID: self.avoid,
        }
        return "\n".join(
            f"{key}: {part}" for key, part in parts.items() if part is not None
        )


@dataclass(frozen=True, kw_only=True)
class ToolDefinition:
    """
    What the model is told about a tool: its name, what it does, and the input it takes.
    """

    name: str
    """
    The name the model calls the tool by.
    """

    description: ToolDescription
    """
    What the tool does and when to call it.
    """

    input_schema: dict[str, Any]
    """
    The JSON schema of the input the tool takes.
    """

    @classmethod
    def from_file(cls, *, path: Path) -> ToolDefinition:
        """
        :param path: A file storing a definition as JSON.
        :return: The definition.
        """
        stored = json.loads(path.read_text())
        return cls(
            name=stored[ToolDefinitionKey.NAME],
            description=ToolDescription.from_json(
                stored=stored[ToolDefinitionKey.DESCRIPTION]
            ),
            input_schema=stored[ToolDefinitionKey.INPUT_SCHEMA],
        )


# %% what a call returns
class ToolErrorKey(StrEnum):
    """
    The keys of an error a tool call returns.
    """

    ERROR = "error"
    """
    What went wrong, named.
    """

    TOOL = "tool"
    """
    The tool called.
    """

    TOOLS = "tools"
    """
    The tools offered.
    """

    PROBLEMS = "problems"
    """
    Each way the input breaks the tool's schema.
    """

    MESSAGE = "message"
    """
    What is wrong with the call, in words.
    """

    CORRECTION = "correction"
    """
    How to correct the call.
    """


class ToolErrorKind(StrEnum):
    """
    The errors a tool box reports before any tool runs.
    """

    UNKNOWN_TOOL = "UnknownTool"
    """
    No offered tool has the name called.
    """

    INPUT_BREAKS_SCHEMA = "InputBreaksSchema"
    """
    The input does not fit the tool's schema.
    """


@dataclass(frozen=True, kw_only=True)
class ToolOutcome:
    """
    What running a tool returned to the model. A call that cannot be answered returns an
    error as data, which the model can read and correct, and raises nothing.
    """

    content: Any
    """
    The result, or what went wrong, as JSON data.
    """

    is_error: bool = False
    """
    Whether the call could not be answered.
    """

    @classmethod
    def from_error(cls, *, kind: str, details: Mapping[str, Any]) -> ToolOutcome:
        """
        :param kind: What went wrong, named.
        :param details: What the error found.
        :return: An outcome stating the error with its details.
        """
        return cls(content={ToolErrorKey.ERROR: kind, **details}, is_error=True)

    @classmethod
    def from_rejection(cls, *, rejection: Rejection) -> ToolOutcome:
        """
        :param rejection: Why the call is refused.
        :return: An outcome stating the rejection as an error: its kind and what it
            found.
        """
        return cls.from_error(
            kind=type(rejection).__name__, details=rejection.details()
        )

    @classmethod
    def from_exception(cls, *, error: DataclassException) -> ToolOutcome:
        """
        :param error: The error answering the call would raise.
        :return: An outcome stating the error as data: its kind, what is wrong and how
            to correct the call.
        """
        return cls.from_error(
            kind=type(error).__name__,
            details={
                ToolErrorKey.MESSAGE: error.error_message(),
                ToolErrorKey.CORRECTION: error.suggest_correction(),
            },
        )


# %% tools and calls
class Tool(ABC):
    """
    Something a language model may call.
    """

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition:
        """
        What the model is told about the tool.
        """

    @abstractmethod
    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        """
        :param arguments: The input of the call, already checked against the schema.
        :return: What the call returns to the model.
        """


@dataclass(frozen=True, kw_only=True)
class ToolRequest:
    """
    A call a model asks for.
    """

    call_id: str
    """
    The identifier the model's provider gives the call, which its result is matched by.
    """

    tool_name: str
    """
    The name of the tool called.
    """

    arguments: dict[str, Any]
    """
    The input of the call.
    """


@dataclass(frozen=True, kw_only=True)
class ToolCall:
    """
    One call a model made, with what it returned.
    """

    request: ToolRequest
    """
    The call the model asked for.
    """

    outcome: ToolOutcome
    """
    What the call returned to the model.
    """


@dataclass(frozen=True, kw_only=True)
class ToolBox:
    """
    The tools offered to a model: checks each call against its tool's schema and runs
    it.
    """

    tools: list[Tool]
    """
    The tools offered, each under a name of its own.
    """

    def __post_init__(self) -> None:
        """
        :raises ToolNameTaken: When two of the tools have the same name.
        """
        names = Counter(tool.definition.name for tool in self.tools)
        taken = [name for name, count in names.items() if count > 1]
        if taken:
            raise ToolNameTaken(tool_name=taken[0])

    def definitions(self) -> list[ToolDefinition]:
        """
        :return: The definitions of the tools, in the order they are offered.
        """
        return [tool.definition for tool in self.tools]

    def call(self, *, request: ToolRequest) -> ToolCall:
        """
        :param request: The call a model asks for.
        :return: The call with what it returns: the tool's result, or an error naming
            what was wrong with the call, so that the model can correct it.
        """
        return ToolCall(request=request, outcome=self._outcome(request=request))

    def _outcome(self, *, request: ToolRequest) -> ToolOutcome:
        """
        :param request: The call a model asks for.
        :return: What the call returns, the tool running only when it is offered and
            its input fits its schema.
        """
        tools_by_name = {tool.definition.name: tool for tool in self.tools}
        if request.tool_name not in tools_by_name:
            return ToolOutcome.from_error(
                kind=ToolErrorKind.UNKNOWN_TOOL,
                details={
                    ToolErrorKey.TOOL: request.tool_name,
                    ToolErrorKey.TOOLS: list(tools_by_name),
                },
            )
        tool = tools_by_name[request.tool_name]
        validator = Draft202012Validator(tool.definition.input_schema)
        problems = [
            problem.message for problem in validator.iter_errors(request.arguments)
        ]
        if problems:
            return ToolOutcome.from_error(
                kind=ToolErrorKind.INPUT_BREAKS_SCHEMA,
                details={
                    ToolErrorKey.TOOL: request.tool_name,
                    ToolErrorKey.PROBLEMS: problems,
                },
            )
        return tool.run(arguments=request.arguments)
