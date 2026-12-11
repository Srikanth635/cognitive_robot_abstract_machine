"""
Having a language model write how a task is carried out, step by step, from what it
knows of the task and of no home in particular.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import (
    Conversation,
    ToolCallingClient,
    UserMessage,
)
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.general_knowledge.statement_dialogue import StatementDialogue
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule


# %% names
class InstructionWriterFile(PathEnumeration):
    """
    The files holding what the writer's model is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "instruction_writer_role.md"
    """
    What the model is, what it is given and what becomes of what it writes.
    """

    RULES = Path(__file__).parent / "prompts" / "instruction_writer_rules.json"
    """
    The text of every rule the model writes by, under the rule's name; a key of the
    statement appears as its :class:`InstructionKey` member's name in braces.
    """

    GIVE_INSTRUCTIONS = (
        Path(__file__).parent / "tool_definitions" / "give_instructions.json"
    )
    """
    The tool the model states instructions by.
    """


class InstructionKey(StrEnum):
    """
    The keys of the instructions a model states.
    """

    STEPS = "steps"
    """
    The steps, in the order they are carried out.
    """

    INSTRUCTION = "instruction"
    """
    What is done in one step.
    """

    DETAIL = "detail"
    """
    How one step is done well.
    """

    ASSUMPTIONS = "assumptions"
    """
    What the model took for granted that the task did not say.
    """

    RESULT = "result"
    """
    What is true once every step is done.
    """


class InstructionPromptSection(StrEnum):
    """
    The sections of what the writer tells its model.
    """

    ROLE = "role"
    """
    What the model is and what it writes.
    """

    RULES = "rules"
    """
    How the model writes instructions.
    """

    TASK = "task"
    """
    The task to write instructions for.
    """


class InstructionRuleName(StrEnum):
    """
    The rules the writer's model writes instructions by.
    """

    STATEMENT = "statement"
    """
    How the instructions are given.
    """

    STEPS = "steps"
    """
    What one step is.
    """

    WORDING = "wording"
    """
    How a step is worded.
    """

    THINGS = "things"
    """
    How the things a step handles are named.
    """

    SCOPE = "scope"
    """
    What the instructions cover.
    """

    ASSUMPTIONS = "assumptions"
    """
    How what was taken for granted is stated.
    """

    RESULT = "result"
    """
    How the outcome of the steps is stated.
    """

    REPAIR = "repair"
    """
    What to do with a refusal.
    """


# %% what a writing gives
@dataclass(frozen=True, kw_only=True)
class InstructionStep:
    """
    One step of the instructions for a task.
    """

    instruction: str
    """
    What is done in the step, as one sentence telling the reader to do it.
    """

    detail: str
    """
    How the step is done well or where exactly a thing goes; empty when the instruction
    says it all.
    """

    @classmethod
    def from_statement(cls, *, stated: Mapping[str, Any]) -> InstructionStep:
        """
        :param stated: One step as a model states it.
        :return: The step.
        """
        return cls(
            instruction=stated[InstructionKey.INSTRUCTION],
            detail=stated[InstructionKey.DETAIL],
        )

    def to_statement(self) -> dict[str, str]:
        """
        :return: The step as a model states it and is told it.
        """
        return {
            InstructionKey.INSTRUCTION: self.instruction,
            InstructionKey.DETAIL: self.detail,
        }


@dataclass(frozen=True, kw_only=True)
class WrittenInstructions:
    """
    How a task is carried out, step by step, as a model wrote it, with where it comes
    from.

    .. note:: The steps are the model's own knowledge of the task in no home in
        particular, and stay a hypothesis.
    """

    task: str
    """
    The task, in the words the model was given.
    """

    steps: list[InstructionStep]
    """
    The steps, in the order they are carried out.
    """

    assumptions: list[str]
    """
    What the model took for granted that the task did not say.
    """

    result: str
    """
    What is true once every step is done, as someone looking at it would check.
    """

    client_identity: str
    """
    The model that wrote the instructions.
    """

    repairs: int
    """
    How many refused statements were sent back before this one was accepted.
    """

    grade: EvidenceGrade = EvidenceGrade.GENERATED
    """
    How the instructions are backed.
    """

    record_id: str = field(default_factory=lambda: uuid4().hex)
    """
    The identifier the instructions are kept and found by.
    """

    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """
    When the instructions were accepted, as an ISO 8601 timestamp.
    """

    @classmethod
    def from_statement(
        cls,
        *,
        task: str,
        stated: Mapping[str, Any],
        client_identity: str,
        repairs: int,
    ) -> WrittenInstructions:
        """
        :param task: The task the instructions are for.
        :param stated: The instructions as the model stated them.
        :param client_identity: The model that stated them.
        :param repairs: How many refused statements came before this one.
        :return: The instructions.
        """
        return cls(
            task=task,
            steps=[
                InstructionStep.from_statement(stated=step)
                for step in stated[InstructionKey.STEPS]
            ],
            assumptions=list(stated[InstructionKey.ASSUMPTIONS]),
            result=stated[InstructionKey.RESULT],
            client_identity=client_identity,
            repairs=repairs,
        )

    def to_statement(self) -> dict[str, Any]:
        """
        :return: The instructions as a model states them and is told them, as JSON
            data: the steps, what was taken for granted and the result.
        """
        return {
            InstructionKey.STEPS: [step.to_statement() for step in self.steps],
            InstructionKey.ASSUMPTIONS: list(self.assumptions),
            InstructionKey.RESULT: self.result,
        }


# %% the writer
@dataclass(kw_only=True)
class InstructionWriter:
    """
    Has a language model write step-by-step instructions for a task it is given in
    words, knowing nothing of the home the task is carried out in.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    max_repairs: int = 2
    """
    How often a refused statement is sent back before the writer gives up.
    """

    def write(self, *, task: str) -> WrittenInstructions:
        """
        :param task: The task, in words.
        :return: The instructions as the model wrote them.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed.
        """
        conversation = Conversation(system_prompt=self.system_prompt().render())
        conversation.messages.append(
            UserMessage(
                text=PromptBlock(
                    section=InstructionPromptSection.TASK, body=task
                ).render()
            )
        )
        # The tool's schema is all a statement is judged by.
        accepted = StatementDialogue(
            client=self.client,
            statement_tool=GiveAnswer(
                definition_file=InstructionWriterFile.GIVE_INSTRUCTIONS
            ),
            max_repairs=self.max_repairs,
        ).accepted_statement(conversation=conversation, judge=lambda *, stated: stated)
        return WrittenInstructions.from_statement(
            task=task,
            stated=accepted.value,
            client_identity=self.client.identity,
            repairs=accepted.repairs,
        )

    # %% what the model is told
    def system_prompt(self) -> Prompt:
        """
        :return: The writer's system prompt: the model's role and the rules it writes
            instructions by.
        """
        return Prompt(
            blocks=[
                PromptBlock(
                    section=InstructionPromptSection.ROLE,
                    body=InstructionWriterFile.ROLE.read_text().strip(),
                ),
                PromptBlock(
                    section=InstructionPromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    @staticmethod
    def rules() -> list[PromptRule]:
        """
        :return: The rules the model writes instructions by, in the order of their
            names, each naming the keys of the statement as the model states them.
        """
        stored = json.loads(InstructionWriterFile.RULES.read_text())
        keys = {key.name: key.value for key in InstructionKey}
        return [
            PromptRule(name=name, text=stored[name].format_map(keys))
            for name in InstructionRuleName
        ]
