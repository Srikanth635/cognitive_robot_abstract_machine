"""
The writer of step-by-step instructions for a task, asked with a scripted model.
"""

from __future__ import annotations

import json

import pytest
from typing_extensions import Any

from llm_reasoner.clients.conversation import ModelTurn, ToolResults, UserMessage
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.planner.instructions import (
    InstructionKey,
    InstructionPromptSection,
    InstructionRuleName,
    InstructionStep,
    InstructionWriter,
    InstructionWriterFile,
    WrittenInstructions,
)
from llm_reasoner.prompt_structure import PromptBlock
from llm_reasoner.tools import ToolDefinition, ToolRequest

from ..scripted_client import ScriptedToolClient


# %% what a scripted model states
@pytest.fixture
def task() -> str:
    """
    :return: A task as its writer is given it.
    """
    return "set a table for two"


@pytest.fixture
def stated() -> dict[str, Any]:
    """
    :return: Instructions as a model states them.
    """
    return {
        InstructionKey.STEPS: [
            {
                InstructionKey.INSTRUCTION: "Put a plate in front of each seat.",
                InstructionKey.DETAIL: "Leave a thumb's width to the table's edge.",
            },
            {
                InstructionKey.INSTRUCTION: "Put a cup above each plate.",
                InstructionKey.DETAIL: "",
            },
        ],
        InstructionKey.ASSUMPTIONS: ["The meal is an everyday one."],
        InstructionKey.RESULT: "Each of the two seats has a plate with a cup above it.",
    }


def statement_tool_name() -> str:
    """
    :return: The name of the tool a model states instructions by.
    """
    return ToolDefinition.from_file(path=InstructionWriterFile.GIVE_INSTRUCTIONS).name


def stating(*, arguments: dict[str, Any]) -> ModelTurn:
    """
    :return: A turn in which a model states the arguments as instructions.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="call_1", tool_name=statement_tool_name(), arguments=arguments
            )
        ]
    )


# %% what is written
def test_the_steps_are_written_in_the_order_the_model_states_them(
    task: str, stated: dict[str, Any]
) -> None:
    writer = InstructionWriter(
        client=ScriptedToolClient(turns=[stating(arguments=stated)])
    )

    written = writer.write(task=task)

    assert written.steps == [
        InstructionStep(
            instruction=step[InstructionKey.INSTRUCTION],
            detail=step[InstructionKey.DETAIL],
        )
        for step in stated[InstructionKey.STEPS]
    ]


def test_the_task_the_result_and_what_was_taken_for_granted_are_written(
    task: str, stated: dict[str, Any]
) -> None:
    writer = InstructionWriter(
        client=ScriptedToolClient(turns=[stating(arguments=stated)])
    )

    written = writer.write(task=task)

    assert (written.task, written.result, written.assumptions) == (
        task,
        stated[InstructionKey.RESULT],
        stated[InstructionKey.ASSUMPTIONS],
    )


def test_written_instructions_say_which_model_generated_them(
    task: str, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=stated)])

    written = InstructionWriter(client=client).write(task=task)

    assert (written.client_identity, written.grade, written.repairs) == (
        client.identity,
        EvidenceGrade.GENERATED,
        0,
    )


def test_written_instructions_are_told_to_a_model_as_they_were_stated(
    task: str, stated: dict[str, Any]
) -> None:
    writer = InstructionWriter(
        client=ScriptedToolClient(turns=[stating(arguments=stated)])
    )

    assert writer.write(task=task).to_statement() == stated


def test_instructions_are_read_from_what_a_model_states(
    task: str, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient()

    read = WrittenInstructions.from_statement(
        task=task, stated=stated, client_identity=client.identity, repairs=1
    )

    assert (read.to_statement(), read.client_identity, read.repairs) == (
        stated,
        client.identity,
        1,
    )


# %% what the model is told
def test_the_model_is_told_the_task_and_nothing_else(
    task: str, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=stated)])

    InstructionWriter(client=client).write(task=task)

    assert client.messages_seen[0] == [
        UserMessage(
            text=PromptBlock(section=InstructionPromptSection.TASK, body=task).render()
        )
    ]


def test_the_model_is_offered_only_the_tool_it_states_instructions_by(
    task: str, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=stated)])

    InstructionWriter(client=client).write(task=task)

    assert [tool.name for tool in client.tools_offered[0]] == [statement_tool_name()]


def test_the_system_prompt_holds_the_role_and_then_the_rules() -> None:
    prompt = InstructionWriter(client=ScriptedToolClient()).system_prompt()

    assert [block.section for block in prompt.blocks] == [
        InstructionPromptSection.ROLE,
        InstructionPromptSection.RULES,
    ]
    assert prompt.blocks[0].body == InstructionWriterFile.ROLE.read_text().strip()


def test_every_rule_is_stated_once_in_the_order_of_its_names() -> None:
    assert [rule.name for rule in InstructionWriter.rules()] == list(
        InstructionRuleName
    )


def test_the_rules_file_holds_a_text_for_every_rule_and_nothing_else() -> None:
    assert set(json.loads(InstructionWriterFile.RULES.read_text())) == set(
        InstructionRuleName
    )


def test_the_rules_name_every_key_the_model_states() -> None:
    rules = "\n".join(rule.text for rule in InstructionWriter.rules())

    assert [key for key in InstructionKey if f'"{key}"' not in rules] == []


# %% refused statements
def test_instructions_without_a_step_are_sent_back(
    task: str, stated: dict[str, Any]
) -> None:
    without_steps = {**stated, InstructionKey.STEPS: []}
    client = ScriptedToolClient(
        turns=[stating(arguments=without_steps), stating(arguments=stated)]
    )

    written = InstructionWriter(client=client).write(task=task)

    (told,) = [
        message
        for message in client.messages_seen[1]
        if isinstance(message, ToolResults)
    ]
    assert [call.outcome.is_error for call in told.calls] == [True]
    assert written.repairs == 1


def test_a_turn_that_only_writes_text_is_sent_back(
    task: str, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(
        turns=[ModelTurn(text="First, the plates."), stating(arguments=stated)]
    )

    written = InstructionWriter(client=client).write(task=task)

    assert written.repairs == 1


def test_the_writer_gives_up_after_the_repairs_allowed(
    task: str, stated: dict[str, Any]
) -> None:
    without_steps = {**stated, InstructionKey.STEPS: []}
    writer = InstructionWriter(
        client=ScriptedToolClient(
            turns=[stating(arguments=without_steps), stating(arguments=without_steps)]
        ),
        max_repairs=1,
    )

    with pytest.raises(AnswerRepairsExhausted):
        writer.write(task=task)
