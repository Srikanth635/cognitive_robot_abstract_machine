"""
The account of how the steps of an activity relate to the instructions written for it,
given by a scripted model.
"""

from __future__ import annotations

import json

import pytest
from typing_extensions import Any

from llm_reasoner.clients.conversation import ModelTurn, UserMessage
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.planner.step_account import (
    AccountKey,
    AccountPromptSection,
    AddedStep,
    CarriedOutInstruction,
    DroppedInstruction,
    StatedAccount,
    StepAccount,
    StepAccountFile,
    StepAccountWriter,
)
from llm_reasoner.prompt_structure import PromptBlock
from llm_reasoner.tools import ToolDefinition, ToolRequest

from ..scripted_client import ScriptedToolClient
from .stated_home import HomeOfStatedFacts
from .table_for_two import (
    HeldKind,
    NeededThing,
    instructions,
    step_name,
    steps_statement,
)
from .written_activity import table_for_two_in_home, writer_stating


# %% fixtures
@pytest.fixture(scope="module")
def with_steps() -> ActivityStereotype:
    """
    :return: Setting a table for two in one home with the steps bringing a plate and
        then a fork.
    """
    profiles = ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    in_home = table_for_two_in_home(profiles=profiles)
    home = HomeOfStatedFacts(
        things_by_kind={
            HeldKind.PLATE: ["plate_a", "plate_b"],
            HeldKind.FORK: ["fork_a", "fork_b"],
            HeldKind.SEAT: ["seat_a", "seat_b"],
            HeldKind.TABLE: ["table"],
        }
    )
    writer_stating(statement=steps_statement(), profiles=profiles).write_steps(
        stereotype=in_home,
        instructions=instructions(),
        goal_check=GoalChecker(home=home).check(stereotype=in_home),
    )
    return in_home


@pytest.fixture
def stated() -> dict[str, Any]:
    """
    :return: An account as a model states it: the plates and the forks are brought by
        their steps, and the spoons are dropped.
    """
    return {
        AccountKey.CARRIED_OUT: [
            {
                AccountKey.INSTRUCTION: 1,
                AccountKey.STEPS: [step_name(key=NeededThing.PLATE)],
            },
            {
                AccountKey.INSTRUCTION: 2,
                AccountKey.STEPS: [step_name(key=NeededThing.FORK)],
            },
        ],
        AccountKey.DROPPED: [
            {
                AccountKey.INSTRUCTION: 3,
                AccountKey.REASON: "The home leaves the spoon out.",
            }
        ],
        AccountKey.ADDED: [],
    }


def stating(*, arguments: dict[str, Any]) -> ModelTurn:
    """
    :return: A turn in which a model states the arguments as an account.
    """
    tool = ToolDefinition.from_file(path=StepAccountFile.GIVE_ACCOUNT).name
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call_1", tool_name=tool, arguments=arguments)
        ]
    )


# %% what is written
def test_the_account_says_which_steps_carry_an_instruction_out_and_which_is_dropped(
    with_steps: ActivityStereotype, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=stated)])

    account = StepAccountWriter(client=client).write(
        instructions=instructions(), stereotype=with_steps
    )

    assert account.carried_out == [
        CarriedOutInstruction(
            instruction_number=1, step_names=[step_name(key=NeededThing.PLATE)]
        ),
        CarriedOutInstruction(
            instruction_number=2, step_names=[step_name(key=NeededThing.FORK)]
        ),
    ]
    assert account.dropped == [
        DroppedInstruction(
            instruction_number=3,
            reason=stated[AccountKey.DROPPED][0][AccountKey.REASON],
        )
    ]
    assert (account.added, account.task, account.client_identity, account.repairs) == (
        [],
        instructions().task,
        client.identity,
        0,
    )


def test_an_accepted_account_keeps_what_was_stated_with_where_it_comes_from(
    stated: dict[str, Any],
) -> None:
    client = ScriptedToolClient()
    read = StatedAccount.from_statement(stated=stated)

    account = StepAccount.from_stated(
        stated=read,
        task=instructions().task,
        client_identity=client.identity,
        repairs=1,
    )

    assert (account.carried_out, account.dropped, account.added) == (
        read.carried_out,
        read.dropped,
        read.added,
    )
    assert (account.task, account.client_identity, account.repairs) == (
        instructions().task,
        client.identity,
        1,
    )


def test_a_step_no_instruction_asks_for_is_accounted_for_with_its_reason(
    with_steps: ActivityStereotype, stated: dict[str, Any]
) -> None:
    stated[AccountKey.CARRIED_OUT].pop()
    stated[AccountKey.DROPPED].append(
        {AccountKey.INSTRUCTION: 2, AccountKey.REASON: "The forks are laid later."}
    )
    stated[AccountKey.ADDED] = [
        {
            AccountKey.STEP: step_name(key=NeededThing.FORK),
            AccountKey.REASON: "A fork belongs to every place.",
        }
    ]

    account = StepAccountWriter(
        client=ScriptedToolClient(turns=[stating(arguments=stated)])
    ).write(instructions=instructions(), stereotype=with_steps)

    assert account.added == [
        AddedStep(
            step_name=step_name(key=NeededThing.FORK),
            reason="A fork belongs to every place.",
        )
    ]


# %% what the model is told
def test_the_model_is_told_the_numbered_instructions_and_then_the_steps(
    with_steps: ActivityStereotype, stated: dict[str, Any]
) -> None:
    client = ScriptedToolClient(turns=[stating(arguments=stated)])
    written = instructions()

    StepAccountWriter(client=client).write(instructions=written, stereotype=with_steps)

    (asked,) = client.messages_seen[0]
    assert isinstance(asked, UserMessage)
    assert asked.text.startswith(
        PromptBlock(
            section=AccountPromptSection.INSTRUCTIONS,
            body="\n".join(
                json.dumps(
                    {
                        AccountKey.INSTRUCTION: number,
                        AccountKey.SAYS: step.instruction,
                    }
                )
                for number, step in enumerate(written.steps, start=1)
            ),
        ).render()
    )
    assert all(
        step_name(key=key) in asked.text
        for key in (NeededThing.PLATE, NeededThing.FORK)
    )


# %% what is refused
def changed(*, stated: dict[str, Any], change: str) -> dict[str, Any]:
    """
    :return: The account with one fault put into it.
    """
    faulty = json.loads(json.dumps(stated))
    if change == "an instruction missing":
        faulty[AccountKey.DROPPED].clear()
    if change == "an instruction twice":
        faulty[AccountKey.DROPPED][0][AccountKey.INSTRUCTION] = 1
    if change == "a step that does not exist":
        faulty[AccountKey.CARRIED_OUT][0][AccountKey.STEPS] = ["bring_napkin"]
    if change == "a step not accounted for":
        faulty[AccountKey.CARRIED_OUT][1][AccountKey.STEPS] = [
            step_name(key=NeededThing.PLATE)
        ]
    return faulty


@pytest.mark.parametrize(
    "change",
    [
        "an instruction missing",
        "an instruction twice",
        "a step that does not exist",
        "a step not accounted for",
    ],
)
def test_an_account_that_does_not_cover_instructions_and_steps_is_sent_back(
    with_steps: ActivityStereotype, stated: dict[str, Any], change: str
) -> None:
    client = ScriptedToolClient(
        turns=[
            stating(arguments=changed(stated=stated, change=change)),
            stating(arguments=stated),
        ]
    )

    account = StepAccountWriter(client=client).write(
        instructions=instructions(), stereotype=with_steps
    )

    assert account.repairs == 1


def test_the_writer_gives_up_after_the_repairs_allowed(
    with_steps: ActivityStereotype, stated: dict[str, Any]
) -> None:
    faulty = changed(stated=stated, change="an instruction missing")
    writer = StepAccountWriter(
        client=ScriptedToolClient(
            turns=[stating(arguments=faulty), stating(arguments=faulty)]
        ),
        max_repairs=1,
    )

    with pytest.raises(AnswerRepairsExhausted):
        writer.write(instructions=instructions(), stereotype=with_steps)
