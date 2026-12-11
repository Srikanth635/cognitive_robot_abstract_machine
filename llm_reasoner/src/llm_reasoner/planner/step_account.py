"""
Having a language model say how the steps of an activity relate to the instructions
written for it: which steps carry an instruction out, which instruction is dropped and
why, and why a step is there that no instruction asks for.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from functools import partial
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
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.instructions import WrittenInstructions
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule
from llm_reasoner.rejection import Rejection


# %% names
class StepAccountFile(PathEnumeration):
    """
    The files holding what the writer's model is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "step_account_role.md"
    """
    What the model is, what it is given and what the account is for.
    """

    GIVE_ACCOUNT = Path(__file__).parent / "tool_definitions" / "give_step_account.json"
    """
    The tool the model states the account by.
    """


class AccountKey(StrEnum):
    """
    The keys of the account a model states and of what it is told.
    """

    CARRIED_OUT = "carried_out"
    """
    The instructions that steps carry out.
    """

    DROPPED = "dropped"
    """
    The instructions no step carries out.
    """

    ADDED = "added"
    """
    The steps that carry no instruction out.
    """

    INSTRUCTION = "instruction"
    """
    The number of an instruction, counted from one.
    """

    STEPS = "steps"
    """
    The names of the steps carrying an instruction out.
    """

    STEP = "step"
    """
    The name of a step.
    """

    REASON = "reason"
    """
    Why an instruction is dropped or a step is there.
    """

    SAYS = "says"
    """
    What an instruction or a step says is done.
    """

    ACTION_KIND = "action_kind"
    """
    The kind of action a step carries out.
    """


class AccountPromptSection(StrEnum):
    """
    The sections of what the writer tells its model.
    """

    ROLE = "role"
    """
    What the model is and what it states.
    """

    RULES = "rules"
    """
    How the model states the account.
    """

    INSTRUCTIONS = "instructions"
    """
    The instructions, numbered.
    """

    STEPS = "steps"
    """
    The steps, by name.
    """


class AccountRuleName(StrEnum):
    """
    The rules the writer's model states the account by.
    """

    STATEMENT = "statement"
    """
    How the account is given.
    """

    INSTRUCTIONS = "instructions"
    """
    Where every instruction goes.
    """

    STEPS = "steps"
    """
    Where every step goes.
    """

    REASONS = "reasons"
    """
    How a reason is worded.
    """

    REPAIR = "repair"
    """
    What to do with a refusal.
    """


# %% what an account holds
@dataclass(frozen=True, kw_only=True)
class CarriedOutInstruction:
    """
    An instruction with the steps that carry it out.
    """

    instruction_number: int
    """
    The number of the instruction, counted from one.
    """

    step_names: list[str]
    """
    The names of the steps carrying it out.
    """

    @classmethod
    def from_statement(cls, *, stated: Mapping[str, Any]) -> CarriedOutInstruction:
        """
        :param stated: The entry as a model states it.
        :return: The instruction with its steps.
        """
        return cls(
            instruction_number=stated[AccountKey.INSTRUCTION],
            step_names=list(stated[AccountKey.STEPS]),
        )


@dataclass(frozen=True, kw_only=True)
class DroppedInstruction:
    """
    An instruction no step carries out.
    """

    instruction_number: int
    """
    The number of the instruction, counted from one.
    """

    reason: str
    """
    Why no step carries it out.
    """

    @classmethod
    def from_statement(cls, *, stated: Mapping[str, Any]) -> DroppedInstruction:
        """
        :param stated: The entry as a model states it.
        :return: The dropped instruction with why.
        """
        return cls(
            instruction_number=stated[AccountKey.INSTRUCTION],
            reason=stated[AccountKey.REASON],
        )


@dataclass(frozen=True, kw_only=True)
class AddedStep:
    """
    A step that carries no instruction out.
    """

    step_name: str
    """
    The name of the step.
    """

    reason: str
    """
    Why the step is there.
    """

    @classmethod
    def from_statement(cls, *, stated: Mapping[str, Any]) -> AddedStep:
        """
        :param stated: The entry as a model states it.
        :return: The added step with why.
        """
        return cls(step_name=stated[AccountKey.STEP], reason=stated[AccountKey.REASON])


@dataclass(frozen=True, kw_only=True)
class StatedAccount:
    """
    How the steps of an activity relate to the instructions written for it, as a model
    stated it.
    """

    carried_out: list[CarriedOutInstruction]
    """
    The instructions that steps carry out.
    """

    dropped: list[DroppedInstruction]
    """
    The instructions no step carries out, each with why.
    """

    added: list[AddedStep]
    """
    The steps that carry no instruction out, each with why.
    """

    @classmethod
    def from_statement(cls, *, stated: Mapping[str, Any]) -> StatedAccount:
        """
        :param stated: An account as a model states it, of the shape of its tool.
        :return: The account.
        """
        return cls(
            carried_out=[
                CarriedOutInstruction.from_statement(stated=entry)
                for entry in stated[AccountKey.CARRIED_OUT]
            ],
            dropped=[
                DroppedInstruction.from_statement(stated=entry)
                for entry in stated[AccountKey.DROPPED]
            ],
            added=[
                AddedStep.from_statement(stated=entry)
                for entry in stated[AccountKey.ADDED]
            ],
        )


@dataclass(frozen=True, kw_only=True)
class StepAccount(StatedAccount):
    """
    An accepted account, with where it comes from.
    """

    task: str
    """
    The task the instructions were written for.
    """

    client_identity: str
    """
    The model that stated the account.
    """

    repairs: int
    """
    How many refused statements were sent back before this one was accepted.
    """

    grade: EvidenceGrade = EvidenceGrade.GENERATED
    """
    How the account is backed.
    """

    record_id: str = field(default_factory=lambda: uuid4().hex)
    """
    The identifier the account is kept and found by.
    """

    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """
    When the account was accepted, as an ISO 8601 timestamp.
    """

    @classmethod
    def from_stated(
        cls, *, stated: StatedAccount, task: str, client_identity: str, repairs: int
    ) -> StepAccount:
        """
        :param stated: The account as the model stated it.
        :param task: The task the instructions were written for.
        :param client_identity: The model that stated it.
        :param repairs: How many refused statements came before it.
        :return: The account with where it comes from.
        """
        return cls(
            carried_out=stated.carried_out,
            dropped=stated.dropped,
            added=stated.added,
            task=task,
            client_identity=client_identity,
            repairs=repairs,
        )


# %% refused accounts
@dataclass(frozen=True, kw_only=True)
class AccountDoesNotCover(Rejection):
    """
    An account leaves an instruction or a step out, names one twice, or names one that
    does not exist.
    """

    problems: list[str]
    """
    Everything wrong with the account.
    """


# %% the writer
@dataclass(kw_only=True)
class StepAccountWriter:
    """
    Has a language model say how the steps of an activity relate to the instructions
    written for it.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    max_repairs: int = 2
    """
    How often a refused statement is sent back before the writer gives up.
    """

    def write(
        self, *, instructions: WrittenInstructions, stereotype: ActivityStereotype
    ) -> StepAccount:
        """
        :param instructions: The instructions written for an activity.
        :param stereotype: The description of the activity with its steps.
        :return: The account as the model stated it, placing every instruction and
            every step exactly once.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed.
        """
        step_names = [
            stereotype.identifier(fragment=step)
            for step in stereotype.description.has_step
        ]
        conversation = Conversation(system_prompt=self.system_prompt().render())
        conversation.messages.append(
            UserMessage(
                text=self.request(
                    instructions=instructions, stereotype=stereotype
                ).render()
            )
        )
        accepted = StatementDialogue(
            client=self.client,
            statement_tool=GiveAnswer(definition_file=StepAccountFile.GIVE_ACCOUNT),
            max_repairs=self.max_repairs,
        ).accepted_statement(
            conversation=conversation,
            judge=partial(
                self._account_judged,
                instruction_count=len(instructions.steps),
                step_names=step_names,
            ),
        )
        return StepAccount.from_stated(
            stated=accepted.value,
            task=instructions.task,
            client_identity=self.client.identity,
            repairs=accepted.repairs,
        )

    def _account_judged(
        self,
        *,
        instruction_count: int,
        step_names: list[str],
        stated: Mapping[str, Any],
    ) -> StatedAccount | AccountDoesNotCover:
        """
        :param instruction_count: How many instructions there are.
        :param step_names: The names of the steps of the activity.
        :param stated: An account as the model gave it, of the shape of the tool.
        :return: The account, or what it does not cover.
        """
        account = StatedAccount.from_statement(stated=stated)
        problems = self._problems(
            account=account, instruction_count=instruction_count, step_names=step_names
        )
        if problems:
            return AccountDoesNotCover(problems=problems)
        return account

    @staticmethod
    def _problems(
        *, account: StatedAccount, instruction_count: int, step_names: list[str]
    ) -> list[str]:
        """
        :return: Every instruction placed not exactly once, every step named that does
            not exist, and every step placed nowhere, in words.
        """
        placed = [
            *(carried.instruction_number for carried in account.carried_out),
            *(dropped.instruction_number for dropped in account.dropped),
        ]
        carrying = [
            name for carried in account.carried_out for name in carried.step_names
        ]
        named = [*carrying, *(added.step_name for added in account.added)]
        return [
            *(
                f"instruction {number} is placed {placed.count(number)} times; place "
                "it exactly once, as carried out or as dropped"
                for number in range(1, instruction_count + 1)
                if placed.count(number) != 1
            ),
            *(
                f"there is no instruction {number}; the instructions are numbered 1 "
                f"to {instruction_count}"
                for number in sorted(set(placed))
                if not 1 <= number <= instruction_count
            ),
            *(
                f"there is no step named '{name}'; the steps are "
                + ", ".join(step_names)
                for name in sorted(set(named))
                if name not in step_names
            ),
            *(
                f"the step '{name}' is placed nowhere; name it under an instruction "
                "it carries out, or list it as added with why it is there"
                for name in step_names
                if name not in named
            ),
        ]

    # %% what the model is told
    def system_prompt(self) -> Prompt:
        """
        :return: The writer's system prompt: the model's role and the rules it states
            the account by.
        """
        return Prompt(
            blocks=[
                PromptBlock(
                    section=AccountPromptSection.ROLE,
                    body=StepAccountFile.ROLE.read_text().strip(),
                ),
                PromptBlock(
                    section=AccountPromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    @staticmethod
    def rules() -> list[PromptRule]:
        """
        :return: The rules the model states the account by, in the order they are
            stated.
        """
        return [
            PromptRule(
                name=AccountRuleName.STATEMENT,
                text="give the account by calling the tool you are offered, once; "
                "never write it as plain text.",
            ),
            PromptRule(
                name=AccountRuleName.INSTRUCTIONS,
                text="place every instruction exactly once: under "
                f'"{AccountKey.CARRIED_OUT}" with the steps that bring about what it '
                f'asks for, or under "{AccountKey.DROPPED}" when no step does.',
            ),
            PromptRule(
                name=AccountRuleName.STEPS,
                text="name every step at least once: under each instruction it "
                f'carries out, or under "{AccountKey.ADDED}" when no instruction '
                "asks for it; name a step exactly as it is listed.",
            ),
            PromptRule(
                name=AccountRuleName.REASONS,
                text="give a reason in one sentence that says what about this home "
                "or about the robot makes the difference.",
            ),
            PromptRule(
                name=AccountRuleName.REPAIR,
                text="a refusal says what was wrong; correct that and state the "
                "account again, whole.",
            ),
        ]

    @staticmethod
    def request(
        *, instructions: WrittenInstructions, stereotype: ActivityStereotype
    ) -> Prompt:
        """
        :return: What the model is asked: the instructions, numbered, and the steps of
            the activity, by name.
        """
        return Prompt(
            blocks=[
                PromptBlock(
                    section=AccountPromptSection.INSTRUCTIONS,
                    body="\n".join(
                        json.dumps(
                            {
                                AccountKey.INSTRUCTION: number,
                                AccountKey.SAYS: step.instruction,
                            }
                        )
                        for number, step in enumerate(instructions.steps, start=1)
                    ),
                ),
                PromptBlock(
                    section=AccountPromptSection.STEPS,
                    body="\n".join(
                        json.dumps(
                            {
                                AccountKey.STEP: stereotype.identifier(fragment=step),
                                AccountKey.SAYS: step.label,
                                AccountKey.ACTION_KIND: (
                                    None
                                    if step.has_action_kind is None
                                    else step.has_action_kind.name
                                ),
                            }
                        )
                        for step in stereotype.description.has_step
                    ),
                ),
            ]
        )
