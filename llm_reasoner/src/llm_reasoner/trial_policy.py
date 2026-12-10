"""
The policy kept by every agent that asks for trials of actions or runs them: rules that
hold for any action, stated once and told to each such agent's model.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Self

from llm_reasoner.agent import Agent
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule


# %% names
class TrialPolicyFile(PathEnumeration):
    """
    The files holding the policy.
    """

    RULES = Path(__file__).parent / "prompts" / "trial_policy.json"
    """
    The rules of the policy, each under its name.
    """


class TrialPolicySection(StrEnum):
    """
    The section of a prompt the policy is told in.
    """

    TRIAL_POLICY = "trial_policy"
    """
    The rules kept when trials are asked for and run.
    """


class TrialPolicyRuleName(StrEnum):
    """
    The rules of the policy, each named for what it governs.
    """

    WHAT_IS_FIXED = "what_is_fixed"
    """
    What a request or a question fixes stays fixed, and is named by handle.
    """

    WHAT_A_QUESTION_PASSES_ON = "what_a_question_passes_on"
    """
    A question passes findings on with how they were found, and orders no trials.
    """

    CHEAPEST_ANSWER_FIRST = "cheapest_answer_first"
    """
    What is believed and what can be measured is asked before a trial is spent.
    """

    REASON_OF_A_TRIAL = "reason_of_a_trial"
    """
    A trial rests on an earlier answer and is expected to show something.
    """

    CHANGE_BETWEEN_TRIALS = "change_between_trials"
    """
    A trial changes only what an outcome or a measure pointed to.
    """

    WHEN_TO_STOP = "when_to_stop"
    """
    A question is answered by one trial that does what was asked, unless more is asked.
    """


# %% the policy
@dataclass(frozen=True, kw_only=True)
class TrialPolicy:
    """
    The rules kept when trials of actions are asked for and run, whatever the action.
    """

    rules: list[PromptRule]
    """
    The rules, in the order they are told.
    """

    @classmethod
    def from_json(cls, *, stored: Mapping[str, str]) -> Self:
        """
        :param stored: The text of every rule of the policy, by the rule's name.
        :return: The policy, its rules in the order of :class:`TrialPolicyRuleName`.
        """
        return cls(
            rules=[
                PromptRule(name=name, text=stored[name]) for name in TrialPolicyRuleName
            ]
        )

    @classmethod
    def from_file(cls, *, path: Path) -> Self:
        """
        :param path: A file storing the rules of the policy as JSON.
        :return: The policy.
        """
        return cls.from_json(stored=json.loads(path.read_text()))

    @classmethod
    def from_shipped_file(cls) -> Self:
        """
        :return: The policy as :attr:`TrialPolicyFile.RULES` states it.
        """
        return cls.from_file(path=TrialPolicyFile.RULES)

    def prompt_block(self) -> PromptBlock:
        """
        :return: The policy as one section of a prompt, one rule on each line.
        """
        return PromptBlock(
            section=TrialPolicySection.TRIAL_POLICY,
            body="\n".join(rule.render() for rule in self.rules),
        )


# %% the agents keeping it
@dataclass(kw_only=True)
class KeepsTrialPolicy(Agent):
    """
    An agent whose model asks for trials or runs them, and is told the policy for it.
    """

    trial_policy: TrialPolicy = field(default_factory=TrialPolicy.from_shipped_file)
    """
    The policy the agent's model is told.
    """

    def system_prompt(self) -> Prompt:
        """
        Differs from :meth:`Agent.system_prompt` in telling :attr:`trial_policy` after
        the role and the rules.
        """
        return (
            super()
            .system_prompt()
            .followed_by(blocks=[self.trial_policy.prompt_block()])
        )
