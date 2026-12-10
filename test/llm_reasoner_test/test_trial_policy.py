"""
The policy the agents that ask for trials and run them keep: its rules, stated once, and
the agents whose models are told it.
"""

from __future__ import annotations

from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.trial_policy import (
    TrialPolicy,
    TrialPolicyFile,
    TrialPolicyRuleName,
    TrialPolicySection,
)

from .orchestrator_mimics import SubAgentOverGivenBodies
from .prompt_sections import RenderedPrompt
from .scripted_client import ScriptedToolClient


# %% the rules of the policy
def test_the_policy_states_each_of_its_rules_once_in_their_order() -> None:
    policy = TrialPolicy.from_file(path=TrialPolicyFile.RULES)
    assert [rule.name for rule in policy.rules] == list(TrialPolicyRuleName)


def test_no_rule_of_the_policy_states_a_number() -> None:
    policy = TrialPolicy.from_file(path=TrialPolicyFile.RULES)
    assert not any(
        character.isdigit() for rule in policy.rules for character in rule.text
    )


def test_the_policy_is_told_as_one_section_holding_its_rules() -> None:
    policy = TrialPolicy.from_file(path=TrialPolicyFile.RULES)
    block = policy.prompt_block()
    assert block.section is TrialPolicySection.TRIAL_POLICY
    assert block.body.splitlines() == [rule.render() for rule in policy.rules]


# %% the agents told the policy
def test_the_orchestrator_is_told_the_policy_after_its_role_and_rules() -> None:
    orchestrator = Orchestrator(
        subagents=[SubAgentOverGivenBodies(bodies=[])], client=ScriptedToolClient()
    )
    prompt = RenderedPrompt(text=orchestrator.conversation.system_prompt)
    assert prompt.bodies(section=TrialPolicySection.TRIAL_POLICY) == [
        orchestrator.trial_policy.prompt_block().body
    ]


def test_an_agent_that_asks_for_no_trials_is_not_told_the_policy() -> None:
    subagent = SubAgentOverGivenBodies(bodies=[])
    prompt = RenderedPrompt(text=subagent.conversation.system_prompt)
    assert prompt.bodies(section=TrialPolicySection.TRIAL_POLICY) == []
