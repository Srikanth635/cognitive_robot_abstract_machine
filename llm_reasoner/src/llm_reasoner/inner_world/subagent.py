"""
The inner world's sub-agent: an agent of its own that an orchestrator asks, in words,
how actions of the robot would go if it carried them out now, and that answers by trying
plans in hypothetical worlds.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from coraplex.robot_plans.actions.base import Action
from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_compute_resources.memory import DeviceMemory, HostMemory
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from typing_extensions import Any

from llm_reasoner.agent import AgentAnswer
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.phase_reading import ProfiledPhaseReader
from llm_reasoner.inner_world.plan_batches import PlanBatch
from llm_reasoner.inner_world.plan_reading import PlanReader
from llm_reasoner.inner_world.settling import SettlingCheck
from llm_reasoner.inner_world.trial_simulation import TrialSimulation
from llm_reasoner.inner_world.tools import (
    DescribeActions,
    InnerWorldToolFile,
    TryPlans,
)
from llm_reasoner.neems.code_versions import CodeVersion
from llm_reasoner.neems.query_neems import QueryNeem
from llm_reasoner.neems.store import NeemStore
from llm_reasoner.prompt_structure import PromptRule
from llm_reasoner.subagents import SubAgent, SubAgentName
from llm_reasoner.tools import Tool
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
    The tool the sub-agent is asked by: what it answers and what it does not.
    """


class InnerWorldRuleName(StrEnum):
    """
    The rules the sub-agent's model answers by beyond those of every agent.
    """

    SCOPE = "scope"
    """
    What the sub-agent answers and what it leaves to others.
    """

    PLANS = "plans"
    """
    What every plan tried rests on.
    """

    DIAGNOSIS = "diagnosis"
    """
    How a failed plan leads to the next.
    """

    VALUES = "values"
    """
    What an answer gives as its values.
    """


# %% the sub-agent
@dataclass(kw_only=True)
class InnerWorldSubAgent(SubAgent):
    """
    Answers how actions of the robot would go if it carried them out now, by trying
    plans in hypothetical worlds of the believed world. Every question is a query of
    its own, with rounds of its own, and leaves a NEEM of the plans tried for it.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now, whose individuals the plans name.
    """

    robot: AbstractRobot
    """
    The robot performing the plans, of the believed world.
    """

    mirror: PhysicsMirror
    """
    The mirror of the believed world the hypothetical worlds are taken from.
    """

    action_kinds: list[type[Action]]
    """
    The kinds of action a plan may use.
    """

    phase_reader: ProfiledPhaseReader
    """
    Reads the phases of the actions whose kind of action has phases.
    """

    max_rounds: int = 3
    """
    How many rounds of trials a question may use.
    """

    max_plans_per_round: int = 4
    """
    How many plans a round may try.
    """

    memory: DeviceMemory = field(default_factory=HostMemory)
    """
    The memory the workers forked from this process share, when no
    :attr:`trial_simulation` is given.
    """

    trial_simulation: TrialSimulation | None = None
    """
    Where the plans are tried; ``None`` to try them in MuJoCo, in workers forked from
    this process taking hypothetical worlds from :attr:`mirror`.
    """

    settling_check: SettlingCheck = field(default_factory=SettlingCheck)
    """
    How what moves in the mirror while nothing is commanded is found when a question is
    asked.
    """

    neem_store: NeemStore | None = field(default_factory=NeemStore.from_environment)
    """
    The database the NEEM of every question is recorded in; ``None`` to keep them in
    the conversation alone.
    """

    role: str = field(init=False)
    """
    What the sub-agent is, as :attr:`InnerWorldSubAgentFile.ROLE` states it.
    """

    tools: list[Tool] = field(init=False)
    """
    The tools describing the actions and trying plans.
    """

    plan_trials: TryPlans = field(init=False)
    """
    The tool trying plans, which keeps the NEEMs of the plans of a question.
    """

    query_neems: list[QueryNeem] = field(default_factory=list, init=False)
    """
    The NEEMs of the questions answered in the conversation, in order.
    """

    def __post_init__(self) -> None:
        """
        Takes the sub-agent's role, where it tries plans and its tools, then starts its
        first conversation.
        """
        self.role = InnerWorldSubAgentFile.ROLE.read_text().strip()
        plan_reader = PlanReader(
            action_kinds=self.action_kinds, belief_state=self.belief_state
        )
        if self.trial_simulation is None:
            self.trial_simulation = PlanBatch(
                mirror=self.mirror,
                max_workers=self.max_plans_per_round,
                memory=self.memory,
            )
        self.plan_trials = TryPlans(
            plan_reader=plan_reader,
            trial_simulation=self.trial_simulation,
            robot=self.robot,
            phase_reader=self.phase_reader,
            max_rounds=self.max_rounds,
            max_plans_per_round=self.max_plans_per_round,
        )
        self.tools = [DescribeActions(plan_reader=plan_reader), self.plan_trials]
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

    def answers_about(self, *, individual: Any) -> bool:
        return False

    def start_conversation(self) -> None:
        """
        Beyond :meth:`llm_reasoner.agent.Agent.start_conversation`, forgets the NEEMs
        of the questions answered in the conversation before.
        """
        super().start_conversation()
        self.query_neems = []

    def carried_knowledge(self) -> list[Any]:
        """
        Unlike :meth:`llm_reasoner.subagents.SubAgent.carried_knowledge`, gives the
        NEEMs of the questions answered in the conversation.
        """
        return list(self.query_neems)

    def ask(self, *, question: str) -> AgentAnswer:
        """
        Beyond :meth:`llm_reasoner.agent.Agent.ask`, answers the question as a query of
        its own, reports what moves in the mirror with nothing commanded, and keeps its
        NEEM once it is answered, recording it in :attr:`neem_store` when one is given.
        """
        started_at = datetime.now()
        settling_report = self.settling_check.report_uncommanded_motion(
            mirror=self.mirror
        )
        self.plan_trials.take_trials()
        answer = super().ask(question=question)
        query_neem = QueryNeem(
            started_at=started_at,
            ended_at=datetime.now(),
            host_name=socket.gethostname(),
            code_version=CodeVersion.from_checkout(),
            mirror_physics_settings=self.mirror.physics_settings,
            trial_physics_settings=self.trial_simulation.physics_settings,
            settling_report=settling_report,
            believed_world=self.belief_state.world,
            trials=self.plan_trials.take_trials(),
        )
        self.query_neems.append(query_neem)
        if self.neem_store is not None:
            self.neem_store.record(neem=query_neem)
        return answer

    def rules(self) -> list[PromptRule]:
        """
        Adds to :meth:`Agent.rules` what the inner world answers and what it leaves to
        others, what a plan rests on, how a failure leads to the next round, and what
        the answer gives as its values.
        """
        describe_actions = InnerWorldToolFile.DESCRIBE_ACTIONS.stem
        try_plans = InnerWorldToolFile.TRY_PLANS.stem
        return [
            *super().rules(),
            PromptRule(
                name=InnerWorldRuleName.SCOPE,
                text="you answer only how actions would go if the robot carried them "
                "out now; which things exist, what holds now and what is usual are "
                "not yours to answer, so use the handles and facts the question gives "
                "and list what it lacks as unknown.",
            ),
            PromptRule(
                name=InnerWorldRuleName.PLANS,
                text=f"call {describe_actions} before your first plan; give every plan "
                "a reason naming the fact of the question or the evidence of an "
                "earlier round its values rest on, and never try values only to cover "
                "a range.",
            ),
            PromptRule(
                name=InnerWorldRuleName.DIAGNOSIS,
                text="after a plan failed, say from its evidence why it failed before "
                "the next round, and change only the values the evidence points at.",
            ),
            PromptRule(
                name=InnerWorldRuleName.VALUES,
                text="answer with the values of a plan that succeeded, each a finding "
                f"citing the {try_plans} call that tried it; when none succeeded, say "
                "so, say why the last plans failed, and list the values asked for as "
                "unknown.",
            ),
        ]
