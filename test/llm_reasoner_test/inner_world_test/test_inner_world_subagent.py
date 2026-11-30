"""
Tests of the inner world's sub-agent: the agent it is, the questions in words it answers
by trying plans, the NEEM of every question, and a query resolved through it, the PR2
moving its torso below a slab in its way.
"""

from __future__ import annotations

import pytest
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood.entity_query_language.factories import the
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.physics_settings import (
    Integrator,
    MujocoPhysicsSettings,
)
from llm_reasoner.neems.store import NeemStore
from llm_reasoner.inner_world.phase_reading import ProfiledPhaseReader
from llm_reasoner.inner_world.plan_reading import PlanKey
from llm_reasoner.inner_world.settling import SettlingReport
from llm_reasoner.inner_world.subagent import InnerWorldRuleName, InnerWorldSubAgent
from llm_reasoner.inner_world.tools import InnerWorldInputKey, InnerWorldToolFile
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule
from llm_reasoner.inner_world.trial_worker_pool import TrialWorkerPool
from llm_reasoner.inner_world.trial_workers import WorkerInterpreter
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.subagents import SubAgentInputKey, SubAgentName
from llm_reasoner.tools import ToolRequest

from ..resolver_queries import slot_path
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding
from ..test_orchestrator import giving, slot_finding


# %% the sub-agent over the PR2 below the slab
@pytest.fixture
def subagent(
    pr2_world_copy: World,
    lone_robot: PR2,
    lone_robot_mirror: PhysicsMirror,
    slab_above_the_lone_robot: Body,
    profiled_phase_reader: ProfiledPhaseReader,
) -> InnerWorldSubAgent:
    """
    :return: The inner world of the PR2 below the slab, trying plans that move its
        torso, whose model has no turns yet.
    """
    return InnerWorldSubAgent(
        belief_state=BeliefState(world=pr2_world_copy),
        robot=lone_robot,
        mirror=lone_robot_mirror,
        action_kinds=[MoveTorsoAction],
        phase_reader=profiled_phase_reader,
        memory=BudgetedMemory(
            memory=HostMemory(), budget_bytes=10 * HostMemory().in_use_bytes()
        ),
        client=ScriptedToolClient(),
    )


def trying(*torso_states: TorsoState) -> ModelTurn:
    """
    :return: A turn in which the model tries one plan per torso state, in one round.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="trying",
                tool_name=InnerWorldToolFile.TRY_PLANS.stem,
                arguments={
                    InnerWorldInputKey.PLANS: [
                        {
                            InnerWorldInputKey.REASON: f"move the torso {state.name}",
                            InnerWorldInputKey.ACTIONS: [
                                {
                                    PlanKey.ACTION: MoveTorsoAction.__name__,
                                    PlanKey.PARAMETERS: {"torso_state": state.name},
                                }
                            ],
                        }
                        for state in torso_states
                    ]
                },
            )
        ]
    )


# %% the agent the sub-agent is
def test_its_tools_describe_the_actions_and_try_plans(subagent):
    assert [tool.definition.name for tool in subagent.tools] == [
        tool_file.stem for tool_file in InnerWorldToolFile
    ]


def test_it_answers_by_its_rules_beyond_every_agents(subagent):
    assert [rule.name for rule in subagent.rules()][-len(InnerWorldRuleName) :] == list(
        InnerWorldRuleName
    )


def test_it_names_individuals_as_the_belief_state_does(subagent):
    assert subagent.handles is subagent.belief_state.handles


def test_it_holds_no_individual_of_a_query(subagent, lone_robot):
    assert not subagent.answers_about(individual=lone_robot)


def test_it_is_asked_as_the_inner_world(subagent):
    assert subagent.name == SubAgentName.INNER_WORLD


# %% the NEEM of a question
def test_a_question_answered_from_a_round_leaves_the_neem_of_its_plans(subagent):
    subagent.client.turns.extend(
        [
            trying(TorsoState.LOW),
            answering(finding(TorsoState.LOW.name, call=1)),
        ]
    )

    answer = subagent.ask(question="Which torso state keeps clear of the slab?")

    (query_neem,) = subagent.carried_knowledge()
    assert [finding.value for finding in answer.findings] == [TorsoState.LOW.name]
    assert [
        (trial.trial_round, trial.reason, trial.tried_plan.evidence)
        for trial in query_neem.trials
    ] == [(1, f"move the torso {TorsoState.LOW.name}", None)]
    assert query_neem.believed_world is subagent.belief_state.world


def test_a_question_answered_without_a_plan_leaves_a_neem_too(subagent):
    subagent.client.turns.append(answering(unknown=("torso_state",)))

    subagent.ask(question="Which torso state keeps clear of the slab?")

    (query_neem,) = subagent.carried_knowledge()
    assert query_neem.trials == []


def test_the_neem_of_a_question_reports_that_the_lone_robot_rests(subagent):
    subagent.client.turns.append(answering(unknown=("torso_state",)))

    subagent.ask(question="Which torso state keeps clear of the slab?")

    (query_neem,) = subagent.carried_knowledge()
    assert query_neem.settling_report == SettlingReport(check=subagent.settling_check)


def test_each_question_leaves_a_neem_of_its_own(subagent):
    subagent.client.turns.extend(
        [answering(unknown=("torso_state",)), answering(unknown=("torso_state",))]
    )

    first = subagent.ask(question="Which torso state keeps clear of the slab?")
    second = subagent.ask(question="And now?")

    assert (first.unknown, second.unknown, len(subagent.carried_knowledge())) == (
        ["torso_state"],
        ["torso_state"],
        2,
    )


def test_a_new_conversation_carries_no_neem_of_the_last(subagent):
    subagent.client.turns.append(answering(unknown=("torso_state",)))
    subagent.ask(question="Which torso state keeps clear of the slab?")

    subagent.start_conversation()

    assert subagent.carried_knowledge() == []


def test_the_neem_of_a_question_is_recorded_in_the_store_given(
    subagent, neem_store: NeemStore
):
    subagent.neem_store = neem_store
    subagent.client.turns.append(answering(unknown=("torso_state",)))

    subagent.ask(question="Which torso state keeps clear of the slab?")

    (recorded,) = neem_store.read_query_neems()
    (carried,) = subagent.carried_knowledge()
    assert recorded.started_at == carried.started_at


# %% where the plans of a question are tried
@pytest.fixture
def pool_of_one_euler_worker(pr2_world_copy: World) -> Iterator[TrialWorkerPool]:
    """
    :return: A pool of one MuJoCo worker under this interpreter stepping with the Euler
        integrator, which the mirror does not, stopped after the test.
    """
    pool = TrialWorkerPool(
        believed_world=pr2_world_copy,
        interpreter=WorkerInterpreter.from_this_process(),
        module=TrialWorkerModule.MUJOCO,
        worker_physics_settings=MujocoPhysicsSettings(integrator=Integrator.EULER),
        max_workers=1,
    )
    yield pool
    pool.stop()


def test_plans_are_tried_in_the_settings_of_the_mirror_unless_told_otherwise(
    subagent,
):
    subagent.client.turns.append(answering(unknown=("torso_state",)))

    subagent.ask(question="Which torso state keeps clear of the slab?")

    (query_neem,) = subagent.carried_knowledge()
    assert query_neem.trial_physics_settings == subagent.mirror.physics_settings


def test_the_neem_of_a_question_names_the_settings_its_plans_were_tried_in(
    pr2_world_copy: World,
    lone_robot: PR2,
    lone_robot_mirror: PhysicsMirror,
    profiled_phase_reader: ProfiledPhaseReader,
    pool_of_one_euler_worker: TrialWorkerPool,
):
    subagent = InnerWorldSubAgent(
        belief_state=BeliefState(world=pr2_world_copy),
        robot=lone_robot,
        mirror=lone_robot_mirror,
        action_kinds=[MoveTorsoAction],
        phase_reader=profiled_phase_reader,
        trial_simulation=pool_of_one_euler_worker,
        client=ScriptedToolClient(),
    )
    subagent.client.turns.extend(
        [trying(TorsoState.LOW), answering(finding(TorsoState.LOW.name, call=1))]
    )

    subagent.ask(question="Which torso state keeps clear of the slab?")

    (query_neem,) = subagent.carried_knowledge()
    assert (
        query_neem.trial_physics_settings == pool_of_one_euler_worker.physics_settings
    )
    assert [trial.tried_plan.evidence for trial in query_neem.trials] == [None]
    assert len(pool_of_one_euler_worker.workers) == 1


# %% a query resolved through the inner world
def test_a_slot_is_given_the_value_of_a_plan_that_succeeded(subagent):
    subagent.client.turns.extend(
        [
            trying(TorsoState.HIGH, TorsoState.LOW),
            answering(finding(TorsoState.LOW.name, call=1)),
        ]
    )
    orchestrator = Orchestrator(
        subagents=[subagent],
        client=ScriptedToolClient(
            turns=[
                ModelTurn(
                    tool_requests=[
                        ToolRequest(
                            call_id="asking",
                            tool_name=subagent.definition.name,
                            arguments={
                                SubAgentInputKey.QUESTION: "Which torso state keeps "
                                "clear of the slab above the robot?"
                            },
                        )
                    ]
                ),
                giving(
                    slot_finding(
                        slot_path(MoveTorsoAction, "torso_state"),
                        TorsoState.LOW.name,
                    )
                ),
            ]
        ),
    )

    (action,) = the(MoveTorsoAction)(torso_state=...).evaluate(
        backend=LanguageModelBackend(orchestrator=orchestrator)
    )

    assert action.torso_state is TorsoState.LOW
