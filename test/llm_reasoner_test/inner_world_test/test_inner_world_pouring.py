"""
The inner world on the pouring scene, the PR2 holding the cup in its right gripper: a
plan of parking, raising the torso, driving to the counter and pouring into the bowl,
tried end to end, in MuJoCo and under Isaac Sim, with scripted and with live models.

Beside the bowl, the apartment's cereal box is in the way of the pouring arm.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from enum import Enum, StrEnum

import pytest
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from krrood.entity_query_language.factories import the
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.agent import ToolResultKey
from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.clients.conversation import ModelTurn, ToolCallingClient
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.phase_reading import PhaseReader, ProfiledPhaseReader
from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.plan_reading import PlanarPoseKey, PlanKey
from llm_reasoner.inner_world.subagent import InnerWorldSubAgent
from llm_reasoner.inner_world.tools import (
    ActionPhasesStatement,
    InnerWorldInputKey,
    InnerWorldToolFile,
)
from llm_reasoner.inner_world.trial_simulation import TrialSimulation
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule
from llm_reasoner.inner_world.trial_worker_pool import TrialWorkerPool
from llm_reasoner.inner_world.trial_workers import (
    TrialWorkerEnvironmentVariable,
    WorkerInterpreter,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.tools import ToolRequest

from ..belief_state_test.test_derived_quantities import (
    belief_state_of,
    coarsely_derived,
)
from ..development_world.pouring_scene import PouringScene, PouringSceneSetup
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering


# %% the inner world of the robot holding the cup
class CerealPlacement(float, Enum):
    """
    Where the scene leaves the apartment's cereal box, by how far it moves it back along
    the counter, in metres.
    """

    BESIDE_THE_BOWL = 0.0
    """
    Where the apartment stands it, in the way of the right arm pouring into the bowl.
    """

    BACK_ON_THE_COUNTER = 0.6
    """
    Far enough back that the right arm passes it.
    """


class TrialSimulator(StrEnum):
    """
    The simulators the plans of a round are tried in.
    """

    MUJOCO = "mujoco"
    """
    MuJoCo, in hypothetical worlds of the mirror.
    """

    ISAAC_SIM = "isaac_sim"
    """
    Isaac Sim, in a worker process of its own.
    """


def trial_simulators() -> list:
    """
    :return: The simulators a round is tried in: MuJoCo, and Isaac Sim where a Python
        interpreter that runs it is named.
    """
    return [
        TrialSimulator.MUJOCO,
        pytest.param(
            TrialSimulator.ISAAC_SIM,
            marks=pytest.mark.skipif(
                not os.environ.get(TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER),
                reason="no Python interpreter that runs Isaac Sim is named",
            ),
        ),
    ]


@pytest.fixture
def trial_scene(
    request: pytest.FixtureRequest, pr2_apartment_world: World
) -> PouringScene:
    """
    :return: The pouring scene with the cereal box placed as the test's
        :class:`CerealPlacement` parameter says, the cup in the robot's right gripper.
    """
    setup = PouringSceneSetup(cereal_shift=request.param)
    scene = setup.build_scene(apartment=pr2_apartment_world)
    setup.take_cup_into_right_gripper(scene=scene)
    return scene


@pytest.fixture
def held_cup_belief_state(trial_scene: PouringScene) -> BeliefState:
    """
    :return: The scene as the robot believes it, the cup in its right gripper and stated
        to be half full of milk.
    """
    return belief_state_of(trial_scene)


@pytest.fixture
def held_cup_mirror(trial_scene: PouringScene) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the scene, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=trial_scene.world)
    yield mirror
    mirror.stop()


@pytest.fixture
def trial_simulation(
    request: pytest.FixtureRequest, trial_scene: PouringScene
) -> Iterator[TrialSimulation | None]:
    """
    :return: Where the plans of the scene are tried, as the test's
        :class:`TrialSimulator` parameter says: ``None`` for the mirror's MuJoCo worlds,
        or a pool of one Isaac Sim worker, stopped after the test.
    """
    if request.param is not TrialSimulator.ISAAC_SIM:
        yield None
        return
    pool = TrialWorkerPool(
        believed_world=trial_scene.world,
        interpreter=WorkerInterpreter.from_environment(),
        module=TrialWorkerModule.ISAAC,
        worker_physics_settings=IsaacPhysicsSettings(),
        max_workers=1,
    )
    yield pool
    pool.stop()


def inner_world_over(
    *,
    scene: PouringScene,
    belief_state: BeliefState,
    mirror: PhysicsMirror,
    phase_reader: ProfiledPhaseReader,
    client: ToolCallingClient,
    trial_simulation: TrialSimulation | None = None,
) -> InnerWorldSubAgent:
    """
    :param trial_simulation: Where the plans are tried, ``None`` for the mirror's MuJoCo
        worlds.
    :return: The inner world of the scene, trying plans of parking, raising the torso,
        driving and pouring, two rounds of two plans at most.
    """
    return InnerWorldSubAgent(
        belief_state=belief_state,
        robot=scene.robot,
        mirror=mirror,
        action_kinds=[ParkArmsAction, MoveTorsoAction, NavigateAction, PouringAction],
        phase_reader=phase_reader,
        max_rounds=2,
        max_plans_per_round=2,
        trial_simulation=trial_simulation,
        client=client,
    )


@pytest.fixture
def flow_onset_tilt(
    held_cup_belief_state: BeliefState, trial_scene: PouringScene
) -> float:
    """
    :return: The tilt from which the cup lets its milk out, as the belief state derives
        it.
    """
    handles = held_cup_belief_state.handles
    return (
        coarsely_derived(held_cup_belief_state)
        .flow_onset_tilt(
            handle=handles.handle_of(individual=trial_scene.cup),
            gravity_azimuth=0.0,
        )
        .value
    )


def pouring_plan(*, scene: PouringScene, belief_state: BeliefState) -> list[dict]:
    """
    :return: Parking both arms, raising the torso, driving in front of the bowl and
        pouring the held cup into it, as a model states the plan.
    """
    handles = belief_state.handles
    return [
        {
            PlanKey.ACTION: ParkArmsAction.__name__,
            PlanKey.PARAMETERS: {
                "arms": [
                    handles.handle_of(individual=arm) for arm in scene.robot.all_arms
                ]
            },
        },
        {
            PlanKey.ACTION: MoveTorsoAction.__name__,
            PlanKey.PARAMETERS: {"torso_state": TorsoState.HIGH.name},
        },
        {
            PlanKey.ACTION: NavigateAction.__name__,
            PlanKey.PARAMETERS: {
                "planar_goal_pose": {
                    PlanarPoseKey.X: 1.7,
                    PlanarPoseKey.Y: 2.9,
                    PlanarPoseKey.YAW: 0.0,
                }
            },
        },
        {
            PlanKey.ACTION: PouringAction.__name__,
            PlanKey.PARAMETERS: {
                "arm": handles.handle_of(individual=scene.robot.right_arm),
                "target_container": handles.handle_of(individual=scene.bowl.root),
                "source_container": handles.handle_of(individual=scene.cup),
            },
        },
    ]


@pytest.fixture
def pouring_round(
    trial_scene: PouringScene,
    held_cup_belief_state: BeliefState,
    held_cup_mirror: PhysicsMirror,
    profiled_phase_reader: ProfiledPhaseReader,
    flow_onset_tilt: float,
    trial_simulation: TrialSimulation | None,
) -> InnerWorldSubAgent:
    """
    :return: The inner world after its scripted model tried the pouring plan in one
        round, where the test says, the cup watched for its flow, and answered that it
        found no tilt.
    """
    scene = trial_scene
    subagent = inner_world_over(
        scene=scene,
        belief_state=held_cup_belief_state,
        mirror=held_cup_mirror,
        phase_reader=profiled_phase_reader,
        trial_simulation=trial_simulation,
        client=ScriptedToolClient(
            turns=[
                ModelTurn(
                    tool_requests=[
                        ToolRequest(
                            call_id="trying",
                            tool_name=InnerWorldToolFile.TRY_PLANS.stem,
                            arguments={
                                InnerWorldInputKey.PLANS: [
                                    {
                                        InnerWorldInputKey.REASON: "pour from in front "
                                        "of the bowl",
                                        InnerWorldInputKey.ACTIONS: pouring_plan(
                                            scene=scene,
                                            belief_state=held_cup_belief_state,
                                        ),
                                    }
                                ],
                                InnerWorldInputKey.FLOW_ONSET_TILTS: [
                                    {
                                        InnerWorldInputKey.HANDLE: held_cup_belief_state.handles.handle_of(
                                            individual=scene.cup
                                        ),
                                        InnerWorldInputKey.TILT: flow_onset_tilt,
                                    }
                                ],
                            },
                        )
                    ]
                ),
                answering(unknown=("tilt_angle",)),
            ]
        ),
    )
    subagent.ask(question="Which tilt pours the cup into the bowl?")
    return subagent


def tried_round(subagent: InnerWorldSubAgent) -> dict:
    """
    :return: What the sub-agent's one round of trials answered.
    """
    (call,) = [
        call
        for call in subagent.conversation.tool_calls()
        if call.request.tool_name == InnerWorldToolFile.TRY_PLANS.stem
    ]
    return call.outcome.content[ToolResultKey.RESULT]


# %% the round tried with the cereal box out of the way
@pytest.mark.parametrize(
    "trial_scene", [CerealPlacement.BACK_ON_THE_COUNTER], indirect=True
)
@pytest.mark.parametrize("trial_simulation", trial_simulators(), indirect=True)
def test_the_pouring_plan_goes_through_every_action(pouring_round):
    (plan,) = tried_round(pouring_round)["plans"]

    assert (plan["succeeded"], plan["tried_action_count"]) == (True, 4)


@pytest.mark.parametrize(
    "trial_scene", [CerealPlacement.BACK_ON_THE_COUNTER], indirect=True
)
@pytest.mark.parametrize("trial_simulation", trial_simulators(), indirect=True)
def test_the_phases_of_the_pour_are_read_from_the_held_cup(pouring_round, trial_scene):
    (plan,) = tried_round(pouring_round)["plans"]
    (query_neem,) = pouring_round.carried_knowledge()
    (trial,) = query_neem.trials
    pour_run = trial.tried_plan.tried_actions[3].run

    (pour_phases,) = plan["phases"]

    assert pour_phases == asdict(
        ActionPhasesStatement.from_phase_reading(
            action_index=3,
            reading=PhaseReader(action_kind=ActionKind.POURING).read_phases(
                run=pour_run, individual=trial_scene.cup.root.id
            ),
        )
    )
    assert PhaseKind.TILT_TO_FLOW_ONSET.name in [
        phase["phase"] for phase in pour_phases["phases"]
    ]


# %% the round tried with the cereal box in the way
@pytest.mark.parametrize(
    "trial_scene", [CerealPlacement.BESIDE_THE_BOWL], indirect=True
)
@pytest.mark.parametrize("trial_simulation", trial_simulators(), indirect=True)
def test_the_pour_fails_and_names_the_cereal_box_too_close(pouring_round, trial_scene):
    (plan,) = tried_round(pouring_round)["plans"]

    too_close = {
        close["other_body"]
        for close in plan["evidence"]["close_bodies"]
        if close["distance"] < close["required_distance"]
    }
    assert (plan["succeeded"], plan["failed_action_index"]) == (False, 3)
    assert str(trial_scene.cereal.root.name) in too_close


@pytest.mark.parametrize(
    "trial_scene", [CerealPlacement.BESIDE_THE_BOWL], indirect=True
)
@pytest.mark.parametrize("trial_simulation", trial_simulators(), indirect=True)
def test_the_pour_blocked_by_the_cereal_box_never_tilts(pouring_round):
    (plan,) = tried_round(pouring_round)["plans"]

    (pour_phases,) = plan["phases"]

    assert PhaseKind.TILT_TO_FLOW_ONSET.name not in [
        phase["phase"] for phase in pour_phases["phases"]
    ]


# %% live models
def print_live_report(
    *, orchestrator: Orchestrator, clients: dict[str, AnthropicClient]
) -> None:
    """
    Prints what each agent of a live resolution called and answered, and the tokens each
    model used, for a run with output shown.
    """
    for agent in [orchestrator, *orchestrator.subagents]:
        print(f"== {type(agent).__name__}")
        for call in agent.conversation.tool_calls():
            print("  call", call.request.tool_name, str(call.request.arguments)[:1500])
            print("   ->", str(call.outcome.content)[:2500])
    for name, client in clients.items():
        usage = client.usage_per_turn
        print(
            f"== tokens {name}: turns {len(usage)}, "
            f"input {sum(turn.input_tokens for turn in usage)}, "
            f"output {sum(turn.output_tokens for turn in usage)}, "
            f"cache read {sum(turn.cache_read_input_tokens for turn in usage)}, "
            f"cache write {sum(turn.cache_creation_input_tokens for turn in usage)}"
        )


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="asks live models, which needs a key",
)
@pytest.mark.parametrize(
    "trial_scene", [CerealPlacement.BESIDE_THE_BOWL], indirect=True
)
def test_live_models_resolve_the_tilt_of_a_pour_by_trying_plans(
    trial_scene,
    held_cup_belief_state,
    held_cup_mirror,
    profiled_phase_reader,
):
    model = "claude-sonnet-5-5"
    scene = trial_scene
    clients = {
        name: AnthropicClient(model=model)
        for name in ("orchestrator", "belief_state", "inner_world")
    }
    orchestrator = Orchestrator(
        subagents=[
            BeliefStateSubAgent(
                belief_state=held_cup_belief_state, client=clients["belief_state"]
            ),
            inner_world_over(
                scene=scene,
                belief_state=held_cup_belief_state,
                mirror=held_cup_mirror,
                phase_reader=profiled_phase_reader,
                client=clients["inner_world"],
            ),
        ],
        client=clients["orchestrator"],
    )
    query = the(PouringAction)(
        arm=scene.robot.right_arm,
        target_container=scene.bowl.root,
        source_container=scene.cup,
        tilt_angle=...,
    )

    (pouring,) = query.evaluate(backend=LanguageModelBackend(orchestrator=orchestrator))

    print_live_report(orchestrator=orchestrator, clients=clients)
    (resolution,) = orchestrator.resolutions
    succeeded_tilts = [
        action.tilt_angle
        for query_neem in resolution.carried_knowledge
        for trial in query_neem.trials
        if trial.tried_plan.evidence is None
        for action in trial.actions
        if isinstance(action, PouringAction)
    ]
    assert pouring.tilt_angle in succeeded_tilts
