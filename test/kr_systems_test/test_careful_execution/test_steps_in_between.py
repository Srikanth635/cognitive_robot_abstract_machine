"""
What a plan does between two open steps is tried out together with the first of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from cramph.composites import Parallel, Sequence, StatementNode
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from cramph.nodes_for_testing import ConstTrueNode
from cramph.statechart import Statechart
from giskardpy.motion_statechart.monitors.joint_monitors import JointPositionReached
from kr_systems.careful_execution.leeway import Leeway
from kr_systems.careful_execution.when_there_is_no_way import CarefulChooser
from krrood.entity_query_language.factories import a, variable
from semantic_digital_twin.datastructures.definitions import TorsoState

from ..test_coordinator import small_scene

# %% a step that only one way of doing the step before it allows


@dataclass(eq=False, repr=False, kw_only=True)
class NeedsJointAt(
    SucceedsOnObservingTrue, FailsOnObservingFalse, JointPositionReached
):
    """
    Can only be done if a joint is where it has to be already.
    """


@pytest.fixture
def scene():
    return small_scene.make(with_floor=True)


def raised_to(*states: TorsoState):
    return a(MoveTorsoAction)(torso_state=variable(TorsoState, domain=[*states]))


def needs_torso_at(*, robot, state: TorsoState) -> NeedsJointAt:
    there = robot.torso.get_joint_state_by_type(state_type=state)
    (joint,), (position,) = there.connections, there.target_values
    return NeedsJointAt(connection=joint, position=position, threshold=0.02)


# %% tests


@pytest.mark.parametrize("beside", [[], [ConstTrueNode]])
def test_a_way_that_gets_stuck_before_the_next_open_step_is_not_taken(scene, beside):
    first = StatementNode(statement=raised_to(TorsoState.HIGH, TorsoState.LOW))
    plan = Sequence(
        nodes=[
            first,
            needs_torso_at(robot=scene.robot, state=TorsoState.LOW),
            raised_to(TorsoState.MID),
            needs_torso_at(robot=scene.robot, state=TorsoState.MID),
        ]
    )
    if beside:
        plan = Parallel(nodes=[plan, *(each() for each in beside)])
    executor = KinematicallySimulatedPlanExecutor(
        context=scene.context, collision_avoidance=True
    )
    CarefulChooser.for_executor(executor, Leeway(), only_the_plan=True)
    chart = Statechart(context=executor.context)
    chart.add_node(node=plan)
    executor.compile(statechart=chart)
    outcome = executor.attempt()
    assert outcome.succeeded, outcome
    (taken,) = first.grounded_nodes
    assert taken.torso_state is TorsoState.LOW
