"""
What is added to an action of Coraplex says when to wait, when to stop and what to stay
away from. Where the hand goes is what Coraplex works out itself.

The robot moves in the simulation here, and no model is asked.
"""

from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.action.left_to_coraplex import (  # noqa: E402
    WhereItStood,
    pick_up_with_arm,
    pick_up_with_any_arm,
    pour_with_arm,
    put_down,
)
from kr_systems.coordinator.cram.placing.pouring import (  # noqa: E402
    Flow,
    PourUntilThereIsEnough,
    StopTiltingAtTheLevel,
)
from kr_systems.coordinator.cram.placing.setting_down import OpenOnlyIfItStands  # noqa: E402
from kr_systems.coordinator.cram.placing.touching import SeenInTheTwin  # noqa: E402
from coraplex.plans.context_extensions import (  # noqa: E402
    RobotAccess,
    StatementGrounding,
)
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor  # noqa: E402
from coraplex.plans.plan_transformation import PlanRewriting  # noqa: E402
from coraplex.robot_plans.actions.composite.tool_based import (  # noqa: E402
    PouringAction,
)
from coraplex.robot_plans.actions.core.robot_body import (  # noqa: E402
    MoveTorsoAction,
    ParkArmsAction,
)
from cramph.composites import Sequence  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from cramph.data_types import LifeCycleValue  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from giskardpy.motion_statechart.tasks.cartesian_tasks import (  # noqa: E402
    CartesianPose,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.semantic_annotations.mixins import (  # noqa: E402
    HasFillLevel,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    MilkCarton,
    Mug,
)


@dataclass(eq=False, kw_only=True)
class CartonWithLevel(MilkCarton, HasFillLevel):
    """
    The carton of CRAM has no level of its own.
    """


@dataclass(eq=False, kw_only=True)
class MugWithLevel(Mug, HasFillLevel):
    """
    Neither has the mug.
    """


def carry_out(kitchen, transformation, steps):
    """
    :return: The plan once it is over.
    """
    robot = kitchen.robot
    extensions = [
        RobotAccess(robot=robot),
        StatementGrounding(sampling_seed=0),
        PlanRewriting(transformations=[transformation]),
    ]
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=kitchen.world, extensions=extensions
        ),
        collision_avoidance=True,
    )
    ready = [
        ParkArmsAction(arms=robot.all_arms),
        MoveTorsoAction(torso_state=TorsoState.HIGH),
    ]
    plan = Sequence(nodes=[*ready, *steps(executor.context)])
    chart = Statechart(context=executor.context)
    chart.add_node(node=plan)
    executor.compile(statechart=chart)
    executor.attempt()
    return plan


def test_less_runs_the_fuller_it_is():
    flow = Flow()
    assert flow.limit(missing=0.5) == flow.at_most
    assert flow.limit(missing=0.01) == pytest.approx(0.03)
    assert flow.will_be_enough(missing=0.02, running=0.1)
    assert not flow.will_be_enough(missing=0.2, running=0.1)


def test_the_mug_gets_as_full_as_wanted_between_the_two_poses_of_coraplex():
    from . import small_scene

    kitchen = small_scene.make(
        with_floor=True, carton=CartonWithLevel, mug=MugWithLevel
    )
    kitchen.milk.initialize_fill_level(initial_fill=0.9)
    kitchen.mug.initialize_fill_level(initial_fill=0.0)
    kitchen.mug.receive_outflow_from(source=kitchen.milk)
    seen, arm = [], kitchen.robot.right_arm

    @dataclass(kw_only=True)
    class Watched(StopTiltingAtTheLevel):
        def apply(self, *, plan_node):
            goals = [
                each for each in plan_node.nodes if isinstance(each, CartesianPose)
            ]
            super().apply(plan_node=plan_node)
            (step,) = (
                each
                for each in plan_node.descendants
                if isinstance(each, PourUntilThereIsEnough)
            )
            seen.append((step, *(each.goal_pose for each in goals)))

    def steps(context):
        return [
            pick_up_with_arm(arm, kitchen.milk, context),
            pour_with_arm(arm, kitchen.milk, kitchen.mug.root, context),
        ]

    plan = carry_out(kitchen, Watched(wanted=0.8, said_level=0.9), steps)
    assert plan.life_cycle_state is LifeCycleValue.SUCCEEDED
    assert kitchen.mug.fill_level == pytest.approx(0.8, abs=0.03)
    assert all(
        step.upright is upright and step.tilted is tilted
        for step, upright, tilted in seen
    )
    assert PouringAction in {type(step.parent_node) for step, *_ in seen}


def put_back(kitchen, too_high, report):
    """
    Picks the milk up and puts it back, told to be this much higher than it stood.

    :return: Where it stood, in the world.
    """
    milk = kitchen.milk
    x, y, z = map(float, WhereItStood.from_thing(thing=milk).pose.to_np()[:3, 3])
    told = Pose3Dimensional.from_xyz_rpy(
        x=x, y=y, z=z + too_high, reference_frame=kitchen.world.root
    )

    def steps(context):
        return [
            pick_up_with_any_arm(milk, context),
            put_down(milk, [told], context, 3),
        ]

    carry_out(kitchen, OpenOnlyIfItStands(report=report), steps)
    return x, y, z


@pytest.mark.parametrize("too_high", [0.0, 0.02, -0.02])
def test_it_is_set_down_where_the_surface_is_and_not_where_it_was_told(too_high):
    from . import small_scene

    kitchen, report = small_scene.make(with_floor=True), []
    stood = put_back(kitchen, too_high, report)
    assert {each.may_let_go for each in report} == {True}
    milk = kitchen.milk.root
    assert milk.parent_kinematic_structure_entity is kitchen.world.root
    assert np.allclose(milk.global_transform.to_np()[:3, 3], stood, atol=0.006)


@pytest.mark.parametrize("too_high", [0.05, -0.09])
def test_the_hand_stays_closed_if_the_surface_is_much_too_far_off(too_high):
    from . import small_scene

    kitchen, report = small_scene.make(with_floor=True), []
    put_back(kitchen, too_high, report)
    (only,) = report
    assert not only.may_let_go
    milk = kitchen.milk.root
    assert milk.parent_kinematic_structure_entity is not kitchen.world.root


def test_what_is_felt_counts_more_than_what_the_twin_believes():
    from . import small_scene

    @dataclass(kw_only=True, eq=False)
    class FeltOnlyLowerDown(SeenInTheTwin):
        """
        Stands for a surface that is lower than the digital twin believes.
        """

        lowest: float

        def find_support(self, *, thing, others):
            if thing.global_transform.to_np()[2, 3] > self.lowest:
                return None
            return others[0]

    kitchen = small_scene.make(with_floor=True)
    z = float(kitchen.milk.root.global_transform.to_np()[2, 3])
    touch, report = FeltOnlyLowerDown(lowest=z + 0.03), []
    told = Pose3Dimensional.from_xyz_rpy(
        x=2.37, y=2.0, z=z + 0.05, reference_frame=kitchen.world.root
    )

    def steps(context):
        return [
            pick_up_with_any_arm(kitchen.milk, context),
            put_down(kitchen.milk, [told], context, 3),
        ]

    carry_out(kitchen, OpenOnlyIfItStands(report=report, touch=touch), steps)
    assert {each.may_let_go for each in report} == {True}
    ended = kitchen.milk.root.global_transform.to_np()[2, 3]
    assert np.isclose(ended, z + 0.03, atol=0.003)
