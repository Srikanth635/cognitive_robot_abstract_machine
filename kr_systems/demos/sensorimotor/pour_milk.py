"""
The PR2 takes a carton of milk and pours into a mug, and the predicted events are compared with CRAM's own model of liquids.

Usage: python pour_milk.py [how full the carton is, from 0 to 1] [tilt in rad]
"""

import sys
from dataclasses import dataclass

from scene import *
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.composite.transporting import MoveAndPickUpAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel
from semantic_digital_twin.semantic_annotations.semantic_annotations import MilkCarton, Mug
from kr_systems.careful_execution.turn_upright_after_pouring import TurnUprightAfterPouring
from kr_systems.knowledge_systems.sensorimotor.digital_twin import EventWatcher


@dataclass(eq=False, kw_only=True)
class CartonWithLevel(MilkCarton, HasFillLevel):
    """CRAM's milk carton has no fill level of its own."""


@dataclass(eq=False, kw_only=True)
class MugWithLevel(Mug, HasFillLevel):
    """The same for the mug."""


full = float(sys.argv[1]) if sys.argv[1:] else 0.9
tilt = float(sys.argv[2]) if sys.argv[2:] else 1.85
X, Y = 2.35, 2.3
world, robot, made = build([Thing(CartonWithLevel, "milk", 2.37, 2.0, 0.034, 0.19), Thing(MugWithLevel, "mug", X, Y)])
milk, mug = made["milk"], made["mug"]
milk.initialize_fill_level(initial_fill=full)
mug.initialize_fill_level(initial_fill=0.0)
mug.receive_outflow_from(source=milk)
watcher = EventWatcher(bodies=[milk.root])
executor = KinematicallySimulatedPlanExecutor(
    context=StatechartContext.with_extensions(world=world, extensions=[
        RobotAccess(robot=robot), StatementGrounding(sampling_seed=0), PlanRewriting(transformations=[TurnUprightAfterPouring()])]),
    collision_avoidance=True,
)
executor.extensions.append(watcher)
arm = robot.right_arm
places = [Pose2Dimensional.from_xy_yaw(x=X - back, y=Y + side, yaw=yaw, reference_frame=world.root)
          for back in (0.65, 0.55, 0.75) for side in (0.0, 0.2, -0.2, 0.4) for yaw in (0.0, 0.5, -0.5)]


@dataclass(eq=False, repr=False, kw_only=True)
class CarryAndPour(SequentialAction):
    """Both as one step, so that Coraplex tries the places to stand at with the pouring in mind."""
    carry: CarryAction
    pour: PouringAction

    def create_steps(self):
        return [self.carry, self.pour]


plan = Sequence(nodes=[
    ParkArmsAction(arms=robot.all_arms),
    MoveTorsoAction(torso_state=TorsoState.HIGH),
    MoveAndPickUpAction.from_graspable_by_closest_grasps(graspable=milk, arm=arm, context=executor.context),
    a(CarryAndPour)(carry=a(CarryAction)(navigate=a(NavigateAction)(planar_goal_pose=variable(Pose2Dimensional, domain=places)), holding_arms=[arm]),
                    pour=a(PouringAction)(target_container=mug.root, source_container=milk, arm=arm, tilt_angle=tilt)),
])
chart = Statechart(context=executor.context)
chart.add_node(node=plan)
executor.compile(statechart=chart)
outcome = executor.attempt()
print(f"Carton {full:.0%} full, tilted by {tilt} rad. Coraplex: {plan.life_cycle_state.name} {type(outcome.failure).__name__ if outcome.failure else ''}")
print(f"  at the end the carton is {milk.fill_level:.0%} full and the mug {mug.fill_level:.0%}, and it runs in at {mug.fill_connection.current_fill_velocity():.4f} per second")
print(watcher)
print("Noticed while it went on:", *watcher.noticed, sep="\n  ")
