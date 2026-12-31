"""
The PR2 picks up a mug, and what it weighs is remembered in a file for the next time.  There is no physics here, so the weight that the hand feels when
the mug leaves the island is given by hand.

Usage: python lift_and_remember.py <file> <weight in kg>
"""

import sys

from scene import *
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.transporting import MoveAndPickUpAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from kr_systems.knowledge_systems.sensorimotor import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin import EventWatcher

file, weighs = sys.argv[1], float(sys.argv[2])
world, robot, made = build([Thing(Mug, "mug", 2.37, 2.0)])
mug, arm = made["mug"], robot.left_arm
system = SensorimotorSystem(remembered=file)


def feel(seen):
    """The load when it leaves what it stood on."""
    left_the_island = not seen.makes_contact and seen.with_object is not arm.end_effector.tool_frame
    return {"weight": weighs} if left_the_island else None


watcher = EventWatcher(bodies=[mug.root], system=system, feel=feel)
executor = KinematicallySimulatedPlanExecutor(
    context=StatechartContext.with_extensions(world=world, extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)]),
    collision_avoidance=True,
)
executor.extensions.append(watcher)
plan = Sequence(nodes=[
    ParkArmsAction(arms=robot.all_arms),
    MoveTorsoAction(torso_state=TorsoState.HIGH),
    MoveAndPickUpAction.from_graspable_by_closest_grasps(graspable=mug, arm=arm, context=executor.context),
])
chart = Statechart(context=executor.context)
chart.add_node(node=plan)
executor.compile(statechart=chart)
executor.execute()
belief = watcher.actions[0].event_ending("Lift").beliefs["weight"]
print(f"Predicted weight: {belief.value} kg, from {belief.source}. Felt: {weighs} kg. Coraplex: {plan.life_cycle_state.name}")
print(watcher)
for each in system.memory.entries:
    print("  now remembered:", each)
