"""
The PR2 carries a mug from the island to the table, and the predicted events are compared with what segmind saw.

Usage: python carry_a_mug.py [height above the table in m] [file for what is remembered]
"""

import sys

from scene import *
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from kr_systems.knowledge_systems.sensorimotor import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.digital_twin import EventWatcher

above = float(sys.argv[1]) if sys.argv[1:] else 0.0
world, robot, made = build([Thing(Mug, "mug", 2.37, 2.0)])
mug = made["mug"]
watcher = EventWatcher(bodies=[mug.root], system=SensorimotorSystem(remembered=sys.argv[2] if sys.argv[2:] else None))
executor = KinematicallySimulatedPlanExecutor(
    context=StatechartContext.with_extensions(world=world, extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)]),
    collision_avoidance=True,
)
executor.extensions.append(watcher)
goal = Pose3Dimensional.from_xyz_rpy(x=4.8, y=3.3, z=TABLE_TOP + 0.051 + above, yaw=np.pi / 2, reference_frame=world.root)
plan = Sequence(nodes=[
    ParkArmsAction(arms=robot.all_arms),
    MoveTorsoAction(torso_state=TorsoState.HIGH),
    TransportAction.from_graspable_by_closest_grasps(graspable=mug, goal_pose=goal, arm=robot.left_arm, context=executor.context),
])
chart = Statechart(context=executor.context)
chart.add_node(node=plan)
executor.compile(statechart=chart)
executor.execute()
print(f"Asked for {above * 100:.0f} cm above the table. Coraplex: {plan.life_cycle_state.name}")
print(watcher)
print("Noticed while it went on:", *watcher.noticed, sep="\n  ")
