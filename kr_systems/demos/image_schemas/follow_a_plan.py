"""
A PR2 carries out a plan of Coraplex in CRAM's apartment, and this system alone says which scene the world could be in.  It only watches.  About a minute, no key::
    python follow_a_plan.py table [seed]     # a mug is carried from the island to the table
    python follow_a_plan.py air [seed]       # the same, but the hand is told to let go 24 cm above the table
    python follow_a_plan.py drawer [seed]    # a drawer is opened
"""

import logging
import sys
import tempfile
from pathlib import Path

logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding  # noqa: E402
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor  # noqa: E402
from coraplex.robot_plans.actions.composite.transporting import MoveAndOpenAction, TransportAction  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from cramph.composites import Sequence  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from krrood.entity_query_language.factories import entity, variable  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform  # noqa: E402
from krrood_spatial_math.spatial_types import Pose3Dimensional  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer, Handle, Mug  # noqa: E402
from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification  # noqa: E402
from semantic_digital_twin.specifications.robots import RobotSpecification  # noqa: E402
from semantic_digital_twin.specifications.semantic_annotations import SemanticAnnotationWithRootSpecification  # noqa: E402
from semantic_digital_twin.specifications.worlds import WorldSpecification  # noqa: E402

from kr_systems.knowledge_systems.image_schemas import ImageSchema, ImageSchemas  # noqa: E402
from kr_systems.knowledge_systems.image_schemas.digital_twin import HoldsNow  # noqa: E402
from kr_systems.knowledge_systems.image_schemas.digital_twin.watching import SceneWatcher  # noqa: E402

ISLAND_TOP, TABLE_TOP, MUG = 0.9465, 0.722, 0.10
"""Heights in m."""


def apartment():
    world = WorldSpecification.from_urdf(file_path="package://iai_apartment/urdf/apartment.urdf").create_world()
    RobotSpecification(semantic_annotation_type=PR2, localization_pose=Transform.from_xyz_rpy(x=1.1, y=2.5)).spawn(world=world)
    [robot] = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)
    return world, robot


def put_a_mug(world, x, y):
    wall = trimesh.creation.annulus(r_min=0.031, r_max=0.035, height=MUG, sections=32)
    floor = trimesh.creation.cylinder(radius=0.033, height=0.004, sections=32)
    floor.apply_translation([0, 0, 0.002 - MUG / 2])
    path = f"{tempfile.mkdtemp()}/mug.stl"
    trimesh.util.concatenate([wall, floor]).export(path)
    SemanticAnnotationWithRootSpecification(
        name="mug", semantic_annotation_type=Mug, root_specification=BodySpecification.mesh(name="mug", filename=path)
    ).spawn(world=world, parent=None, parent_T_self=Transform.from_xyz_rpy(x=x, y=y, z=ISLAND_TOP + MUG / 2 + 0.001))
    [mug] = world.get_semantic_annotations_by_type(semantic_annotation_type=Mug)
    return mug


def carrying(world, robot, context, above):
    mug, arm = put_a_mug(world, 2.37, 2.0), robot.left_arm
    goal = Pose3Dimensional.from_xyz_rpy(x=4.8, y=3.3, z=TABLE_TOP + MUG / 2 + 0.001 + above, yaw=np.pi / 2, reference_frame=world.root)
    action = TransportAction.from_graspable_by_closest_grasps(graspable=mug, goal_pose=goal, arm=arm, context=context)
    island, table = world.get_body_by_name(name="island_countertop"), world.get_body_by_name(name="table_area_main")
    return action, ImageSchemas().imagine("TransportAction", hand=arm.end_effector, object=mug, support=island, other_support=table)


def opening(world, robot, context):
    """The part that the hand takes is the handle here, where the event speaks of a door."""
    arm, handle = robot.left_arm, Handle(root=world.get_body_by_name(name="handle_cab10_m"))
    drawer = Drawer(root=world.get_body_by_name(name="cabinet10_drawer_middle"), handle=handle)
    with world.modify_world():
        world.add_semantic_annotation_recursively(semantic_annotation=drawer)
    action = MoveAndOpenAction.from_handle_by_closest_grasps(handle=handle, arm=arm, context=context)
    return action, ImageSchemas().imagine("OpenAction", hand=arm.end_effector, door=handle, container=drawer)


def main(what="table", seed="0"):
    world, robot = apartment()
    context = StatechartContext.with_extensions(world=world, extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=int(seed))])
    executor = KinematicallySimulatedPlanExecutor(context=context, collision_avoidance=True)
    context = executor.context
    action, event = opening(world, robot, context) if what == "drawer" else carrying(world, robot, context, {"table": 0.0, "air": 0.24}[what])
    plan = Sequence(nodes=[ParkArmsAction(arms=robot.all_arms), MoveTorsoAction(torso_state=TorsoState.HIGH), action])
    chart = Statechart(context=context)
    chart.add_node(node=plan)
    executor.compile(statechart=chart)
    watcher = SceneWatcher(event=event)
    executor.extensions.append(watcher)
    executor.execute()

    print(f"{event.said_by} said of {event}\n\nWhat the world looked like while the plan went on:")
    print(*watcher.following.glimpses, sep="\n")
    print(f"\nCoraplex says {plan.life_cycle_state.name} at {executor.time:.2f}s")
    missing = watcher.finish(executor)
    print("Should be so at the end and is not:", ", ".join(map(str, missing)) or "nothing")
    print("Scenes that were not seen:", ", ".join(str(each.number + 1) for each in watcher.following.unseen) or "none")
    schema = variable(ImageSchema, event.scenes[-1].schemas)
    print("The same as a query:", *entity(schema).where(HoldsNow(schema=schema) == False).tolist() or ["nothing"])  # noqa: E712


main(*sys.argv[1:])
