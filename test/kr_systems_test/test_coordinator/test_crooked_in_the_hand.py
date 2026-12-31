"""
Where only contact holds a thing, as in MuJoCo, it can sit crooked in the fingers. Keeping
it upright has to turn the thing straight then, and not keep the hand as it is.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
from coraplex.plans.failures import MotionMadeNoProgress  # noqa: E402
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor  # noqa: E402
from cramph.composites import Parallel, Sequence  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from giskardpy.motion_statechart.tasks.align_planes import (  # noqa: E402
    KeepHeldBodyUpright,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (  # noqa: E402
    CartesianPose,
)
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.kinematic_chain import (
    KinematicChain,
)  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Bottle,
    Bowl,
    MilkCarton,
)
from semantic_digital_twin.world_description.connections import (  # noqa: E402
    Connection6DoF,
)

from . import small_scene  # noqa: E402  it finds the next one

from kr_systems.careful_execution.care_settings import KeepThisUpright, KeepUprightOnTheWay  # noqa: E402

LEAN = 0.12
"""
How far it sits crooked, in radians.
"""


def crooked_scene(*, kind=None):
    """
    :param kind: What the thing is; none for a carton of milk.
    :return: The scene with the thing at the hand, crooked and not attached to it.
    """
    scene = small_scene.make(carton=kind)
    tool = scene.arm.end_effector.tool_frame
    at = tool.global_transform.to_np()[:3, 3]
    world, milk = scene.world, scene.milk.root
    with world.modify_world():
        world.remove_connection(connection=milk.parent_connection)
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world, parent=world.root, child=milk
            )
        )
    milk.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=at[0], y=at[1], z=at[2], roll=LEAN, reference_frame=scene.world.root
        )
    )
    return scene


def carried_out(*, scene, task) -> None:
    """
    Carries out one task in the simulation without forces.
    """
    executor = KinematicallySimulatedPlanExecutor(context=scene.context)
    chart = Statechart(context=executor.context)
    chart.add_node(node=Sequence(nodes=[task]))
    executor.compile(statechart=chart)
    executor.execute()


def lean_once_turned(*, keeps) -> float:
    """
    :param keeps: Makes the task for a scene.
    :return: How far the thing would lean in the end if it had moved with the hand.
    """
    scene = crooked_scene()
    tool = scene.arm.end_effector.tool_frame
    in_hand = np.linalg.inv(tool.global_transform.to_np())
    in_hand = in_hand @ scene.milk.root.global_transform.to_np()
    carried_out(scene=scene, task=keeps(scene))
    upwards = (tool.global_transform.to_np() @ in_hand)[2, 2]
    return float(np.arccos(np.clip(upwards, -1, 1)))


def test_the_thing_is_straight_and_not_the_hand():
    def ours(scene):
        return KeepThisUpright(
            body=scene.milk.root,
            root_link=scene.world.root,
            end_effector=scene.arm.end_effector,
        )

    def usual(scene):
        return KeepHeldBodyUpright(
            root_link=scene.world.root, end_effector=scene.arm.end_effector
        )

    assert lean_once_turned(keeps=ours) < 0.02
    assert lean_once_turned(keeps=usual) == pytest.approx(LEAN, abs=0.01)


def kept(*, task, thing) -> float:
    """
    Keeps the hand where it is, beside a task that keeps the thing upright.

    :return: How far the hand is from where it was to stay, in metres.
    """
    scene = crooked_scene(kind=thing)
    tool, root = scene.arm.end_effector.tool_frame, scene.world.root
    goal = tool.global_transform.to_np().copy()
    pose = HomogeneousTransformationMatrix3Dimensional(data=goal, reference_frame=root)
    up = CartesianPose(
        kinematic_chain=KinematicChain(root=root, tip=tool), goal_pose=pose.pose
    )
    beside = task(
        body=scene.milk.root, root_link=root, end_effector=scene.arm.end_effector
    )
    carried_out(scene=scene, task=Parallel(nodes=[up, beside]))
    return float(np.linalg.norm(tool.global_transform.to_np()[:3, 3] - goal[:3, 3]))


@pytest.mark.parametrize("thing", [MilkCarton, Bottle, Bowl])
def test_a_goal_of_the_hand_does_not_wait_for_a_crooked_thing(thing):
    assert kept(task=KeepUprightOnTheWay, thing=thing) < 0.02
    with pytest.raises(MotionMadeNoProgress):
        kept(task=KeepThisUpright, thing=thing)
