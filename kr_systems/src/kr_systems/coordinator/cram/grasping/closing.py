"""
How fast the fingers close where the simulation knows forces.

Coraplex closes the hand onto the width of the thing there, and forgets the speed that
stands in the action. The fingers then hit the thing much harder than they hold it.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.robot_body import MoveFingersToWidthAction
from coraplex.robot_plans.plan_transformations import CloseFingersToObjectWidth
from cramph.node import StatechartNode
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.tasks.gripper import MoveGripper
from giskardpy.motion_statechart.tasks.joint_tasks import JointVelocityLimit
from krrood.symbolic_math.symbolic_math import Scalar


@dataclass(eq=False, repr=False, kw_only=True)
class SpeedCap(JointVelocityLimit):
    """
    A limit that nobody waits for.

    Giskard's own is only met while the joints are measurably slower. If fingers press
    against a thing at the limit, the hand never counts as closed.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        The same limit, which always counts as kept.
        """
        artifacts = super().build_artifacts()
        artifacts.observation = Scalar.const_true()
        return artifacts


@dataclass(eq=False, repr=False, kw_only=True)
class MoveGripperGently(MoveGripper):
    """
    Closes the fingers no faster than it is told.
    """

    def expand(self) -> None:
        """
        As in Giskard, with the other limit.
        """
        self.add_node(node=self._finger_goal())
        self.add_node(
            node=SpeedCap(
                connections=self.finger_connections,
                max_joint_velocity=self.max_joint_velocity,
            )
        )


@dataclass(eq=False, repr=False, kw_only=True)
class CloseGently(MoveFingersToWidthAction):
    """
    Closes the hand onto a width at the speed that was decided.
    """

    fastest: float
    """
    How fast the joints of the fingers may turn, in rad/s or m/s.
    """

    def create_goal(self) -> StatechartNode:
        """
        The goal of Coraplex, with the speed.
        """
        usual = super().create_goal()
        return MoveGripperGently(
            two_finger_gripper=usual.two_finger_gripper,
            width=usual.width,
            threshold=usual.threshold,
            tolerate_finger_stall=usual.tolerate_finger_stall,
            max_joint_velocity=self.fastest,
            name=usual.name,
        )


@dataclass(kw_only=True)
class CloseToWidthAsFastAsDecided(CloseFingersToObjectWidth):
    """
    As in Coraplex, with the speed that stands in the action.
    """

    def apply(self, *, plan_node: GraspingAction) -> None:
        """
        Leaves the closing to Coraplex if no speed was decided.
        """
        fastest = plan_node.max_grasp_closing_velocity
        if fastest is None:
            super().apply(plan_node=plan_node)
            return
        gentle = CloseGently(
            two_finger_gripper=plan_node.arm.end_effector,
            width=plan_node.grasp_candidate.width_along_closing_axis,
            squeeze=self.squeeze,
            fastest=fastest,
        )
        plan_node.statechart.replace(
            node=self.closing_step(plan_node=plan_node),
            replacement=plan_node.closing_step(closing_goal=gentle),
        )

    @classmethod
    def take_over(cls, *, executor: PhysicallySimulatedPlanExecutor) -> None:
        """
        Puts this in the place of what Coraplex does.
        """
        rewriting = executor.context.require_extension(extension_type=PlanRewriting)
        rewriting.transformations[:] = [
            cls(squeeze=each.squeeze)
            if isinstance(each, CloseFingersToObjectWidth)
            else each
            for each in rewriting.transformations
        ]
