"""
Sliding a thing over its support towards the support's nearest edge, with the closed
fingertips of a gripper pressed into it from above, so that part of it comes to stand
over the edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    SetGripperAction,
)
from coraplex.robot_plans.mixins import ReattachesBranches
from cramph.node import StatechartNode
from krrood_spatial_math.spatial_types import Point3, Pose, RotationMatrix, Vector3
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.grasp_measures import FingertipShape
from llm_reasoner.belief_state.support_edges import EdgeOfSupport, SupportEdgeFinder


# %% the slide
@dataclass(eq=False, repr=False, kw_only=True)
class SlideToTheEdgeAction(ReattachesBranches, SequentialAction):
    """
    Presses the closed fingertips of :attr:`arm` into :attr:`thing` from above and drags
    it towards the edge of its support nearest it, then lets go and lifts the gripper.
    """

    arm: Arm
    """
    The arm whose gripper drags the thing.
    """

    thing: IsGraspable
    """
    The thing dragged.
    """

    drag_distance: float
    """
    How far the thing is dragged towards the edge, in metres.
    """

    fingertip_clearance: float
    """
    How high above the support's top the ends of the closed fingertips are held while
    dragging, in metres.
    """

    grip_offset: float
    """
    How far from the thing's origin towards the edge the fingertips go down into it, in
    metres.
    """

    approach_height: float = 0.08
    """
    How high above the support's top the ends of the fingertips come in and are brought
    down from, in metres.
    """

    lift_height: float = 0.1
    """
    How high above the support's top the ends of the fingertips are lifted to once the
    thing is let go, in metres.
    """

    def create_steps(self) -> list[StatechartNode]:
        edge = SupportEdgeFinder(world=self.world).edge_nearest(body=self.thing.root)
        origin = self.thing.root.global_transform.to_np()[:2, 3]
        down_at = origin + self.grip_offset * edge.direction
        dragged_to = down_at + self.drag_distance * edge.direction
        return [
            SetGripperAction(
                gripper_configuration=self.arm.end_effector.default_configuration(
                    GripperState.CLOSE
                )
            ),
            self._move_to(edge=edge, at=down_at, height=self.approach_height),
            self._move_to(edge=edge, at=down_at, height=self.fingertip_clearance),
            *self.reattach(
                branch_root=self.thing.root, new_parent=self.arm.end_effector.tool_frame
            ),
            DragOverTheSupport(
                arm=self.arm,
                goal_pose=self._grasp_goal(
                    edge=edge, at=dragged_to, height=self.fingertip_clearance
                ),
                allow_gripper_collision=True,
                dragged=self.thing.root,
                support=edge.support,
            ),
            *self.reattach(branch_root=self.thing.root, new_parent=self.world.root),
            self._move_to(edge=edge, at=dragged_to, height=self.lift_height),
        ]

    def _move_to(
        self, *, edge: EdgeOfSupport, at: np.ndarray, height: float
    ) -> MoveManipulatorAction:
        """
        :return: The move putting the fingertips at the :meth:`_grasp_goal`.
        """
        return MoveManipulatorAction(
            arm=self.arm,
            goal_pose=self._grasp_goal(edge=edge, at=at, height=height),
            allow_gripper_collision=True,
        )

    def _grasp_goal(
        self, *, edge: EdgeOfSupport, at: np.ndarray, height: float
    ) -> Pose:
        """
        :param at: Where the fingertips go, x and y in the world.
        :param height: How high above the support's top their ends go.
        :return: The pose of the tool frame putting them there, the fingers pointing
            straight down and closing across the direction of the drag.
        """
        root = self.world.root
        reach = FingertipShape.from_gripper(
            gripper=self.arm.end_effector
        ).reach_beyond_meeting_point
        grasp_pose = Pose(
            position=Point3(
                float(at[0]),
                float(at[1]),
                edge.top_height + height + reach,
                reference_frame=root,
            ),
            orientation=RotationMatrix.from_vectors(
                x=Vector3(0.0, 0.0, -1.0, reference_frame=root),
                y=Vector3(
                    -float(edge.direction[1]),
                    float(edge.direction[0]),
                    0.0,
                    reference_frame=root,
                ),
                reference_frame=root,
            ).quaternion,
            reference_frame=root,
        )
        return self.arm.end_effector.tool_frame_goal_for_grasp(grasp_pose)


# %% the drag itself
@dataclass(eq=False, repr=False, kw_only=True)
class DragOverTheSupport(MoveManipulatorAction):
    """
    Moves the end effector of :attr:`arm` while the thing it drags slides over its
    support, which the two are allowed to touch.
    """

    dragged: Body
    """
    The body dragged.
    """

    support: Body
    """
    The body it slides over.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from :meth:`MoveManipulatorAction.create_temporary_collision_rules` in
        also allowing :attr:`dragged` to touch :attr:`support`.
        """
        return [
            *super().create_temporary_collision_rules(),
            AllowCollisionBetweenGroups(
                body_group_a=[self.dragged], body_group_b=[self.support]
            ),
        ]
