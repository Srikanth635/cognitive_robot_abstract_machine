"""
What can be said about a candidate from its poses alone, before it is tried.

Coraplex writes out where the hand goes to when it builds an action, whatever the action
is. From these poses it can be told whether the joints get there at all, and how close
the wrist comes to things when the hand is where it is to be. The first saves tries that
fail for sure. The second makes some possible: the robot keeps every link but its
fingers away from everything, also from what it takes hold of, and stops short of it.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import trimesh
from kr_systems.cram_interface.actions import (
    Action,
    DrivesBase,
    HasGraspApproach,
    MovesContainerByItsHandle,
)
from kr_systems.cram_interface.collisions import AvoidCollisionBetweenGroups
from kr_systems.cram_interface.motions import ArticulateGraspedMechanism, CartesianPose
from kr_systems.cram_interface.plans import (
    ConfigurationTransformation,
    PlanExecutor,
    PlanFailure,
    PlanRewriting,
    PlanTransformation,
)
from kr_systems.cram_interface.robots import AbstractRobot, Arm
from kr_systems.cram_interface.statecharts import StatechartNode
from kr_systems.cram_interface.things import IsGraspable
from kr_systems.cram_interface.world import (
    ActiveConnection1DOF,
    Body,
    KinematicStructureEntity,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from typing_extensions import Self

from kr_systems.world.world_agent import ThingsInHands
from kr_systems.world.world_agent.reach_of_an_arm import ReachOfAnArm, moved_by


@dataclass(kw_only=True)
class OutOfReach(PlanFailure):
    """
    Raised when the joints of an arm do not allow a pose that an action goes to.
    """

    arm: Arm
    """
    The arm.
    """

    joint: str | None
    """
    The joint that is at its limit, if there is one.
    """

    away: float
    """
    How far off the hand stays at best, in m.
    """

    number: int
    """
    Which of the poses of the action it is, from one.
    """

    def error_message(self) -> str:
        end = f", {self.joint} is at its limit" if self.joint else ""
        return (
            f"out of reach{end}: the hand stays {self.away:.2f} m away from pose "
            f"{self.number} of the action."
        )


@dataclass(kw_only=True)
class WristInTheWay(PlanFailure):
    """
    Raised when the wrist would be inside of something with the hand at its goal.
    """

    wrist: Body
    """
    The link of the wrist.
    """

    other: Body
    """
    What it would be in.
    """

    def error_message(self) -> str:
        names = str(self.wrist.name), str(self.other.name)
        return f"With the hand at its goal, {names} touch."


@dataclass(kw_only=True)
class HandInsideOfSomething(PlanFailure):
    """
    Raised when a part of the hand would be inside of something at its goal.
    """

    part: Body
    """
    The part of the hand.
    """

    other: Body
    """
    What it would be in.
    """

    depth: float
    """
    How deep, in m.
    """

    def error_message(self) -> str:
        names = str(self.part.name), str(self.other.name)
        return f"With the hand at its goal, {names} touch, {self.depth:.3f} m deep."


# %% where the hand goes


def is_below(*, frame: KinematicStructureEntity, top: KinematicStructureEntity) -> bool:
    """
    :return: Whether a frame is another one, or hangs on it.
    """
    while frame is not None and frame is not top:
        frame = frame.parent_kinematic_structure_entity
    return frame is top


@dataclass(frozen=True, kw_only=True)
class Stop:
    """
    One pose that the hand goes to.
    """

    node: StatechartNode
    """
    The motion that goes there.
    """

    arm: Arm
    """
    The arm.
    """

    world_T_hand: np.ndarray
    """
    Where the frame of the tool is then, in the world.
    """

    world_T_standing: np.ndarray
    """
    Where the robot stands then.
    """

    moved: dict[ActiveConnection1DOF, np.ndarray] = field(default_factory=dict)
    """
    For each joint that the hand has moved until then, what that does to everything that
    hangs on it, in the world.
    """

    def pose_of(self, *, body: Body) -> np.ndarray:
        """
        :return: Where something is then.
        """
        pose = body.global_transform.to_np()
        for joint, change in self.moved.items():
            if is_below(frame=body, top=joint.child):
                pose = change @ pose
        return pose


@dataclass(kw_only=True, eq=False)
class WhereTheHandGoes:
    """
    Reads from the motions of an action where the hand goes, one pose after the other.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    in_between: int = 2
    """
    In how many steps something is looked at that a hand moves along its joint.
    """

    def of(self, *, action: Action) -> Iterator[Stop]:
        """
        :param action: An action that Coraplex has written out.
        :return: The poses, as far as they are known before it runs. One that is given
            relative to the robot, or to what is in a hand, is not.
        """
        world = self.robot._world
        standing = self.robot.root.global_transform.to_np()
        moved: dict[ActiveConnection1DOF, np.ndarray] = {}
        last: Stop | None = None
        for node in [action, *action.descendants]:
            if isinstance(node, DrivesBase):
                standing = self._in_the_world(pose=node.planar_goal_pose.pose)
            elif isinstance(node, ArticulateGraspedMechanism):
                arm = self._arm_of(tip=node.tip_link)
                if arm is None or last is None:
                    continue
                joint = node.environment_link.get_first_parent_connection_of_type(
                    connection_type=ActiveConnection1DOF
                )
                for change in self._changes(joint=joint, goal=node.goal_position):
                    moved[joint] = change
                    yield Stop(
                        node=node,
                        arm=arm,
                        world_T_hand=change @ last.world_T_hand,
                        world_T_standing=standing,
                        moved={**moved},
                    )
            elif isinstance(node, CartesianPose):
                arm = self._arm_of(tip=node.kinematic_chain.tip)
                frame = node.goal_pose.reference_frame or world.root
                is_known = node.goal_pose.is_constant()
                if (
                    arm is None
                    or not is_known
                    or self._moves_with_the_robot(frame=frame)
                ):
                    continue
                hand = self._in_the_world(pose=node.goal_pose)
                for joint, change in moved.items():
                    if self._hangs_on(frame=frame, joint=joint):
                        hand = change @ hand
                last = Stop(
                    node=node,
                    arm=arm,
                    world_T_hand=hand,
                    world_T_standing=standing,
                    moved={**moved},
                )
                yield last

    def _in_the_world(self, *, pose: Pose3Dimensional) -> np.ndarray:
        """
        :return: A pose in the world, as a matrix.
        """
        world = self.robot._world
        return world.transform(spatial_object=pose, target_frame=world.root).to_np()

    def _arm_of(self, *, tip: KinematicStructureEntity) -> Arm | None:
        """
        :return: The arm whose tool frame this is, if it is one.
        """
        arms = self.robot.all_arms
        return next((x for x in arms if x.end_effector.tool_frame is tip), None)

    def _moves_with_the_robot(self, *, frame: KinematicStructureEntity) -> bool:
        """
        :return: Whether something is a part of the robot, or in its hand.
        """
        return is_below(frame=frame, top=self.robot.root)

    def _hangs_on(
        self, *, frame: KinematicStructureEntity, joint: ActiveConnection1DOF
    ) -> bool:
        """
        :return: Whether something moves with a joint.
        """
        return is_below(frame=frame, top=joint.child)

    def _changes(
        self, *, joint: ActiveConnection1DOF, goal: float
    ) -> Iterator[np.ndarray]:
        """
        :return: How something that hangs on a joint moves in the world, from where it
            is now to each step of the way.
        """
        limits = joint.dof.limits
        goal = float(np.clip(goal, limits.lower.position, limits.upper.position))
        now = float(joint.position)
        world_T_before = (
            joint.parent.global_transform.to_np()
            @ joint.parent_T_connection_expression.to_np()
        )
        for part in np.linspace(0, 1, self.in_between + 1)[1:]:
            at = now + part * (goal - now)
            change = moved_by(joint=joint, at=at) @ np.linalg.inv(
                moved_by(joint=joint, at=now)
            )
            yield world_T_before @ change @ np.linalg.inv(world_T_before)


# %% joining a plan


@dataclass(kw_only=True)
class ReachBeforeTrying(PlanTransformation[Action]):
    """
    Has every action of a plan looked at when it is written out.

    A candidate that is only tried is passed over if the joints do not allow it. In the
    plan itself it is left to the motion, since other actions may come before.
    """

    closest: float = 0.002
    """
    How close the wrist comes to something at least, in m.
    """

    share_of_the_room: float = 0.7
    """
    How much of the room between the wrist and a thing is kept on the way there.
    """

    deepest: float = 0.015
    """
    How deep the hand may be inside of something, in m.

    Coraplex lets it touch what is around, however deep. If no way of holding a thing
    keeps to that, as with a knife that lies flat on a table, the least deep one is
    still tried.
    """

    _least_deep: dict[tuple, float] = field(default_factory=dict, repr=False)
    """
    For a hand and a thing at its place, how deep the hand is inside of something at
    least, whichever way it holds it.
    """

    _plans: list[weakref.ref] = field(default_factory=list, repr=False)
    """
    The worlds of the plans themselves.

    Every other one is a copy for a try.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan.
        """
        return self

    def join(self, *, executor: PlanExecutor) -> None:
        """
        Joins the plan of an executor and everything that it tries, once each.
        """
        self._plans.append(weakref.ref(executor.context.world))
        supplied = executor.supplied_context_extensions
        found = [each for each in supplied if isinstance(each, PlanRewriting)]
        rewriting = executor.context.get_extension(extension_type=PlanRewriting)
        for each in (rewriting, *found):
            if each is not None and all(x is not self for x in each.transformations):
                each.transformations += [BackOffPastTheHandle(), self]

    def is_applicable(self, *, plan_node: Action) -> bool:
        return not any(isinstance(each, Action) for each in plan_node.path)

    def apply(self, *, plan_node: Action) -> None:
        """
        :raises OutOfReach: If it is only tried, and an arm does not get to a pose.
        :raises WristInTheWay: If it is only tried, and the wrist has no room there.
        """
        robot = plan_node.robot
        stops = [*WhereTheHandGoes(robot=robot).of(action=plan_node)]
        actions = (x for x in plan_node.statechart.nodes if isinstance(x, Action))
        is_first = all(plan_node in (x, *x.path) for x in [*actions][:1])
        is_copy = all(each() is not plan_node.world for each in self._plans)
        is_tried = is_first and is_copy
        if not is_tried:
            self._make_room(stops=stops, robot=robot, is_tried=False)
            return
        taken = {
            each.grasp_candidate.graspable.root: each.grasp_candidate.graspable
            for each in [plan_node, *plan_node.descendants]
            if getattr(each, "grasp_candidate", None) is not None
        }
        self._make_room(stops=stops, robot=robot, is_tried=True)
        self._check(stops=stops, robot=robot)
        self._look_at_the_hands(stops=stops, robot=robot, taken=[*taken.values()])

    def look_for_room(
        self, *, stops: list[Stop], robot: AbstractRobot, taken: list[IsGraspable]
    ) -> None:
        """
        :param stops: Where the hand goes, wherever the robot stands.
        :param taken: What the hand takes hold of.
        :raises WristInTheWay: If the wrist has no room at one of them.
        :raises HandInsideOfSomething: If the hand has none.
        """
        self._make_room(stops=stops, robot=robot, is_tried=True)
        self._look_at_the_hands(stops=stops, robot=robot, taken=taken)

    def _look_at_the_hands(
        self, *, stops: list[Stop], robot: AbstractRobot, taken: list[IsGraspable]
    ) -> None:
        """
        Looks at the hand at each of its poses.
        """
        for each in stops:
            self._look_at_the_hand(stop=each, robot=robot, taken=taken)

    @staticmethod
    def _check(*, stops: list[Stop], robot: AbstractRobot) -> None:
        """
        Looks at the poses that one arm goes to from one place, one after the other.
        """
        series: dict[tuple, list[int]] = {}
        for number, each in enumerate(stops):
            key = each.arm.name, each.world_T_standing.tobytes()
            series.setdefault(key, []).append(number)
        for numbers in series.values():
            first = stops[numbers[0]]
            found = ReachOfAnArm(robot=robot, arm=first.arm).along_matrices(
                goals=[stops[each].world_T_hand for each in numbers],
                stands=first.world_T_standing,
            )
            last = found[-1]
            if not last.succeeds:
                raise OutOfReach(
                    arm=first.arm,
                    joint=last.at_its_limit,
                    away=last.position_error,
                    number=numbers[len(found) - 1] + 1,
                )

    def _look_at_the_hand(
        self, *, stop: Stop, robot: AbstractRobot, taken: list[IsGraspable]
    ) -> None:
        """
        :param taken: What the hand takes hold of.
        :raises HandInsideOfSomething: If a part of the hand is inside of anything else.
        """
        held = [each.root for each in taken]
        part, other, depth = self._deepest_at(stop=stop, robot=robot, held=held)
        if depth <= self.deepest:
            return
        arm = stop.arm
        least = [self._least(thing=x, arm=arm, robot=robot) for x in taken]
        if depth > max(self.deepest, *least, 0.0) + 0.001:
            raise HandInsideOfSomething(part=part, other=other, depth=depth)

    def _least(self, *, thing: IsGraspable, arm: Arm, robot: AbstractRobot) -> float:
        """
        :return: How deep the hand is inside of something at least when it holds a thing
            where that is now, in m.
        """
        hand, world = arm.end_effector, robot._world
        at = thing.root.global_transform.to_np()
        key = arm.name, thing.root.id, at.round(3).tobytes()
        if key not in self._least_deep:
            depths = []
            for each in thing.grasp_candidates():
                goal = hand.tool_frame_goal_for_grasp(grasp_pose=each.grasp_pose)
                goal = world.transform(spatial_object=goal, target_frame=world.root)
                stop = Stop(
                    node=None,
                    arm=arm,
                    world_T_hand=goal.to_np(),
                    world_T_standing=robot.root.global_transform.to_np(),
                )
                found = self._deepest_at(stop=stop, robot=robot, held=[thing.root])
                depths.append(found[-1])
            self._least_deep[key] = min(depths, default=0.0)
        return self._least_deep[key]

    def _deepest_at(
        self, *, stop: Stop, robot: AbstractRobot, held: list[Body]
    ) -> tuple[Body | None, Body | None, float]:
        """
        :return: Which part of the hand is deepest inside of what, and how deep, in m.
        """
        hand = stop.arm.end_effector
        tool_T_world = np.linalg.inv(hand.tool_frame.global_transform.to_np())
        others = [
            each
            for each in robot._world.bodies_with_collision
            if each not in held and not is_below(frame=each, top=robot.root)
        ]
        deepest = None, None, 0.0
        for part in hand.bodies_with_collision:
            points, _ = trimesh.sample.sample_surface(part.combined_mesh, 1000, seed=0)
            points = trimesh.transform_points(
                points,
                stop.world_T_hand @ tool_T_world @ part.global_transform.to_np(),
            )
            for other in others:
                depth = self._depth(points=points, body=other, at=stop)
                if depth > deepest[-1]:
                    deepest = part, other, depth
        return deepest

    @staticmethod
    def _depth(*, points: np.ndarray, body: Body, at: Stop) -> float:
        """
        :return: How deep the deepest of some points is inside of something, in m.
        """
        shape = body.combined_mesh
        seen = trimesh.transform_points(points, np.linalg.inv(at.pose_of(body=body)))
        low, high = shape.bounds
        seen = seen[((seen > low) & (seen < high)).all(axis=1)]
        if not len(seen) or not shape.is_watertight:
            return 0.0
        seen = seen[shape.contains(seen)]
        if not len(seen):
            return 0.0
        _, away, _ = trimesh.proximity.closest_point(shape, seen)
        return float(away.max())

    def room_at_the_wrist(
        self, *, stop: Stop, robot: AbstractRobot, held: Body
    ) -> float:
        """
        :param held: What the hand holds then.
        :return: How far the links right behind the hand are from the nearest thing, in
            m. Infinite if nothing is close.
        """
        close = self._close_to_the_wrist(stop=stop, robot=robot)
        return min(
            (room for _, other, room in close if other is not held), default=np.inf
        )

    def _make_room(
        self, *, stops: list[Stop], robot: AbstractRobot, is_tried: bool
    ) -> None:
        """
        Lets the wrist come as close to things as it has to with the hand at its goals,
        and no closer.

        Actions inside each other are in force together. So there is one distance for
        each pair, whichever of them goes there, since CRAM refuses rules that would
        depend on which came first.
        """
        manager = robot._world.collision_manager
        least: dict[tuple[Body, Body], float] = {}
        makes_room: dict[tuple[Body, Body], list[Action]] = {}
        for stop in stops:
            action = self._that_makes_room(node=stop.node)
            for wrist, other, room in self._close_to_the_wrist(stop=stop, robot=robot):
                try:
                    usual = manager.get_buffer_zone_distance(body_a=wrist, body_b=other)
                except ValueError:
                    continue  # no rule keeps them apart
                if room >= usual:
                    continue
                if room <= self.closest:
                    if is_tried:
                        raise WristInTheWay(wrist=wrist, other=other)
                    continue
                pair = wrist, other
                kept = max(room * self.share_of_the_room, self.closest)
                least[pair] = min(kept, least.get(pair, kept))
                actions = makes_room.setdefault(pair, [])
                if action is not None and all(each is not action for each in actions):
                    actions.append(action)
        for (wrist, other), actions in makes_room.items():
            for each in actions:
                each.temporary_collision_rules.append(
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=least[wrist, other],
                        body_group_a=[wrist],
                        body_group_b=[other],
                    )
                )

    @staticmethod
    def _that_makes_room(*, node: StatechartNode) -> Action | None:
        """
        :return: The nearest action around a motion that has rules of its own, since
            only such a one puts any in force.
        """
        return next(
            (
                each
                for each in node.path
                if isinstance(each, Action) and each.temporary_collision_rules
            ),
            None,
        )

    @staticmethod
    def _close_to_the_wrist(
        *, stop: Stop, robot: AbstractRobot, nearby: float = 0.15
    ) -> Iterator[tuple[Body, Body, float]]:
        """
        :param nearby: How far away it may be, in m.
        :return: What is close to the links right behind the hand, which are where the
            hand is, however the other joints stand; and how far it is.
        """
        world, hand = robot._world, stop.arm.end_effector
        tool = hand.tool_frame
        own = {*robot.bodies_with_collision, *ThingsInHands(robot=robot)()}
        tool_T_world = np.linalg.inv(tool.global_transform.to_np())
        for wrist in links_behind_the_hand(arm=stop.arm, robot=robot):
            shape = wrist.combined_mesh.copy()
            shape.apply_transform(
                stop.world_T_hand @ tool_T_world @ wrist.global_transform.to_np()
            )
            looking = trimesh.collision.CollisionManager()
            looking.add_object("wrist", shape)
            for other in world.bodies_with_collision:
                if other in own or is_below(frame=other, top=robot.root):
                    continue
                pose = stop.pose_of(body=other)
                corners = trimesh.transform_points(
                    trimesh.bounds.corners(other.combined_mesh.bounds), pose
                )
                low, high = corners.min(axis=0), corners.max(axis=0)
                gap = np.maximum(low - shape.bounds[1], shape.bounds[0] - high)
                if np.linalg.norm(np.maximum(gap, 0)) > nearby:
                    continue
                room = looking.min_distance_single(other.combined_mesh, pose)
                if room < nearby:
                    yield wrist, other, float(room)


@dataclass(kw_only=True)
class BackOffPastTheHandle(ConfigurationTransformation[MovesContainerByItsHandle]):
    """
    Has a hand that lets go of a handle back off until its fingers are past it.

    Coraplex takes it back by a fixed distance from the furniture. Long fingers are
    still beside a handle that sticks out then, and touch it as soon as the arm moves.
    """

    room: float = 0.02
    """
    How far the fingers are from the handle afterwards, in m.
    """

    def is_applicable(self, *, plan_node: MovesContainerByItsHandle) -> bool:
        return True

    def apply(self, *, plan_node: MovesContainerByItsHandle) -> None:
        grasp = plan_node.grasp_candidate
        hand, handle = plan_node.arm.end_effector, grasp.graspable.root
        goal = hand.tool_frame_goal_for_grasp(grasp_pose=grasp.grasp_pose).to_np()
        # both along the way that the hand came, seen from where it takes hold
        grasp_T_handle = np.linalg.inv(grasp.grasp_pose.to_np())
        grasp_T_hand = (
            grasp_T_handle
            @ goal
            @ np.linalg.inv(hand.tool_frame.global_transform.to_np())
        )
        tips = max(
            trimesh.transform_points(
                each.combined_mesh.vertices,
                grasp_T_hand @ each.global_transform.to_np(),
            )[:, 0].max()
            for each in hand.bodies_with_collision
        )
        front = trimesh.transform_points(handle.combined_mesh.vertices, grasp_T_handle)[
            :, 0
        ].min()
        outside = HasGraspApproach.distance_to_boundary(
            body=plan_node.mechanism.child, reference_T_grasp=grasp.grasp_pose
        )
        plan_node.release_clearance = max(
            plan_node.release_clearance, float(tips - front) + self.room - outside
        )


def links_behind_the_hand(*, arm: Arm, robot: AbstractRobot) -> list[Body]:
    """
    :return: The links that no joint is between and the frame of the tool, and that do
        not belong to the hand.
    """
    world, tool = robot._world, arm.end_effector.tool_frame
    top = tool
    for each in reversed(world.compute_chain_of_connections(root=robot.root, tip=tool)):
        if isinstance(each, ActiveConnection1DOF):
            break
        top = each.parent
    hand = {*arm.end_effector.bodies_with_collision}
    found, following = [], [top]
    while following:
        body = following.pop()
        if isinstance(body, Body) and body.has_collision() and body not in hand:
            found.append(body)
        following += [
            each.child
            for each in world.get_connections_of_branch(root=body)
            if each.parent is body and not isinstance(each, ActiveConnection1DOF)
        ]
    return [each for each in found if each in {*robot.bodies_with_collision}]
