"""
Steps of a plan that say what is done with which thing, and leave the rest to CRAM.

Coraplex and the digital twin sample standing positions, places on a surface and grasps,
and Coraplex tries each in a copy of the world. In here is only what is open, and in
which order the samples are tried.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from coraplex.datastructures.enums import ReachFraction
from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.underspecified import ActionTrial, TrialBuilder
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.querying.predicates import GripperHolds
from coraplex.robot_plans.actions.base import Action, SequentialAction
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndOpenAction,
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from krrood.entity_query_language.factories import (
    a,
    entity,
    not_,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.query import Entity
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from more_itertools import roundrobin
from scipy.spatial.transform import Rotation
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.reasoning.robot_predicates import (
    is_gripper_holding_something,
)
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Handle
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from typing_extensions import Any, Callable, ClassVar, Iterable, Self

from kr_systems.coordinator.cram.exceptions import StandsOnNothingKnown
from kr_systems.coordinator.cram.reaching.hand_on_its_way import HandOnItsWay, does_arm_get_along
from kr_systems.coordinator.cram.reaching.keeping_clear import (
    ObstacleClearance,
    driving,
    has_room_for_the_base,
    is_there_a_way,
)
from kr_systems.coordinator.cram.reaching.room_for_the_base import (
    RoomForTheBase,
    does_the_base_stay,
)
from kr_systems.coordinator.cram.placing.setting_down import was_in_vain


# %% which arm


def free_arms(context: StatechartContext) -> Entity[Arm]:
    """
    :return: The query for the arms with nothing in their gripper.
    """
    robot = context.require_extension(extension_type=RobotAccess).robot
    arm = variable(Arm, domain=robot.all_arms)
    is_full = is_gripper_holding_something(arm.end_effector)
    return entity(arm).where(not_(is_full))


def arms_that_hold(thing: HasRootBody, context: StatechartContext) -> Entity[Arm]:
    """
    :return: The query for the arms with this thing in their gripper.
    """
    robot = context.require_extension(extension_type=RobotAccess).robot
    arm = variable(Arm, domain=robot.all_arms)
    holds = GripperHolds(end_effector=arm.end_effector, body=thing.root)
    return entity(arm).where(holds)


@dataclass(kw_only=True, eq=False)
class ArmsInTurn(SymbolicFunction):
    """
    The arms that come into question once the plan has got there, and not when it is
    written.

    It depends on the number of the sample only so that each arm is tried with it before
    the next sample, and not all samples with the first arm.
    """

    turn: int
    """
    The number of the sample.
    """

    context: StatechartContext
    """
    What knows the robot.
    """

    holding: HasRootBody | None = None
    """
    What the arm has to hold already.

    If nothing, its gripper has to be empty.
    """

    def __call__(self) -> list[Arm]:
        if self.holding is None:
            return free_arms(self.context).tolist()
        return arms_that_hold(self.holding, self.context).tolist()

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["turn"], function_class=cls
        )


# %% where to stand


@dataclass(frozen=True, kw_only=True)
class SamplingSituation:
    """
    What samples were drawn for.

    As long as it is the same, they still hold.
    """

    model_version: int
    """
    The version of what there is in the world.
    """

    state_version: int
    """
    The version of where everything in the world is.
    """

    target: bytes
    """
    Where the target is.
    """

    arm: str
    """
    The name of the arm.
    """

    reach_fraction: float
    """
    How far the arm may be stretched.
    """

    grasps: tuple[bytes, ...] = ()
    """
    The ways of taking hold that it was looked at for.
    """


@dataclass(kw_only=True, eq=False)
class SampledStanding:
    """
    The standing positions of Coraplex that the robot can drive to, and where the
    digital twin finds its base free.

    Those that leave room for the clearance come first, and otherwise it is the order of
    Coraplex. They are kept as long as the world stays as it is.
    """

    context: StatechartContext
    """
    What knows the world and the robot.
    """

    amount: int = 40
    """
    How many of them are tried for each arm.
    """

    sampled_for_each: int = 10
    """
    How many Coraplex samples for each that is tried, since many of them are blocked.
    """

    decided_clearance: float = 0.0
    """
    How much further than its radius the base is to stay away from obstacles, in m.
    """

    sampled_in_reach_for_each: int = 30
    """
    How many it samples where the joints are asked, since only few are left there
    beside something that is open. They are looked at one by one until there are enough.
    """

    enough_in_reach: int = 8
    """
    How many are enough for each arm where the joints are asked, since each is good.
    """

    parts_of_reach: tuple[float, ...] = (1.0, 0.6)
    """
    At which parts of the usual distance it is sampled where the joints are asked.
    """

    clearance: ObstacleClearance = field(init=False, repr=False)
    """
    How much of that there is room for.
    """

    room: RoomForTheBase = field(init=False, repr=False)
    """
    What tells where the base is left alone.
    """

    _kept: dict[SamplingSituation, list[Pose2Dimensional]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was sampled so far.
    """

    def __post_init__(self) -> None:
        """
        Has the digital twin asked in the same world.
        """
        self.clearance = ObstacleClearance(
            context=self.context, decided=self.decided_clearance
        )
        self.room = RoomForTheBase(context=self.context)

    def samples(
        self,
        *,
        target: Pose3Dimensional,
        arm: Arm,
        reach_fraction: float,
        lost_reach: float = 0.0,
        is_closest_first: bool = False,
    ) -> list[Pose2Dimensional]:
        """
        :param reach_fraction: How far the arm may be stretched.
        :param lost_reach: By how much the arm reaches less far than it is long, in m.
        :param is_closest_first: Whether the closest ones come first.
        :return: Where the robot can stand to reach the target.
        """
        length = float(arm.approximate_length())
        reach_fraction *= 1 - lost_reach / length
        world = self.context.world
        there = world.transform(spatial_object=target, target_frame=world.root).to_np()
        situation = SamplingSituation(
            model_version=world.get_world_model_manager().version,
            state_version=world.state.version,
            target=there.round(4).tobytes(),
            arm=arm.name,
            reach_fraction=reach_fraction,
        )
        if situation not in self._kept:
            location = ReachabilityLocation(
                target_pose=target,
                arm=arm,
                context=self.context,
                reach_fraction=reach_fraction,
                number_of_samples=self.sampled_for_each * self.amount,
            )
            near = (
                each
                for each in location
                if _distance_along_the_floor(each, there) <= length - lost_reach
            )
            if is_closest_first:
                near = sorted(
                    near, key=lambda each: _distance_along_the_floor(each, there)
                )
            position = variable(Pose2Dimensional, domain=[*near])
            stays = does_the_base_stay(room=self.room, position=position)
            free = self._free(position=position, conditions=[stays])
            free = free or self._free(position=position)
            self._kept[situation] = self.clearance.sort_by_room(positions=free)
        return self._kept[situation]

    def samples_in_reach(
        self,
        *,
        body: Body,
        arm: Arm,
        hand: HandOnItsWay,
        grasps: list[GraspCandidate],
        reach_fraction: float,
    ) -> list[Pose2Dimensional]:
        """
        Coraplex samples at one distance from where something is. What is low is only
        reached from closer, and what the hand moves along its joint may only be reached
        from where the robot stands well for the other end of the way. So it samples
        closer as well, and around both ends, and the joints tell which of these
        positions are good.

        :param body: What the hand takes hold of.
        :param hand: What tells where the hand goes.
        :param grasps: The ways of taking hold that are possible.
        :param reach_fraction: How far the arm may be stretched.
        :return: Where the robot can stand so that the arm gets along with at least one
            of the grasps; empty if that is known of no position.
        """
        ways = hand.ways(arm=arm, grasps=grasps)
        if not ways:
            return []
        world = self.context.world
        situation = SamplingSituation(
            model_version=world.get_world_model_manager().version,
            state_version=world.state.version,
            target=body.global_transform.to_np().round(4).tobytes(),
            arm=arm.name,
            reach_fraction=reach_fraction,
            grasps=tuple(each.grasp_pose.to_np().tobytes() for each in grasps),
        )
        if situation not in self._kept:
            ends = {
                at.pose_of(body=body).round(3).tobytes(): at.pose_of(body=body)
                for at in (ways[0][0], ways[0][-1])
            }
            sampled = [
                ReachabilityLocation(
                    target_pose=Pose3Dimensional.from_xyz_rpy(
                        x=end[0, 3],
                        y=end[1, 3],
                        z=end[2, 3],
                        reference_frame=world.root,
                    ),
                    arm=arm,
                    context=self.context,
                    reach_fraction=reach_fraction * part,
                    number_of_samples=self.sampled_in_reach_for_each
                    * self.amount
                    // (len(ends) * len(self.parts_of_reach)),
                )
                for end in ends.values()
                for part in self.parts_of_reach
            ]
            # whichever end it is sampled around, the robot turns to the thing itself
            here = body.global_transform.to_np()[:2, 3]
            turned = [
                _turned_to(position=each, target=here) for each in roundrobin(*sampled)
            ]
            position = variable(Pose2Dimensional, domain=turned)
            gets_along = does_arm_get_along(
                hand=hand, arm=arm, grasps=(*grasps,), position=position
            )
            enough = min(self.amount, self.enough_in_reach)
            stays = does_the_base_stay(room=self.room, position=position)
            # CRAM pushes the base away from things, and close to them it gets stuck
            free = self._free(
                position=position, conditions=[stays, gets_along], enough=enough
            ) or self._free(position=position, conditions=[gets_along], enough=enough)
            free.sort(key=lambda each: self.room.where(standing=each), reverse=True)
            self._kept[situation] = self.clearance.sort_by_room(positions=free)
        return self._kept[situation]

    def _free(
        self,
        *,
        position: Any,
        conditions: Iterable[Any] = (),
        enough: int | None = None,
    ) -> list[Pose2Dimensional]:
        """
        Samples around something in a cupboard also lie behind the wall that it stands
        at. They would take the place of those that the robot can drive to.

        :param position: The variable for the positions.
        :param conditions: What else has to hold of them.
        :param enough: How many are looked for; as many as are tried if left open.
        :return: The first of the positions that there is a way to, and where the base
            of the robot touches nothing.
        """
        is_free = has_room_for_the_base(clearance=self.clearance, position=position)
        has_way = is_there_a_way(clearance=self.clearance, position=position)
        # what takes longest to find out is asked last
        found = entity(position).where(has_way, *conditions, is_free)
        return found.limit(n=enough or self.amount).tolist()

    @property
    def turns(self) -> range:
        """
        The numbers of the samples.
        """
        return range(self.amount)


def _distance_along_the_floor(
    position: Pose2Dimensional, world_T_target: np.ndarray
) -> float:
    """
    :return: How far a standing position in the world is from a target, in m.
    """
    return float(np.linalg.norm(position.position.to_np()[:2] - world_T_target[:2, 3]))


def _turned_to(*, position: Pose2Dimensional, target: np.ndarray) -> Pose2Dimensional:
    """
    :param target: The x and y of something in the world.
    :return: The same position in the world, with the front of the robot towards that.
    """
    x, y = position.position.to_np()[:2]
    return Pose2Dimensional.from_xy_yaw(
        x=x,
        y=y,
        yaw=np.arctan2(target[1] - y, target[0] - x),
        reference_frame=position.reference_frame,
    )


@dataclass(kw_only=True, eq=False)
class StandingToReach(SymbolicFunction):
    """
    One sample of where the robot can stand to reach something with an arm, by its
    number.

    With the number as a variable of its own, each arm gets its turn with every sample.
    """

    target: Pose3Dimensional | Body
    """
    What is to be reached.
    """

    arm: Arm
    """
    The arm that reaches for it.
    """

    turn: int
    """
    The number of the sample.
    """

    standing: SampledStanding
    """
    Where the samples are from.
    """

    reach_fraction: float = ReachFraction.GRASPING
    """
    How far the arm may be stretched.
    """

    hand: HandOnItsWay | None = None
    """
    What tells where the hand goes from there, if that is known.
    """

    grasps: list[GraspCandidate] | None = None
    """
    How something can be taken hold of.
    """

    tries_out_of_reach: ClassVar[int] = 3
    """
    How many positions are still tried if the joints allow it from none that was looked
    at, so that it is known why it does not work.
    """

    is_closest_first: ClassVar[bool] = False
    """
    Whether the closest positions come first if reach is lost, and otherwise it is the
    order of Coraplex. Up close, the base has less room to turn.
    """

    def __call__(self) -> list[Pose2Dimensional]:
        in_reach = self._in_reach()
        if in_reach:
            return in_reach[self.turn : self.turn + 1]
        if self.hand is not None and self.turn >= self.tries_out_of_reach:
            return []
        target = self.target
        if isinstance(target, Body):
            target = Pose3Dimensional(reference_frame=target)
        lost_reach = self._lost_reach()
        samples = self.standing.samples(
            target=target,
            arm=self.arm,
            reach_fraction=self.reach_fraction,
            lost_reach=lost_reach,
            is_closest_first=self.is_closest_first and lost_reach > 0,
        )
        return samples[self.turn : self.turn + 1]

    def _in_reach(self) -> list[Pose2Dimensional]:
        """
        :return: The positions that the joints allow the action from; empty if nothing
            is known of the hand or if there are none.
        """
        grasps = self._possible_grasps()
        if self.hand is None or not grasps:
            return []
        return self.standing.samples_in_reach(
            body=self.target,
            arm=self.arm,
            hand=self.hand,
            grasps=grasps,
            reach_fraction=self.reach_fraction,
        )

    def _possible_grasps(self) -> list[GraspCandidate]:
        """
        :return: How the arm can take hold.
        """
        return self.grasps or []

    def _lost_reach(self) -> float:
        """
        :return: By how much the arm reaches less far than it is long, in m.
        """
        return 0.0

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["target"], fields["arm"], function_class=cls
        )


@dataclass(kw_only=True, eq=False)
class StandingToPutDown(StandingToReach):
    """
    One sample of where the robot can stand to put something down, or none if it became
    clear from another one that nothing stands there.

    A hand that points down does not make the arm any longer along the floor, so the
    robot stands closer with something that it holds from above.
    """

    is_closest_first: ClassVar[bool] = True

    thing: HasRootBody | None = None
    """
    What the arm holds.
    """

    def __call__(self) -> list[Pose2Dimensional]:
        """
        Like :meth:`StandingToReach.__call__`, but gives nothing for such a place.
        """
        if was_in_vain(place=self.target, context=self.standing.context):
            return []
        return super().__call__()

    def _lost_reach(self) -> float:
        """
        It is put down standing up, so its own frame says how the hand comes then.
        """
        if self.thing is None:
            return 0.0
        hand = self.arm.end_effector
        world_T_thing = self.thing.root.global_transform.to_np()
        world_V_hand = (
            hand.tool_frame.global_transform.to_np()[:3, 3]
            - hand.root.global_transform.to_np()[:3, 3]
        )
        thing_V_hand = world_T_thing[:3, :3].T @ world_V_hand
        return float(np.linalg.norm(thing_V_hand) - np.linalg.norm(thing_V_hand[:2]))


@dataclass(kw_only=True, eq=False)
class Turns(SymbolicFunction):
    """
    The numbers of the samples for one place.

    It depends on the place so that all of them are tried before the next place is.
    """

    place: Pose3Dimensional
    """
    The place.
    """

    standing: SampledStanding
    """
    Where the samples are from.
    """

    def __call__(self) -> list[int]:
        return [*self.standing.turns]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["place"], function_class=cls
        )


# %% where to put it


@dataclass(frozen=True, kw_only=True)
class WhereItStood:
    """
    Where a thing stands, asked of the digital twin before the thing is moved.
    """

    thing: HasRootBody
    """
    The thing.
    """

    surface: HasSupportingSurface
    """
    What it stands on.
    """

    pose: Pose3Dimensional
    """
    Where exactly, in the world.
    """

    @classmethod
    def from_thing(cls, *, thing: HasRootBody) -> Self:
        """
        :raises StandsOnNothingKnown: If it stands on nothing that the digital twin
            knows as a surface.
        """
        world = thing.root._world
        surface = variable(HasSupportingSurface, domain=world.semantic_annotations)
        carries = SupportedBy(supported=thing.root, supporting=surface.root)
        found = entity(surface).where(carries).tolist()
        if not found:
            raise StandsOnNothingKnown(thing_name=thing.root.name.name)
        world_T_thing = thing.root.global_transform.to_np().copy()
        pose = _pose_from_matrix(world_T_thing, world.root)
        return cls(thing=thing, surface=found[0], pose=pose)


@dataclass(kw_only=True, eq=False)
class ReachOfTheHand:
    """
    How far an arm has to reach to have a thing that it holds at some pose.

    It is measured to the wrist. A thing held from the side is then best turned so that
    the hand comes straight from the robot, and one held from above at its rim so that
    the hand is at the near side of the rim.
    """

    thing_T_wrist: np.ndarray
    """
    Where the hand begins, seen from the thing that it holds.
    """

    standing: np.ndarray
    """
    Where the robot stands, as x and y in the world.
    """

    @classmethod
    def from_holding(
        cls, *, thing: IsGraspable, arm: Arm, standing_position: Pose2Dimensional
    ) -> Self:
        """
        :param thing: What the arm holds.
        :param arm: The arm.
        :param standing_position: Where the robot is going to stand.
        """
        world = thing.root._world
        standing = world.transform(
            spatial_object=standing_position.pose, target_frame=world.root
        )
        world_T_wrist = arm.end_effector.root.global_transform.to_np()
        return cls(
            thing_T_wrist=np.linalg.inv(thing.root.global_transform.to_np())
            @ world_T_wrist,
            standing=standing.to_np()[:2, 3],
        )

    def distance(self, *, world_T_thing: np.ndarray) -> float:
        """
        :param world_T_thing: Where the thing is to be.
        :return: How far away the wrist is from the middle of the robot then, along the
            floor, in m.
        """
        wrist = world_T_thing @ self.thing_T_wrist
        return float(np.linalg.norm(wrist[:2, 3] - self.standing))


@dataclass(kw_only=True, eq=False)
class TurnedTowards(SymbolicFunction):
    """
    The same place, with the thing turned about its own axis as suits its grasp best
    from where the robot stands.

    Coraplex ranks them, as it ranks the grasps for picking up.
    """

    place: Pose3Dimensional
    """
    The place.
    """

    thing: IsGraspable
    """
    What is put there.
    """

    arm: Arm
    """
    The arm that holds it.
    """

    standing_position: Pose2Dimensional
    """
    Where the robot stands.
    """

    degrees_between: int = 15
    """
    How far apart the angles are that are compared.

    They go all the way round, since CRAM has no notion of a thing that looks the same
    from all sides.
    """

    def __call__(self) -> list[Pose3Dimensional]:
        reach = ReachOfTheHand.from_holding(
            thing=self.thing, arm=self.arm, standing_position=self.standing_position
        )
        best = min(self._turned(), key=lambda each: reach.distance(world_T_thing=each))
        return [_pose_from_matrix(best, self.place.reference_frame)]

    def _turned(self) -> list[np.ndarray]:
        """
        :return: The place with the thing turned each way round.
        """
        world_T_place = self.place.to_np()
        angles = np.radians(range(0, 360, self.degrees_between))
        return [
            world_T_place @ Pose3Dimensional.from_xyz_rpy(yaw=each).to_np()
            for each in angles
        ]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["place"], function_class=cls
        )


def _pose_from_matrix(
    matrix: np.ndarray, frame: KinematicStructureEntity
) -> Pose3Dimensional:
    """
    :param frame: What the matrix is relative to.
    :return: The pose that a homogeneous matrix stands for.
    """
    x, y, z = map(float, matrix[:3, 3])
    turned = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    quat_x, quat_y, quat_z, quat_w = map(float, turned)
    return Pose3Dimensional.from_xyz_quaternion(
        pos_x=x,
        pos_y=y,
        pos_z=z,
        quat_x=quat_x,
        quat_y=quat_y,
        quat_z=quat_z,
        quat_w=quat_w,
        reference_frame=frame,
    )


# %% parts of the steps


def facing(target: Pose3Dimensional) -> Match[FaceAndLookAtAction]:
    """
    :return: The step that turns the robot and its head to a target.
    """
    return a(FaceAndLookAtAction)(
        face_at=a(FaceAtAction)(look_target=target),
        look_at=a(LookAtAction)(look_target=target),
    )


def try_often(statement: Match, candidates: int = 500) -> Match:
    """
    :param candidates: How many candidates Coraplex may try for the step. There are
        enough for each arm to get its turn.
    :return: The step with that many candidates.
    """
    return statement.limit(n=candidates)


# %% picking up


def _pick_up(
    thing: IsGraspable, arm: Arm, turn: int, standing: SampledStanding
) -> Match[MoveAndPickUpAction]:
    """
    :param arm: The variable for the arm.
    :param turn: The variable for the number of the sample.
    :param standing: Where the samples are from.
    :return: The step that drives to a thing and picks it up.
    """
    target = variable(Body, domain=[thing.root])
    position = variable_from(
        StandingToReach(target=target, arm=arm, turn=turn, standing=standing)
    )
    grasps = GraspsByCloseness(
        graspable=thing, standing_position=position, number_of_grasps=3
    )
    return a(MoveAndPickUpAction)(
        navigate=driving(position, standing.clearance),
        face_and_look_at=facing(Pose3Dimensional(reference_frame=thing.root)),
        pick_up=a(PickUpAction)(grasp_candidate=variable_from(grasps), arm=arm),
    )


def pick_up_with_arm(
    arm: Arm, thing: IsGraspable, context: StatechartContext, clearance: float = 0.0
) -> Match[MoveAndPickUpAction]:
    """
    :param clearance: How much further than its radius the base is to stay away from
        obstacles, where there is room for that, in m.
    :return: The step that picks a thing up with an arm that is already chosen.
    """
    standing = SampledStanding(context=context, decided_clearance=clearance)
    chosen, turn = variable(Arm, domain=[arm]), variable(int, domain=standing.turns)
    return try_often(_pick_up(thing, chosen, turn, standing))


def pick_up_with_any_arm(
    thing: IsGraspable, context: StatechartContext, clearance: float = 0.0
) -> Match[MoveAndPickUpAction]:
    """
    :param clearance: As in :func:`pick_up_with_arm`.
    :return: The step that picks a thing up with whichever free arm can do it.
    """
    standing = SampledStanding(context=context, decided_clearance=clearance)
    turn = variable(int, domain=standing.turns)
    arm = variable_from(ArmsInTurn(turn=turn, context=context))
    return try_often(_pick_up(thing, arm, turn, standing))


# %% pouring


@dataclass(eq=False, repr=False, kw_only=True)
class CarryAndPour(SequentialAction):
    """
    Brings a thing somewhere and pours from it.
    """

    carry: CarryAction
    """
    How it is brought there.
    """

    pour: PouringAction
    """
    How it is poured.
    """

    def create_steps(self) -> list[Action]:
        return [self.carry, self.pour]


def pour_with_arm(
    arm: Arm,
    source: HasRootBody,
    target: Body,
    context: StatechartContext,
    clearance: float = 0.0,
) -> Match[CarryAndPour]:
    """
    :param source: What is poured from.
    :param target: What is poured into.
    :param clearance: As in :func:`pick_up_with_arm`.
    :return: The step that pours with the arm that holds the source.
    """
    standing = SampledStanding(context=context, decided_clearance=clearance)
    vessel, pouring_arm = variable(Body, domain=[target]), variable(Arm, domain=[arm])
    turn = variable(int, domain=standing.turns)
    position = variable_from(
        StandingToReach(target=vessel, arm=pouring_arm, turn=turn, standing=standing)
    )
    statement = a(CarryAndPour)(
        carry=a(CarryAction)(
            navigate=driving(position, standing.clearance), holding_arms=[pouring_arm]
        ),
        pour=a(PouringAction)(
            target_container=vessel, source_container=source, arm=pouring_arm
        ),
    )
    return try_often(statement)


# %% trying several steps before the first is done


@dataclass(kw_only=True)
class Rehearsal(TrialBuilder):
    """
    Steps that Coraplex does one after the other in its copy of the world, each with all
    its choices, before the first of them is done.

    Coraplex itself looks one step ahead, and they cannot be one statement either, since
    a :class:`PouringAction` reads how the thing is held as soon as it is planned.
    """

    steps: Callable[[StatechartContext], list[StatechartNode | Match]]
    """
    From a context, the steps for its world.
    """

    executor: PlanExecutor
    """
    What will do the steps in the end.
    """

    def build_for_trial(self, *, world: World) -> StatechartNode:
        extensions = [
            world.rebind_world_entities(obj=each)
            for each in self.executor.supplied_context_extensions
        ]
        context = StatechartContext.with_extensions(world=world, extensions=extensions)
        return Sequence(nodes=self.steps(context))

    def carry_over_conditions(self) -> None:
        """
        They are new, and have none.
        """

    def __str__(self) -> str:
        """
        :return: The rehearsal in words.
        """
        return "the rehearsal"

    def succeeds(self, *, trial: ActionTrial) -> bool:
        """
        :param trial: How Coraplex tries something.
        :return: Whether all steps can be done one after the other.
        """
        return trial.succeeds(rebuild=self)


# %% opening


@dataclass(eq=False, repr=False, kw_only=True)
class OpenAndLetGo(SequentialAction):
    """
    Opens something and takes the arms back.

    Both are tried together, since an :class:`OpenAction` alone also counts as done if a
    finger still touches the handle, and then the next step fails as soon as it begins.
    """

    open: MoveAndOpenAction
    """
    How it is opened.
    """

    let_go: ParkArmsAction
    """
    How the arms are taken back.
    """

    def create_steps(self) -> list[Action]:
        return [self.open, self.let_go]


def open_with_any_arm(
    handle: Handle, context: StatechartContext
) -> Match[OpenAndLetGo]:
    """
    :return: The step that opens what a handle belongs to, with whichever free arm can
        do it.
    """
    standing = SampledStanding(context=context)
    turn = variable(int, domain=standing.turns)
    arm = variable_from(ArmsInTurn(turn=turn, context=context))
    position = variable_from(
        StandingToReach(
            target=variable(Body, domain=[handle.root]),
            arm=arm,
            turn=turn,
            standing=standing,
            reach_fraction=ReachFraction.ACCESSING,
        )
    )
    grasps = GraspsByCloseness(graspable=handle, standing_position=position)
    opening = a(MoveAndOpenAction)(
        navigate=driving(position, standing.clearance),
        face_and_look_at=facing(Pose3Dimensional(reference_frame=handle.root)),
        open_container=a(OpenAction)(grasp_candidate=variable_from(grasps), arm=arm),
    )
    robot = context.require_extension(extension_type=RobotAccess).robot
    let_go = a(ParkArmsAction)(arms=robot.all_arms)
    return try_often(a(OpenAndLetGo)(open=opening, let_go=let_go))


# %% putting down


def put_down(
    thing: IsGraspable,
    places: Iterable[Pose3Dimensional],
    context: StatechartContext,
    positions_per_place: int = 40,
    clearance: float = 0.0,
) -> Match[MoveAndPlaceAction]:
    """
    :param places: Where it can go, the best first.
    :param positions_per_place: How many standing positions are tried before the next
        place is. Few are better if any place on the surface will do.
    :param clearance: As in :func:`pick_up_with_arm`.
    :return: The step that puts a thing down with the arm that holds it, at the first of
        the places that works.
    """
    standing = SampledStanding(
        context=context, amount=positions_per_place, decided_clearance=clearance
    )
    place = variable(Pose3Dimensional, domain=places)
    turn = variable_from(Turns(place=place, standing=standing))
    arm = variable_from(ArmsInTurn(turn=turn, context=context, holding=thing))
    position = variable_from(
        StandingToPutDown(
            target=place, arm=arm, turn=turn, standing=standing, thing=thing
        )
    )
    goal = variable_from(
        TurnedTowards(place=place, thing=thing, arm=arm, standing_position=position)
    )
    statement = a(MoveAndPlaceAction)(
        carry=a(CarryAction)(
            navigate=driving(position, standing.clearance), holding_arms=[arm]
        ),
        face_and_look_at=facing(goal),
        place=a(PlaceAction)(arm=arm, graspable=thing, goal_pose=goal),
    )
    return try_often(statement)
