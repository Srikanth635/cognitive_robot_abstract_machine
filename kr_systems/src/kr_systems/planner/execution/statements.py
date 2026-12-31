"""
Writes the statement for Coraplex that carries out one action of the frames.

It is written from the link to an action of CRAM (:mod:`kr_systems.planner.execution.skills`), and each
field is filled by what it can hold: a grasp with one that fits the hand, an arm with
one that is free or that holds what has to be held, a pose with a place that is free.
No action is named in here, and what is open stays open until the robot gets there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from kr_systems.coordinator.cram.reaching.keeping_clear import driving
from kr_systems.coordinator.cram.action.left_to_coraplex import (
    ArmsInTurn,
    SampledStanding,
    StandingToPutDown,
    StandingToReach,
    facing,
)
from coraplex.datastructures.enums import ReachFraction
from coraplex.plans.context_extensions import RobotAccess
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.base import Action, SequentialAction
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.core.navigation import (
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from giskardpy.motion_statechart.mixins import HasPositionThresholdParameter
from krrood.entity_query_language.factories import a, variable, variable_from
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    IsGraspable,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from typing_extensions import Any

from kr_systems.planner.exceptions import CannotBeStated
from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.goals.needs import IsHeld, SpotOn
from kr_systems.planner.execution.places import Places
from kr_systems.planner.execution.putting_down import ClosestGrasps, PosesByApproach
from kr_systems.planner.execution.skills import ActionField, CramAction, Skill, actions_of_cram

# %% going somewhere and doing something there


@dataclass(eq=False, repr=False, kw_only=True)
class GoAndDo(SequentialAction):
    """
    Goes to something and does something there, for what CRAM has no such action of its
    own.
    """

    navigate: PathPlanningNavigateAction
    """
    The way to where the robot stands.
    """

    face_and_look_at: FaceAndLookAtAction
    """
    The turn towards it and the look at it.
    """

    do: Action
    """
    What is done there.
    """

    def create_steps(self) -> list[Action]:
        return [self.navigate, self.face_and_look_at, self.do]


@dataclass(eq=False, repr=False, kw_only=True)
class CarryAndDo(SequentialAction):
    """
    The same for what is done with something in the hand, such as a tool.
    """

    carry: CarryAction
    """
    The way to where the robot stands, with the thing upright.
    """

    face_and_look_at: FaceAndLookAtAction
    """
    The turn towards what it is done to and the look at it.
    """

    do: Action
    """
    What is done there.
    """

    def create_steps(self) -> list[Action]:
        return [self.carry, self.face_and_look_at, self.do]


@dataclass(eq=False, repr=False, kw_only=True)
class DoAndLetGo(SequentialAction):
    """
    Does something and takes the arms back.

    Both are tried together, since moving a part of furniture also counts as done if a
    finger still touches it, and then the next step fails as soon as it begins.
    """

    do: Action
    """
    What is done.
    """

    let_go: ParkArmsAction
    """
    How the arms are taken back.
    """

    def create_steps(self) -> list[Action]:
        return [self.do, self.let_go]


def action_that_goes_there(*, action: CramAction) -> CramAction | None:
    """
    :return: The action of CRAM that goes somewhere, looks there and then does what this
        one does, if there is one.
    """
    on_the_way = (NavigateAction, CarryAction, FaceAndLookAtAction)
    for each in actions_of_cram().values():
        inner = [it for it in each.parts if action.kind in it.kinds]
        others = [it for it in each.fields if it.is_required and it not in inner]
        goes = any(it.holds(NavigateAction) or it.holds(CarryAction) for it in others)
        is_only_that = all(any(it.holds(way) for way in on_the_way) for it in others)
        if len(inner) == 1 and goes and is_only_that:
            return each
    return None


# %% one action


@dataclass(kw_only=True)
class LinkedAction:
    """
    An action of the frames, and what carries it out.
    """

    action: FrameAction
    """
    The action of the frames.
    """

    skill: Skill
    """
    The link to an action of CRAM.
    """

    destination: SpotOn | NamedSpot | HasRootBody | None = None
    """
    Where something is put, if it is somewhere else than the action says, such as when
    it could not be put there.
    """

    @property
    def cram(self) -> CramAction:
        """
        The action of CRAM.
        """
        return self.skill.cram

    @property
    def held(self) -> HasRootBody | None:
        """
        What the arm holds already when it begins.
        """
        for need in self.action.needed:
            if isinstance(need, IsHeld):
                return need.thing
        return None

    @property
    def place(self) -> SpotOn | NamedSpot | HasRootBody | None:
        """
        Where something is put.
        """
        return self.destination or self.action.destination

    def filler(self, *, own: ActionField) -> Any:
        """
        :return: What stands in a field: what plays its role, or the door or the drawer
            of it that is moved.
        """
        filler = self.action.fillers[self.skill.roles[own.name]]
        moved = self.action.moved_part
        if moved is not None and not isinstance(filler, IsGraspable):
            return moved
        return filler

    @property
    def suits(self) -> bool:
        """
        Whether the action of CRAM works with things like these, with furniture only if
        it can be moved, and with a pose only if something in the hand is put somewhere.
        """
        puts_down = self.held is not None and self.place is not None
        try:
            for own in self.cram.about:
                if own.name not in self.skill.roles:
                    continue
                if own.holds(Pose3Dimensional):
                    if not puts_down:
                        return False
                    continue
                filler = self.filler(own=own)
                if own.holds(GraspCandidate):
                    graspable_of(filler)
                else:
                    as_kind(filler=filler, own=own)
        except CannotBeStated:
            return False
        return True

    @property
    def things(self) -> dict[str, HasRootBody]:
        """
        What it is done with, by the field of the action of CRAM. Places are left out.
        """
        found = {}
        for own in self.cram.about:
            if own.name in self.skill.roles and not own.holds(Pose3Dimensional):
                filler = self.filler(own=own)
                found[own.name] = (
                    filler.carrier if isinstance(filler, SpotOn) else filler
                )
        return found


@dataclass(kw_only=True)
class StatementWriter:
    """
    Writes statements for one plan.
    """

    context: StatechartContext
    """
    The context of the plan that they run in.
    """

    places: Places
    """
    Finds where a thing can be put.
    """

    clearances: Mapping[str, float] = field(default_factory=dict)
    """
    How far the base stays away from furniture on its way, where there is room for that,
    in metres, by the name of the action of CRAM.
    """

    positions_for_things: int = 24
    """
    From how many positions each arm tries it with a loose thing.
    """

    positions_for_furniture: int = 40
    """
    From how many positions each arm tries it with a part of furniture, whose handle is
    reached from fewer sides.
    """

    most_candidates: int = 500
    """
    How many ways Coraplex tries at most.
    """

    def statement(self, *, linked: LinkedAction) -> Match[Action]:
        """
        :return: Going there and doing it, with whichever arm can.
        :raises CannotBeStated: If something in a role is not what the action of CRAM
            works with.
        """
        moves_furniture = linked.action.moved_part is not None
        standing = SampledStanding(
            context=self.context,
            amount=(
                self.positions_for_furniture
                if moves_furniture
                else self.positions_for_things
            ),
            decided_clearance=self.clearances.get(linked.cram.name, 0.0),
        )
        filled = _Filled(writer=self, linked=linked, standing=standing)
        statement = filled.whole()
        if moves_furniture:
            statement = self._and_let_go(statement=statement)
        return statement.limit(n=self.most_candidates)

    def _and_let_go(self, *, statement: Match[Action]) -> Match[DoAndLetGo]:
        """
        :return: The same, and then the arms are taken back.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        let_go = a(ParkArmsAction)(arms=robot.all_arms)
        return a(DoAndLetGo)(do=statement, let_go=let_go)

    def open_statement(self, *, linked: LinkedAction) -> Match[Action]:
        """
        :return: The same with everything open but the things and the places.
        """
        fields = {}
        for own in linked.cram.about:
            if own.name not in linked.skill.roles:
                continue
            if own.holds(Pose3Dimensional):
                places = self.places.of(thing=linked.held, destination=linked.place)
                poses = [pose for place in places for pose in place.poses]
                fields[own.name] = variable(Pose3Dimensional, domain=poses)
            elif own.holds(GraspCandidate):
                fields[own.name] = a(GraspCandidate)(
                    graspable=graspable_of(linked.filler(own=own)), grasp_pose=...
                )
            else:
                fields[own.name] = as_kind(filler=linked.filler(own=own), own=own)
        inner = a(linked.cram.kind)(**fields)
        whole = action_that_goes_there(action=linked.cram)
        if any(own.holds(Pose2Dimensional) for own in linked.cram.about):
            statement = inner
        elif whole is None:
            carries = linked.held is not None
            statement = a(CarryAndDo if carries else GoAndDo)(do=inner)
        else:
            (part,) = [it for it in whole.parts if linked.cram.kind in it.kinds]
            statement = a(whole.kind)(**{part.name: inner})
        if linked.action.moved_part is not None:
            statement = self._and_let_go(statement=statement)
        return statement.limit(n=self.most_candidates)


def graspable_of(filler: Any) -> IsGraspable:
    """
    :return: Where something is grasped: a door or a drawer at its handle, and a loose
        thing anywhere.
    :raises CannotBeStated: If it cannot be grasped.
    """
    if isinstance(filler, HasMovableJoint) and getattr(filler, "handle", None):
        return filler.handle
    if isinstance(filler, IsGraspable):
        return filler
    raise CannotBeStated(filler=filler, wanted=IsGraspable)


def as_kind(*, filler: Any, own: ActionField) -> Any:
    """
    :return: Something as a field can hold it: as what it is, or as its body.
    :raises CannotBeStated: If the field cannot hold it at all.
    """
    if isinstance(filler, SpotOn):
        filler = filler.carrier
    if isinstance(filler, own.kinds):
        return filler
    root = getattr(filler, "root", None)
    if isinstance(root, KinematicStructureEntity) and isinstance(root, own.kinds):
        return root
    raise CannotBeStated(filler=filler, wanted=own.kinds[0])


@dataclass(kw_only=True)
class _Filled:
    """
    The variables of one statement.
    """

    writer: StatementWriter
    """
    What writes it.
    """

    linked: LinkedAction
    """
    What it is for.
    """

    standing: SampledStanding
    """
    Where the robot can stand.
    """

    arm: Arm = field(init=False)
    """
    The variable for the arm.
    """

    position: Pose2Dimensional = field(init=False)
    """
    The variable for where the robot stands.
    """

    target: Pose3Dimensional = field(init=False)
    """
    What the robot turns to.
    """

    goal_pose: Pose3Dimensional | None = field(default=None, init=False)
    """
    The variable for how something stands in the end, if something is put down.
    """

    def __post_init__(self) -> None:
        turn = variable(int, domain=self.standing.turns)
        held, context = self.linked.held, self.writer.context
        place = None
        if self._puts_down:
            place = variable_from(
                self.writer.places.function(thing=held, destination=self.linked.place)
            )
        self.arm = variable_from(ArmsInTurn(turn=turn, context=context, holding=held))
        common = {"arm": self.arm, "turn": turn, "standing": self.standing}
        if place is not None:
            self.position = variable_from(
                StandingToPutDown(target=place.first_pose, thing=held, **common)
            )
            self.goal_pose = self.target = variable_from(
                PosesByApproach(
                    place=place,
                    thing=held,
                    arm=self.arm,
                    standing_position=self.position,
                )
            )
            return
        body = self._body_to_reach
        fraction = (
            ReachFraction.GRASPING
            if self.linked.action.moved_part is None
            else ReachFraction.ACCESSING
        )
        self.position = variable_from(
            StandingToReach(
                target=variable(Body, domain=[body]), reach_fraction=fraction, **common
            )
        )
        self.target = Pose3Dimensional(reference_frame=body)

    @property
    def _puts_down(self) -> bool:
        """
        Whether a pose is asked for that something in the hand gets.
        """
        return self.linked.held is not None and any(
            own.holds(Pose3Dimensional)
            and own.name in self.linked.skill.roles
            and self.linked.action.destination is not None
            for own in self.linked.cram.about
        )

    @property
    def _body_to_reach(self) -> Body:
        """
        What the arm reaches for: the first thing that is not in the hand already.
        """
        for own in self.linked.cram.about:
            if own.name not in self.linked.skill.roles:
                continue
            filler = self.linked.filler(own=own)
            if filler is self.linked.held:
                continue
            if own.holds(GraspCandidate):
                filler = graspable_of(filler)
            return (filler.carrier if isinstance(filler, SpotOn) else filler).root
        raise CannotBeStated(filler=self.linked.held, wanted=Body)

    def _value(self, *, own: ActionField) -> Any:
        """
        :return: What stands in a field.
        """
        if own.holds(Pose3Dimensional):
            return self.goal_pose if self.goal_pose is not None else self.target
        if own.holds(Pose2Dimensional):
            return self.position
        filler = self.linked.filler(own=own)
        if not own.holds(GraspCandidate):
            return as_kind(filler=filler, own=own)
        graspable = graspable_of(filler)
        if graspable is filler:
            grasps = ClosestGrasps(
                thing=graspable, arm=self.arm, standing_position=self.position
            )
        else:
            grasps = GraspsByCloseness(
                graspable=graspable, standing_position=self.position
            )
        return variable_from(grasps)

    @property
    def _precision(self) -> dict[str, float]:
        """
        How close to its goal a thing has to be before it is let go. CRAM lets go a few
        millimetres above a surface otherwise, and then does not count the thing as
        standing there. Half of the room is left for a thing that leans a bit.
        """
        if not issubclass(self.linked.cram.kind, HasPositionThresholdParameter):
            return {}
        room = SupportedBy.contact_tolerance - self.writer.places.lift
        return {"position_threshold": room / 2}

    def whole(self) -> Match[Action]:
        """
        :return: The whole statement.
        """
        cram = self.linked.cram
        fields = {
            own.name: self._value(own=own)
            for own in cram.about
            if own.name in self.linked.skill.roles
        }
        fields |= {own.name: self.arm for own in cram.fields if Arm in own.kinds}
        if self.goal_pose is not None:
            fields |= self._precision
        inner = a(cram.kind)(**fields)
        if any(own.holds(Pose2Dimensional) for own in cram.about):
            return inner
        whole = action_that_goes_there(action=cram)
        if whole is None:
            carries = self.linked.held is not None
            way = {"carry" if carries else "navigate": self._way(carries=carries)}
            return a(CarryAndDo if carries else GoAndDo)(
                **way, face_and_look_at=facing(self.target), do=inner
            )
        parts = {}
        for own in whole.parts:
            if cram.kind in own.kinds:
                parts[own.name] = inner
            elif own.holds(FaceAndLookAtAction):
                parts[own.name] = facing(self.target)
            else:
                parts[own.name] = self._way(carries=own.holds(CarryAction))
        return a(whole.kind)(**parts)

    def _way(
        self, *, carries: bool
    ) -> Match[PathPlanningNavigateAction] | Match[CarryAction]:
        """
        :param carries: Whether the arm holds something that stays upright meanwhile.
        :return: Going to where the robot stands.
        """
        way = driving(self.position, self.standing.clearance)
        if not carries:
            return way
        return a(CarryAction)(navigate=way, holding_arms=[self.arm])
