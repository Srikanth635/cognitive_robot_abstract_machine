"""
How the open fields of an action are filled: which of them the coordinator decides, and
the pattern in which CRAM works out the coordinates for what was decided.

It is one way for every action. What a field holds, a grasp, a place, a thing or an arm,
says how it is filled, and what happens to the things says which of them is in the hand.
No action is named in here, nothing is chosen, and no coordinate is made up.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass, field

import numpy as np
from kr_systems.coordinator import Decision
from kr_systems.coordinator.cram import OneAction
from kr_systems.coordinator.cram.action.describing import field_type
from kr_systems.coordinator.cram.reaching.hand_on_its_way import HandOnItsWay
from kr_systems.coordinator.cram.grasping.holding import (
    ArmsWithRoom,
    ClosestGrasps,
    StandingToGrasp,
    TurnsFor,
    WayOfHolding,
)
from kr_systems.coordinator.cram.reaching.keeping_clear import driving
from kr_systems.coordinator.cram.action.left_to_coraplex import (
    SampledStanding,
    StandingToPutDown,
    StandingToReach,
    TurnedTowards,
    Turns,
    arms_that_hold,
    facing,
)
from kr_systems.coordinator.cram.grasping.next_place import NextPlace
from kr_systems.coordinator.cram.grasping.lifting_out import HighEnough, WallsAround
from kr_systems.cram_interface.actions import (
    Action,
    CarryAction,
    FaceAndLookAtAction,
    HasPlanarGoalPoseParameter,
)
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.plans import (
    ReachFraction,
    RobotAccess,
    StatementGrounding,
)
from kr_systems.cram_interface.robots import AbstractRobot, Arm
from kr_systems.cram_interface.statecharts import StatechartContext
from kr_systems.cram_interface.things import (
    Handle,
    HasMovableJoint,
    HasRootBody,
    IsGraspable,
)
from kr_systems.cram_interface.world import Body
from kr_systems import Happening
from krrood.entity_query_language.factories import a, entity, variable, variable_from
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from typing_extensions import Any, Self, Sequence
from kr_systems.careful_execution.what_happens import BOOK, fields_with_things, steps_in

from kr_systems.language_model_backend.exceptions import SeveralActionsInOne
from kr_systems.language_model_backend.listed_poses import ListedPlace, MostDirectPose
from kr_systems.language_model_backend.statements import (
    is_listed,
    patterns_in,
    stated_at,
    stated_values,
)

# %% one way for every action

IN_THE_HAND = frozenset({Happening.TAKEN, Happening.HELD})
"""
What tells that something is in the hand during an action.
"""


@dataclass(kw_only=True)
class Worked:
    """
    Where the hand works, and what stands in the fields of the action for that.
    """

    values: dict[str, Any]
    """
    What stands in the action, by the field.
    """

    arm: Any
    """
    The variable for the arm; none if the action has no field for one.
    """

    position: Any
    """
    The variable for where the robot stands.
    """

    standing: SampledStanding
    """
    Where that is sampled from.
    """

    target: Any
    """
    What the robot turns to and looks at.
    """


@dataclass(kw_only=True)
class Filling:
    """
    One statement, and how the action that it is about is filled.
    """

    whole: Match
    """
    The statement, which can wrap the action in others, such as the drive before it.
    """

    core: Match
    """
    The pattern of the action itself.
    """

    robot: AbstractRobot
    """
    The robot, in the world that the step is done in.
    """

    sampling_seed: int | None = 0
    """
    What CRAM samples standing positions with.
    """

    grasps_per_position: int = 2
    """
    How many grasps are tried from each position.
    """

    most_standing_positions: int = 24
    """
    From how many positions a grasp or a listed place is tried at most, with each arm.
    """

    followed_by: Self | None = field(default=None, repr=False)
    """
    What is done next with the same thing, if the plan says so.
    """

    context: StatechartContext = field(init=False)
    """
    What CRAM's samplers read the world and the robot from.
    """

    replaced: dict[int, Any] = field(default_factory=dict, init=False)
    """
    By the identity of an expression of the statement, what stands for it once it was
    put in order.
    """

    standings: list[SampledStanding] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Where the robot can stand for what was offered so far.
    """

    def __post_init__(self) -> None:
        """
        Gives CRAM's samplers the world of the robot.
        """
        self.context = StatechartContext.with_extensions(
            world=self.robot._world,
            extensions=[
                RobotAccess(robot=self.robot),
                StatementGrounding(sampling_seed=self.sampling_seed),
            ],
        )

    @classmethod
    def from_statement(cls, *, statement: Match, robot: AbstractRobot) -> Self | None:
        """
        :raises SeveralActionsInOne: If more than one action in it has to be decided.
        :return: The filling for a statement; none if it is about no thing that our
            systems could say something of.
        """
        found = [
            each
            for each in patterns_in(pattern=statement)
            if issubclass(each._type_, Action)
            and not steps_in(each._type_)
            and any(BOOK.of(each._type_).values())
        ]
        if len(found) > 1:
            raise SeveralActionsInOne(actions=[each._type_.__name__ for each in found])
        if not found and issubclass(statement._type_, Action):
            found = [statement]
        fillings = (cls(whole=statement, core=each, robot=robot) for each in found)
        return next((each for each in fillings if each.things), None)

    # %% what the action says

    @property
    def _stated(self) -> dict[str, Any]:
        """
        By the field, what the plan says of the action.
        """
        return stated_values(pattern=self.core)

    def _is_in_hand(self, *, name: str) -> bool:
        """
        :return: Whether what stands in a field is in the hand during the action.
        """
        return bool(BOOK.to(self.core._type_, name) & IN_THE_HAND)

    def _field_of(self, *, kind: type) -> str | None:
        """
        :return: The first field that the plan mentions or that has to be filled, and
            that holds something of a kind.
        """
        return next(
            (
                name
                for name in self._stated
                if field_type(self.core._type_, name) is kind
            ),
            None,
        )

    @property
    def _place_field(self) -> str | None:
        """
        The field for where something in the hand is put; none if nothing is.
        """
        is_put = BOOK.fields(self.core._type_, Happening.LET_GO) and not BOOK.fields(
            self.core._type_, Happening.TAKEN
        )
        return self._field_of(kind=Pose3Dimensional) if is_put else None

    @property
    def _grasp_field(self) -> str | None:
        """
        The field for how something is grasped; none if the action takes nothing.
        """
        return self._field_of(kind=GraspCandidate)

    @property
    def happens(self) -> frozenset[Happening]:
        """
        What happens to what the action is about.
        """
        return BOOK.to(self.core._type_, next(iter(self.things)))

    @property
    def lets_something_out(self) -> bool:
        """
        Whether something gets out of a vessel on purpose, so that a lower level in it
        is no damage.
        """
        return Happening.EMPTIED in self.happens

    # %% what the coordinator is told

    @functools.cached_property
    def things(self) -> dict[str, HasRootBody]:
        """
        What takes part, by the field.

        The first is what the action is about: what is in the hand, if that is said.
        """
        stated, found = self._stated, {}
        for name in fields_with_things(self.core._type_):
            thing = self._thing_behind(value=stated.get(name, ...))
            if thing is not None:
                found[name] = thing
        in_order = sorted(found, key=lambda name: not self._is_in_hand(name=name))
        return {name: found[name] for name in in_order}

    def _thing_behind(self, *, value: Any) -> HasRootBody | None:
        """
        :param value: What the plan says of a field.
        :return: The thing that it is about; none if that is not one thing.
        """
        if isinstance(value, Match):
            value = stated_values(pattern=value).get("graspable")
        elif is_listed(value=value) and self._is_grasp_listed(value=value):
            things = {each.graspable for each in entity(value).tolist()}
            value = things.pop() if len(things) == 1 else None
        elif isinstance(value, GraspCandidate):
            value = value.graspable
        if isinstance(value, HasRootBody):
            return value if isinstance(value, IsGraspable) else None
        return self._annotated(body=value) if isinstance(value, Body) else None

    @staticmethod
    def _is_grasp_listed(*, value: Any) -> bool:
        """
        :return: Whether a list has grasps in it.
        """
        listed = entity(value).tolist()
        return bool(listed) and all(isinstance(e, GraspCandidate) for e in listed)

    def _annotated(self, *, body: Body) -> IsGraspable | None:
        """
        :return: The thing that a body is.
        """
        things = self.robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        return next((each for each in things if each.root is body), None)

    @functools.cached_property
    def open_field(self) -> str | None:
        """
        The field that is chosen, if the plan does not say it: how something is grasped,
        where it is put, or else which other thing is used.
        """
        stated = self._stated
        grasp, place = self._grasp_field, self._place_field
        if grasp is not None:
            return None if self._is_given(grasp=stated[grasp]) else grasp
        if place is not None:
            return None if isinstance(stated[place], Pose3Dimensional) else place
        return next(
            (
                name
                for name in fields_with_things(self.core._type_)
                if name in stated
                and (stated[name] is ... or is_listed(value=stated[name]))
            ),
            None,
        )

    @staticmethod
    def _is_given(*, grasp: Any) -> bool:
        """
        :return: Whether the plan says itself how something is grasped.
        """
        if isinstance(grasp, Match):
            return stated_values(pattern=grasp).get("grasp_pose", ...) is not ...
        return isinstance(grasp, GraspCandidate)

    @property
    def intention(self) -> str:
        """
        What is wanted, in a few words.
        """
        name, happens = self.thing.root.name.name, self.happens
        if self._place_field is not None:
            if self.open_field is None:
                return f"Put the {name} where the plan says"
            if self.listed is not None:
                return f"Put the {name} at one of the places that the plan gives"
            return f"Put the {name} away"
        if Happening.EMPTIED in happens:
            where = "" if self.open_field is None else " into something that suits it"
            return f"Pour from the {name}{where}"
        if Happening.LIFTED in happens:
            return f"Take the {name}"
        if {Happening.TAKEN, Happening.HELD, Happening.LET_GO} <= happens:
            return f"Move what the {name} belongs to by the {name}, and let go again"
        if Happening.TAKEN in happens:
            return f"Take hold of the {name}"
        return f"Use the {name}"

    @property
    def thing(self) -> HasRootBody:
        """
        What the action is about.
        """
        return next(iter(self.things.values()))

    @property
    def drives_there(self) -> bool:
        """
        Whether the robot drives to where it does the action.
        """
        return self._path_of_position is not None

    @functools.cached_property
    def _path_of_position(self) -> str | None:
        """
        Where the standing position is in the whole statement; none if the robot stays
        where it is.
        """
        return _path_to_the_drive(action=self.whole._type_, pattern=self.whole)

    @property
    def arm(self) -> Arm | None:
        """
        The arm, if the plan names one.
        """
        stated = self._stated.get("arm", ...)
        return stated if isinstance(stated, Arm) else None

    @property
    def listed(self) -> list[Any] | None:
        """
        What the plan lists for the field that is chosen, if it lists something.
        """
        if self.open_field is None:
            return None
        stated = self._stated.get(self.open_field, ...)
        return entity(stated).tolist() if is_listed(value=stated) else None

    @property
    def first_place(self) -> Pose3Dimensional | None:
        """
        The first of the places that the plan lists, or the one that it gives, if
        something is put somewhere.
        """
        if self._place_field is None:
            return None
        stated = self._stated.get(self._place_field, ...)
        if isinstance(stated, Pose3Dimensional):
            return stated
        return next(iter(self.listed or []), None)

    # %% what stands around

    def around(self, *, nearby: float = 0.5) -> list[IsGraspable]:
        """
        :param nearby: How far away it may be, in m.
        :return: What stands near where the hand works, and could be knocked over.
        """
        place = self._where_the_hand_works()
        return [] if place is None else self._near(points=[place], nearby=nearby)

    def beside_the_places(self, *, nearby: float = 0.5) -> list[IsGraspable]:
        """
        :param nearby: How far away it may be, in m.
        :return: What stands near the places that the plan lists.
        """
        if self._place_field is None:
            return []
        world = self.robot._world
        places = ListedPlace.sorted_from(poses=self.listed or [], world=world)
        points = [self._point(pose=place.first_pose) for place in places]
        return self._near(points=points, nearby=nearby)

    def _point(self, *, pose: Pose3Dimensional) -> np.ndarray:
        """
        :return: Where a pose is in the world.
        """
        world = self.robot._world
        pose = world.transform(spatial_object=pose, target_frame=world.root)
        return pose.to_np()[:3, 3]

    def _near(
        self, *, points: Sequence[np.ndarray], nearby: float
    ) -> list[IsGraspable]:
        """
        :param points: Points in the world.
        :param nearby: How far away from the nearest of them it may be, in m.
        :return: What can be moved and stands there, apart from what takes part.
        """
        own = {each.root for each in self.things.values()}
        others = self.robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        return [
            each
            for each in others
            if each.root not in own
            and not isinstance(each, Handle | HasMovableJoint)
            and any(
                np.linalg.norm(each.root.global_transform.to_np()[:3, 3] - point)
                < nearby
                for point in points
            )
        ]

    def _where_the_hand_works(self) -> np.ndarray | None:
        """
        :return: Where that is in the world: at the place where something is put, or
            else at the thing that is not in the hand yet; none if it is not known yet.
        """
        place = self._place_field
        if place is not None:
            is_known = self.open_field != place
            return self._point(pose=self._stated[place]) if is_known else None
        there = [
            each
            for name, each in self.things.items()
            if Happening.HELD not in BOOK.to(self.core._type_, name)
        ]
        thing = there[0] if there else self.thing
        return thing.root.global_transform.to_np()[:3, 3]

    def one_action(self, **more: Any) -> OneAction:
        """
        :param more: The other fields of the action for the coordinator.
        :return: The action as the coordinator is asked about it.
        """
        return OneAction(
            context=self.context,
            action=self.core._type_,
            things=self.things,
            open=self.open_field,
            listed=self.listed,
            arm=self.arm,
            around=self.around(),
            beside_the_places=self.beside_the_places(),
            intention=self.intention,
            drives_there=self.drives_there,
            **more,
        )

    # %% the pattern

    def filled(self, *, one: OneAction, decision: Decision | None, share: int) -> Match:
        """
        :param one: The action, with everything decided.
        :param decision: What was chosen for the open field, if there is one.
        :param share: How many candidates are tried of it. The samples are spread over
            as many.
        :return: The whole statement, with CRAM's samplers for what was decided.
        """
        about = {"one": one, "decision": decision, "share": share}
        if self._place_field is not None:
            worked = self._at_a_place(**about)
        elif self._grasp_field is not None:
            worked = self._at_a_grasp(**about)
        else:
            worked = self._at_a_thing(**about)
        core = a(self.core._type_)(**worked.values, **self._speeds(one=one))
        return self._wrapped(pattern=self.whole, core=core, worked=worked)

    def _wrapped(self, *, pattern: Match, core: Match, worked: Worked) -> Match:
        """
        :param pattern: The statement, or a part of it that the action is in.
        :param core: The action with everything filled.
        :return: The action within the same other actions as in the statement. Those
            that bring the robot there, or turn it, are filled for it.
        """
        if pattern is self.core:
            return core
        stated, steps = stated_values(pattern=pattern), {}
        for name, kind in steps_in(pattern._type_).items():
            value = stated.get(name, ...)
            if isinstance(value, Match) and any(
                each is self.core for each in patterns_in(pattern=value)
            ):
                steps[name] = self._wrapped(pattern=value, core=core, worked=worked)
            elif issubclass(kind, FaceAndLookAtAction):
                steps[name] = facing(worked.target)
            elif issubclass(kind, HasPlanarGoalPoseParameter):
                steps[name] = driving(worked.position, worked.standing.clearance)
            elif issubclass(kind, CarryAction):
                drive = driving(worked.position, worked.standing.clearance)
                steps[name] = a(kind)(navigate=drive, holding_arms=[worked.arm])
            elif value is not ...:
                steps[name] = value
        return a(pattern._type_)(**steps)

    def _at_a_place(
        self, *, one: OneAction, decision: Decision | None, share: int
    ) -> Worked:
        """
        :return: What puts something from the hand somewhere.
        """
        name = self._place_field
        goal_stated, thing = self._stated[name], self.thing
        poses = [goal_stated]
        if decision is not None:
            poses = [*one.places.offer(decision=decision)]
        arm = self._arm(usual=self._arms_that_hold_something())
        if decision is None or self.listed is None:
            standing = self._standing(one=one, amount=max(3, math.isqrt(share)))
            place = variable(Pose3Dimensional, domain=poses)
            target, turn = place, variable_from(Turns(place=place, standing=standing))
        else:
            places = ListedPlace.sorted_from(poses=poses, world=self.robot._world)
            amount = min(self.most_standing_positions, share)
            standing = self._standing(one=one, amount=amount)
            place = variable(ListedPlace, domain=places)
            # it does not depend on the place, so that the places take turns
            target, turn = place.first_pose, variable(int, domain=standing.turns)
        position = self._position(
            usual=variable_from(
                StandingToPutDown(
                    target=target, arm=arm, turn=turn, standing=standing, thing=thing
                )
            ),
        )
        goal = place
        if decision is not None:
            turned = TurnedTowards if self.listed is None else MostDirectPose
            goal = variable_from(
                turned(place=place, thing=thing, arm=arm, standing_position=position)
            )
        if is_listed(value=goal_stated):
            self.replaced[id(goal_stated)] = goal
        return Worked(
            values=self._values(arm=arm, chosen={name: goal}),
            arm=arm,
            position=position,
            standing=standing,
            target=goal,
        )

    def _at_a_grasp(
        self, *, one: OneAction, decision: Decision | None, share: int
    ) -> Worked:
        """
        :return: What grasps something: a loose thing, or a handle.
        """
        name = self._grasp_field
        grasp_stated = self._stated[name]
        amount = share // self.grasps_per_position
        amount = max(4, min(self.most_standing_positions, amount))
        standing = self._standing(one=one, amount=amount)
        body = self.things[name].root
        reaching = {"target": variable(Body, domain=[body]), "standing": standing}
        hand = HandOnItsWay(
            context=self.context, action=self.core._type_, grasp_field=name
        )
        reaching["hand"] = hand
        if Happening.LIFTED not in self.happens:  # it is moved where it is attached
            reaching["reach_fraction"] = ReachFraction.ACCESSING
        if decision is None:
            arm = self._arm(usual=variable(Arm, domain=self.robot.all_arms))
            turn = variable(int, domain=standing.turns)
            stated = grasp_stated
            listed = entity(stated).tolist() if is_listed(value=stated) else [stated]
            reaching["grasps"] = variable(list, domain=[listed])
            position = self._position(
                usual=variable_from(StandingToReach(arm=arm, turn=turn, **reaching))
            )
            grasp = grasp_stated
        else:
            ways = one.ways_of_holding
            ways.next_place = self._next_place(body=body, standing=standing)
            way = variable(WayOfHolding, domain=[ways.offer(decision=decision)])
            turn = variable_from(TurnsFor(way=way, standing=standing))
            arm = self._arm(
                usual=variable_from(ArmsWithRoom(way=way, turn=turn, ways=ways))
            )
            position = self._position(
                usual=variable_from(
                    StandingToGrasp(arm=arm, turn=turn, way=way, ways=ways, **reaching)
                )
            )
            grasp = variable_from(
                ClosestGrasps(
                    way=way,
                    arm=arm,
                    standing_position=position,
                    ways=ways,
                    hand=hand,
                    number_of_grasps=(
                        self.grasps_per_position if self.drives_there else share
                    ),
                )
            )
            if is_listed(value=grasp_stated):
                self.replaced[id(grasp_stated)] = grasp
        return Worked(
            values=self._values(arm=arm, chosen={name: grasp})
            | self._lift(body=body, position=position),
            arm=arm,
            position=position,
            standing=standing,
            target=Pose3Dimensional(reference_frame=body),
        )

    def _next_place(self, *, body: Body, standing: SampledStanding) -> NextPlace | None:
        """
        :return: Where a thing goes next, or none if that is not known or if it can be
            turned there as it suits the hand.
        """
        if self.followed_by is None or self.followed_by.first_place is None:
            return None
        poses = self.followed_by.listed or [self.followed_by.first_place]
        first, *_ = ListedPlace.sorted_from(poses=poses, world=self.robot._world)
        if len(first.poses) > 1:
            return None
        return NextPlace(thing=body, pose=first.first_pose, standing=standing)

    def _at_a_thing(
        self, *, one: OneAction, decision: Decision | None, share: int
    ) -> Worked:
        """
        :return: What does something at a thing, mostly with another one in the hand.
        """
        chosen = {}
        if decision is not None:
            chosen = {self.open_field: one.candidates.offer(decision=decision)}
        arm = self._arm(usual=self._arms_that_hold_something())
        amount = min(self.most_standing_positions, share)
        standing = self._standing(one=one, amount=amount)
        body = self._body_to_reach(chosen=chosen)
        turn = variable(int, domain=standing.turns)
        position = self._position(
            usual=variable_from(
                StandingToReach(
                    target=variable(Body, domain=[body]),
                    arm=arm,
                    turn=turn,
                    standing=standing,
                )
            )
        )
        return Worked(
            values=self._values(arm=arm, chosen=chosen),
            arm=arm,
            position=position,
            standing=standing,
            target=Pose3Dimensional(reference_frame=body),
        )

    def _body_to_reach(self, *, chosen: dict[str, Any]) -> Body:
        """
        :param chosen: What was chosen, by the field.
        :return: What the robot stands before: the first thing that is not in the hand,
            or else the thing itself.
        """
        values = {**self._stated, **chosen}
        for name in fields_with_things(self.core._type_):
            value = values.get(name)
            if self._is_in_hand(name=name) or value is ... or value is None:
                continue
            if isinstance(value, HasRootBody):
                return value.root
            if isinstance(value, Body):
                return value
        return self.thing.root

    def _values(self, *, arm: Any, chosen: dict[str, Any]) -> dict[str, Any]:
        """
        :return: What stands in the action, by the field: what was chosen, the things
            that the plan says, and the arm, if the action has one.
        """
        said = {
            name: value
            for name, value in self._stated.items()
            if name in self.things and not isinstance(value, Match)
        }
        names = {each.name for each in dataclasses.fields(self.core._type_)}
        return said | chosen | ({"arm": arm} if "arm" in names else {})

    def _lift(self, *, body: Body, position: Any) -> dict[str, Any]:
        """
        :return: How far something is lifted if the plan leaves it open, so that it is
            above the wall between it and the robot, as in a drawer.
        """
        name = "retreat_distance"
        usual = {
            each.name: each.default for each in dataclasses.fields(self.core._type_)
        }
        lifts = Happening.LIFTED in self.happens and name in usual
        if not lifts or name in self._stated:
            return {}
        high_enough = HighEnough(
            standing_position=position,
            walls=WallsAround(body=body, robot=self.robot),
            usual=usual[name],
            next_place=self.followed_by and self.followed_by.first_place,
        )
        return {name: variable_from(high_enough)}

    def _arms_that_hold_something(self) -> Any:
        """
        :return: The variable for the arms that hold something that takes part, or else
            for all arms.
        """
        holding = [
            arm
            for name, each in self.things.items()
            if self._is_in_hand(name=name)
            for arm in arms_that_hold(each, self.context).tolist()
        ]
        if not holding and self._place_field is None:
            holding = self.robot.all_arms
        return variable(Arm, domain=holding)

    def options_by_value(self, *, one: OneAction, action: Action) -> Decision | None:
        """
        :param action: An action that the plan itself allows.
        :return: The decision for the option that stands in it, if one was offered.
        """
        value = vars(action)[self.open_field]
        if one.places is not None:
            return one.places._decision_behind(pose=value)
        if one.ways_of_holding is not None:
            return one.ways_of_holding._decision_behind(grasp=value)
        body = value.root if isinstance(value, HasRootBody) else value
        return one.candidates._decision_behind(body=body)

    def _arm(self, *, usual: Any) -> Any:
        """
        :param usual: What it is if the plan leaves it open.
        :return: The variable for the arm.
        """
        stated = self._stated.get("arm", ...)
        if stated is ...:
            return usual
        return stated if is_listed(value=stated) else variable(Arm, domain=[stated])

    def _position(self, *, usual: Any) -> Any:
        """
        :param usual: What it is if the plan leaves it open.
        :return: The variable for where the robot stands.
        """
        if self._path_of_position is None:
            here = Pose2Dimensional.from_pose(pose=self.robot.root.global_pose)
            return variable(Pose2Dimensional, domain=[here])
        stated = stated_at(pattern=self.whole, path=self._path_of_position)
        if stated is ...:
            return usual
        if is_listed(value=stated):
            return stated
        return variable(Pose2Dimensional, domain=[stated])

    def _standing(self, *, one: OneAction, amount: int) -> SampledStanding:
        """
        :return: Where CRAM finds that the robot can stand.
        """
        standing = SampledStanding(
            context=self.context,
            amount=max(amount, 1),
            decided_clearance=one.obstacle_clearance if self.drives_there else 0.0,
        )
        if self.drives_there:
            self.standings.append(standing)
        return standing

    def drive_as_decided(self, *, one: OneAction) -> None:
        """
        Has the robot stay as far away from obstacles as is decided by now, also for
        what is offered already.
        """
        for each in self.standings:
            each.clearance.decided = one.obstacle_clearance

    def _speeds(self, *, one: OneAction) -> dict[str, float]:
        """
        :return: The numbers that were decided and that the action has a field for.
        """
        names = {each.name for each in dataclasses.fields(self.core._type_)}
        return {
            name: number
            for name, number in one.numbers_decided.items()
            if name in names
        }


def _path_to_the_drive(
    *, action: type[Action], pattern: Match | None = None
) -> str | None:
    """
    :param action: An action that can consist of others.
    :param pattern: What is stated of it. A step that can be any action is the one that
        is stated there.
    :return: Where in it is said to where the robot drives, with dots between the
        fields; none if it does not drive anywhere.
    """
    if issubclass(action, HasPlanarGoalPoseParameter):
        return "planar_goal_pose"
    stated = {} if pattern is None else stated_values(pattern=pattern)
    for name, kind in steps_in(action).items():
        step = stated.get(name)
        if isinstance(step, Match):
            path = _path_to_the_drive(action=step._type_, pattern=step)
        else:
            path = _path_to_the_drive(action=kind)
        if path is not None:
            return f"{name}.{path}"
    return None
