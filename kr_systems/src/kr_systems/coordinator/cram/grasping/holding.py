"""
How something is held: by which part, and from where the hand comes.

The coordinator chooses one of the ways that there are, and Coraplex works out the exact
grasp, the arm and where to stand for it. If it finds nothing, the second best is tried.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
from kr_systems.cram_interface.actions import MoveAndPickUpAction, PickUpAction
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.plans import GraspCloseness
from kr_systems.cram_interface.robots import Arm, HasTwoFingers
from kr_systems.cram_interface.statecharts import StatechartContext
from kr_systems.cram_interface.things import Handle, IsGraspable
from kr_systems.cram_interface.world import Body
from kr_systems import DOES_NOT_APPLY, Happening, Moment, NOT_KNOWN, ValueOf
from krrood.entity_query_language.factories import (
    a,
    entity,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.query.match import Match
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from typing_extensions import TYPE_CHECKING, Any, Iterator
from kr_systems.world.world_agent import (
    Approach,
    ApproachOf,
    CanReach,
    FitsBetweenFingers,
    GraspedPart,
    GraspsOn,
    HasRoomForHand,
    InTheWayOfHand,
    OpenHand,
    ReachesIntoContents,
    ShareOfOpeningCovered,
    WidthBetweenFingers,
    ROOM_UNDER_THE_HAND,
    open_hand_of,
)

from kr_systems.coordinator import Amount, Decision, Fact, Grade, OpenChoice, Option
from kr_systems.coordinator.cram.action.candidates import OptionsInTurn
from kr_systems.coordinator.cram.grasping.next_place import NextPlace
from kr_systems.coordinator.cram.reaching.hand_on_its_way import HandOnItsWay
from kr_systems.coordinator.cram.reaching.keeping_clear import driving
from kr_systems.coordinator.cram.action.left_to_coraplex import (
    SampledStanding,
    StandingToReach,
    facing,
    free_arms,
    try_often,
)
from kr_systems.coordinator.cram.systems.structures import (
    FingerInTheContents,
    FitsBetweenTheFingers,
    HandOverTheOpening,
    HasRoomForTheHand,
    IsWithinReach,
)

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


# %% one way of holding something


@dataclass(frozen=True, kw_only=True)
class WayOfHolding:
    """
    One way of holding a thing.
    """

    part: GraspedPart
    """
    Where on the thing the hand closes.
    """

    approach: Approach | None = None
    """
    From where the hand comes.

    None if any direction will do.
    """

    name: str
    """
    What it is called in the step.
    """

    words: str
    """
    What the hand does.
    """

    @property
    def can_lean(self) -> bool:
        """
        Whether the hand comes from above, so that it can also lean while it does.
        """
        is_from_above = self.approach is Approach.FROM_ABOVE
        return is_from_above or self.part is GraspedPart.RIM

    @classmethod
    def all_of_them(cls) -> list[WayOfHolding]:
        """
        :return: Every way that a gripper with two fingers can hold something.
        """
        return [
            cls(
                part=GraspedPart.HANDLE,
                name="by the handle",
                words="The fingers close around its handle.",
            ),
            cls(
                part=GraspedPart.RIM,
                name="at the rim",
                words="From above, one finger inside and one outside, the hand pinches "
                "the wall at its upper edge.",
            ),
            cls(
                part=GraspedPart.BODY,
                approach=Approach.FROM_THE_SIDE,
                name="around it, from the side",
                words="The hand comes level from the side, and the fingers close around "
                "the middle of it.",
            ),
            cls(
                part=GraspedPart.BODY,
                approach=Approach.FROM_ABOVE,
                name="around it, from above",
                words="The hand comes straight down, and the fingers close around the "
                "top of it.",
            ),
        ]


@dataclass(frozen=True, eq=False, kw_only=True)
class PossibleGrasp:
    """
    A grasp that a hand has room for.
    """

    arm: Arm
    """
    The arm that the hand is on.
    """

    grasp: GraspCandidate
    """
    The grasp.
    """

    lean: float = 0.0
    """
    How far the hand has to lean for it if it comes from above, in radians.
    """


@dataclass(frozen=True, eq=False, kw_only=True)
class OfferedWay:
    """
    A way of holding that Coraplex was given to try.
    """

    grasps: list[GraspCandidate]
    """
    The grasps that belong to it.
    """

    decision: Decision
    """
    The decision behind it.
    """


# %% the ways to choose from


@dataclass(kw_only=True)
class WaysOfHolding(OptionsInTurn):
    """
    The ways in which the thing of an action can be held, and what the world says of
    each.
    """

    leans: tuple[float, ...] = (0.0, np.pi / 8, np.pi / 4)
    """
    How far a hand from above may lean, in radians.

    It leans only as far as it has to for an arm to reach the thing with room around it.
    """

    next_place: NextPlace | None = field(default=None, init=False)
    """
    Where the thing goes next, if that is known and it can be turned in one way only.
    """

    offered: list[OfferedWay] = field(default_factory=list, init=False)
    """
    Everything that was offered so far.
    """

    _seen_at: Moment | None = field(default=None, init=False, repr=False)
    """
    When it was looked up what is possible.
    """

    _possible: dict[WayOfHolding, list[PossibleGrasp]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    By the way of holding, what was possible then.
    """

    @property
    def thing(self) -> IsGraspable:
        """
        What is held.
        """
        return self.one.thing

    @property
    def _stays_attached(self) -> bool:
        """
        Whether it is a part of something, such as the handle of a door, and is moved
        without being lifted off.
        """
        return Happening.LIFTED not in self.one.happens

    def _ask(self, *, question: Any) -> Any:
        """
        :return: What the world agent answers.
        """
        return self.one.world.ask(question, asked_by="coordinator").holds

    # %% the options

    def open_choice(self) -> OpenChoice:
        """
        :return: What is open. A way that the thing has no part for is not in it.
        """
        options = [
            Option(
                name=each.name,
                words=each.words,
                sort=each.name,
                thing=each,
                look=partial(self.look, way=each),
            )
            for each in WayOfHolding.all_of_them()
            if self.grasps(way=each)
        ]
        return OpenChoice(
            name=self.one.open,
            words="How it is held: by which part, and from where the hand comes. It has "
            "to suit the thing and what is in it, and what is done with it next. If the "
            "world does not allow the best way, the best of the others is taken.",
            options=options,
        )

    def all_grasps(self) -> list[GraspCandidate]:
        """
        :return: The grasps of all ways, whether or not a hand has room there.
        """
        return [
            grasp
            for each in WayOfHolding.all_of_them()
            for grasp in self.grasps(way=each)
        ]

    def grasps(self, *, way: WayOfHolding) -> list[GraspCandidate]:
        """
        :return: The grasps of a way, whether or not a hand has room there.
        """
        return [
            each
            for lean in self._leans_of(way=way)
            for each in self._grasps_at(way=way, lean=lean)
        ]

    def _grasps_at(self, *, way: WayOfHolding, lean: float) -> list[GraspCandidate]:
        """
        :param lean: How far the hand leans if it comes from above, in radians.
        :return: The grasps of a way with a hand that leans that far.
        """
        if self.one.listed is not None:
            return [each for each in self.one.listed if self._way_of(each) == way]
        on_part = self._ask(
            question=GraspsOn(
                thing=self.thing,
                part=way.part,
                above_the_bottom=self._room_for_the_hand,
                hands=tuple(self._hands),
                lean=lean,
            )
        )
        if way.approach is None or lean:
            return on_part
        grasp = variable(GraspCandidate, domain=on_part)
        comes_from = ApproachOf(grasp=grasp) == way.approach
        return self._ask(question=entity(grasp).where(comes_from))

    @property
    def _room_for_the_hand(self) -> float:
        """
        How far above its bottom a thing is held from the side at least, in m, so that
        the hand does not get to the table before the thing does.
        """
        below = [each.reach_below_grasp for each in self._hands]
        return max(below, default=0.0) + ROOM_UNDER_THE_HAND

    @property
    def _hands(self) -> list[OpenHand]:
        """
        The shapes of the hands that can take it.
        """
        hands = [each.end_effector for each in self.arms()]
        return [open_hand_of(each) for each in hands if isinstance(each, HasTwoFingers)]

    def _way_of(self, grasp: GraspCandidate) -> WayOfHolding:
        """
        :return: The way of holding that a grasp of the plan is closest to. What is
            narrow between the fingers although the thing is wide is its rim.
        """
        handle, rim, side, above = WayOfHolding.all_of_them()
        if isinstance(grasp.graspable, Handle):
            return handle
        if self._ask(question=ApproachOf(grasp=grasp)) == Approach.FROM_THE_SIDE:
            return side
        width = self._ask(question=WidthBetweenFingers(grasp=grasp))
        around = min(self.thing.root.combined_mesh.extents[:2])
        is_a_wall = width is not NOT_KNOWN and width < around / 2
        return rim if is_a_wall else above

    def arms(self) -> list[Arm]:
        """
        :return: The arm that the plan says, or else all that are free.
        """
        if self.one.arm_of_plan is not None:
            return [self.one.arm_of_plan]
        return self._ask(question=free_arms(self.one.context))

    def possible(self, *, way: WayOfHolding) -> list[PossibleGrasp]:
        """
        It is looked up again once something in the world has changed.

        A handle is always close to what it is attached to, so whether the hand gets
        there is left to Coraplex, which tries it.

        :return: Each grasp of a way with each arm that gets there from some place to
            stand, and whose hand has room for it.
        """
        now = self.one.world.moment
        if self._seen_at != now:
            self._seen_at, self._possible = now, {}
        if way not in self._possible:
            at_each_lean = (
                self._possible_at(way=way, lean=each)
                for each in self._leans_of(way=way)
            )
            self._possible[way] = next(filter(None, at_each_lean), [])
        return self._possible[way]

    def _leans_of(self, *, way: WayOfHolding) -> tuple[float, ...]:
        """
        :return: How far the hand may lean in a way, the least first.
        """
        is_listed = self.one.listed is not None
        return self.leans if way.can_lean and not is_listed else (0.0,)

    def _possible_at(self, *, way: WayOfHolding, lean: float) -> list[PossibleGrasp]:
        """
        :param lean: How far the hand leans, in radians.
        :return: What is possible of a way if the hand leans that far.
        """
        grasp = variable(GraspCandidate, domain=self._grasps_at(way=way, lean=lean))
        arm = variable(Arm, domain=self.arms())
        hand = arm.end_effector
        conditions = [FitsBetweenFingers(grasp=grasp, end_effector=hand)]
        if not self._stays_attached:
            conditions += [
                CanReach(grasp=grasp, arm=arm),
                HasRoomForHand(grasp=grasp, end_effector=hand),
            ]
        found = set_of(arm, grasp).where(*conditions)
        return [
            PossibleGrasp(arm=each[arm], grasp=each[grasp], lean=lean)
            for each in self._ask(question=found)
        ]

    def grasps_to_try(self, *, way: WayOfHolding, arm: Arm) -> list[GraspCandidate]:
        """
        :return: The possible grasps of a way with one arm, without those that could not
            put the thing down where it goes next, if there are others.
        """
        grasps = [each.grasp for each in self.possible(way=way) if each.arm is arm]
        if self.next_place is None or not grasps:
            return grasps
        lost_reach = self.lost_reach(way=way, arm=arm)
        return self.next_place.suitable(arm=arm, grasps=grasps, lost_reach=lost_reach)

    def lost_reach(self, *, way: WayOfHolding, arm: Arm) -> float:
        """
        :return: By how much an arm reaches less far along the floor than it is long
            with the grasp of a way that comes the least from above, in m.
        """
        hand = arm.end_effector
        length = np.linalg.norm(
            hand.tool_frame.global_transform.to_np()[:3, 3]
            - hand.root.global_transform.to_np()[:3, 3]
        )
        turned = self.thing.root.global_transform.to_np()[:3, :3]
        approaches = (
            turned @ each.grasp.grasp_pose.to_np()[:3, 0]
            for each in self.possible(way=way)
            if each.arm is arm
        )
        along_the_floor = (np.linalg.norm(each[:2]) for each in approaches)
        return float(length * (1 - max(along_the_floor, default=1.0)))

    # %% what the world says of them

    def look(self, *, way: WayOfHolding) -> list[Fact]:
        """
        :return: Whether a hand has room there, and what would become of the contents.
        """
        possible = self.possible(way=way)
        if not possible:
            return [self._why_not(way=way)]
        width = self._narrowest(grasps=[each.grasp for each in possible])
        room = "the open hand has room there"
        if self._stays_attached:
            room = "it is a part of what is moved with it"
        lean = np.degrees(possible[0].lean)
        if lean:
            room += f" if it leans {lean:.0f} degrees to the side"
        fits = Fact(
            words=f"{way.name}, what the fingers close on is {width * 1000:.0f} mm "
            f"thick, which the hand gets around, and {room}, so it can be held like that",
            option=way.name,
            what=FitsBetweenTheFingers(width=Amount(value=width, unit="m")),
        )
        contents = [
            self._finger_in_the_contents(way=way, possible=possible),
            self._hand_over_the_opening(way=way, possible=possible),
        ]
        return [fits, *(each for each in contents if each is not None)]

    def _narrowest(self, *, grasps: list[GraspCandidate]) -> float | None:
        """
        :return: How wide it is between the fingers where it is narrowest, in m. None if
            nobody can tell.
        """
        widths = [
            self._ask(question=WidthBetweenFingers(grasp=each)) for each in grasps
        ]
        return min((each for each in widths if each is not NOT_KNOWN), default=None)

    def _why_not(self, *, way: WayOfHolding) -> Fact:
        """
        :return: Why no hand can hold the thing in a way.
        """
        arms, grasps = self.arms(), self.grasps(way=way)
        if not arms:
            return Fact(
                words=f"{way.name} is not possible, since no hand is free",
                holds=False,
                option=way.name,
                what=HasRoomForTheHand(),
            )
        fitting = [
            (arm, each)
            for arm in arms
            for each in grasps
            if self._ask(
                question=FitsBetweenFingers(grasp=each, end_effector=arm.end_effector)
            )
            is True
        ]
        if not fitting:
            return self._too_wide(way=way, grasps=grasps, arms=arms)
        in_reach = [
            (arm, each)
            for arm, each in fitting
            if self._ask(question=CanReach(grasp=each, arm=arm))
        ]
        if not in_reach:
            return Fact(
                words=f"{way.name}, no arm can take it and lift it, wherever the robot "
                "stands, since its joints do not go that far",
                holds=False,
                option=way.name,
                what=IsWithinReach(),
            )
        met = {
            body.name.name
            for arm, each in in_reach
            for body in self._ask(
                question=InTheWayOfHand(grasp=each, end_effector=arm.end_effector)
            )
        }
        return Fact(
            words=f"{way.name}, the open hand would run into {', '.join(sorted(met))}",
            holds=False,
            option=way.name,
            what=HasRoomForTheHand(),
        )

    def _too_wide(
        self, *, way: WayOfHolding, grasps: list[GraspCandidate], arms: list[Arm]
    ) -> Fact:
        """
        :return: That no hand opens wide enough, or that nobody can tell.
        """
        width = self._narrowest(grasps=grasps)
        if width is None:
            return Fact(
                words=f"nobody can tell how wide it is {way.name}",
                holds=NOT_KNOWN,
                grade=Grade.NOT_SEEN,
                option=way.name,
                what=FitsBetweenTheFingers(),
            )
        hands = [each.end_effector for each in arms]
        if not all(isinstance(each, HasTwoFingers) for each in hands):
            return Fact(
                words=f"{way.name}, nobody can tell how far every free hand opens",
                holds=NOT_KNOWN,
                grade=Grade.NOT_SEEN,
                option=way.name,
                what=FitsBetweenTheFingers(width=Amount(value=width, unit="m")),
            )
        opening = max(each.separation_when_open for each in hands)
        return Fact(
            words=f"{way.name}, what the fingers close on is {width * 1000:.0f} mm "
            f"thick, and the hand opens {opening * 1000:.0f} mm, so it does not get around it",
            holds=False,
            option=way.name,
            what=FitsBetweenTheFingers(width=Amount(value=width, unit="m")),
        )

    def _finger_in_the_contents(
        self, *, way: WayOfHolding, possible: list[PossibleGrasp]
    ) -> Fact | None:
        """
        :return: Whether a finger would be in what is in the thing, whichever grasp is
            taken. None if the thing has no opening.
        """
        if self._share_covered(possible=possible) is None:
            return None
        answers = [
            self._ask(
                question=ReachesIntoContents(
                    grasp=each.grasp, end_effector=each.arm.end_effector
                )
            )
            for each in possible
        ]
        if False in answers:
            words, is_so = "no finger reaches into what is in it", False
        elif NOT_KNOWN in answers:
            words = "a finger reaches inside, and nobody has measured how full it is"
            is_so = None
        else:
            words, is_so = "a finger reaches into what is in it", True
        return Fact(
            words=f"{way.name}, {words}",
            grade=Grade.NOT_SEEN if is_so is None else Grade.MEASURED,
            option=way.name,
            what=FingerInTheContents(is_so=is_so),
        )

    def _hand_over_the_opening(
        self, *, way: WayOfHolding, possible: list[PossibleGrasp]
    ) -> Fact | None:
        """
        :return: How much of the opening is under the hand. None if there is none.
        """
        share = self._share_covered(possible=possible)
        if share is None:
            return None
        is_over = share >= 0.1
        if is_over:
            words = f"the hand is over {share:.0%} of its opening"
        else:
            words = "the hand leaves its opening free"
        return Fact(
            words=f"{way.name}, {words}",
            option=way.name,
            what=HandOverTheOpening(is_so=is_over),
        )

    def _share_covered(self, *, possible: list[PossibleGrasp]) -> float | None:
        """
        :return: The least of the opening that is under the hand. None if there is none.
        """
        shares = [
            self._ask(
                question=ShareOfOpeningCovered(
                    grasp=each.grasp, end_effector=each.arm.end_effector
                )
            )
            for each in possible
        ]
        return min(
            (each for each in shares if each is not DOES_NOT_APPLY), default=None
        )

    # %% one after the other

    def __iter__(self) -> Iterator[WayOfHolding]:
        """
        :return: How Coraplex is to hold the thing, the best way first.
        """
        for decision in self._decisions_in_turn():
            yield self.offer(decision=decision)

    def offer(self, *, decision: Decision) -> WayOfHolding:
        """
        :return: The way of holding that was decided on, once it is noted which grasps
            belong to it.
        """
        way = decision.chosen.thing
        grasps = [each.grasp for each in self.possible(way=way)]
        self.offered.append(OfferedWay(grasps=grasps, decision=decision))
        return way

    def take(self, *, grasp: GraspCandidate) -> Option | None:
        """
        What holds from now on is what Coraplex took.

        :param grasp: What stands in the field, which can also be in a copy of the
            world.
        :return: The option that it belongs to.
        """
        decision = self._decision_behind(grasp=grasp)
        if decision is None:
            return None
        self.one.step.decisions[self.one.open] = decision
        return decision.chosen

    def option_behind(self, *, grasp: GraspCandidate) -> Option | None:
        """
        :return: The option that a grasp belongs to. Nothing is changed by asking.
        """
        decision = self._decision_behind(grasp=grasp)
        return None if decision is None else decision.chosen

    def _decision_behind(self, *, grasp: GraspCandidate) -> Decision | None:
        """
        :return: The decision that a grasp was offered for.
        """
        pose = grasp.grasp_pose.to_np()
        return next(
            (
                offered.decision
                for offered in self.offered
                for each in offered.grasps
                if np.allclose(each.grasp_pose.to_np(), pose, atol=1e-6)
            ),
            None,
        )


# %% picking up


@dataclass(kw_only=True, eq=False)
class TurnsFor(ValueOf):
    """
    The numbers of the standing positions for one way of holding.

    It depends on the way so that all of them are tried before the next way is.
    """

    way: WayOfHolding
    """
    The way of holding.
    """

    standing: SampledStanding
    """
    Where the standing positions are from.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "way"

    def __call__(self) -> list[int]:
        return [*self.standing.turns]


@dataclass(kw_only=True, eq=False)
class ArmsWithRoom(ValueOf):
    """
    The arms whose hand has room to hold the thing in a way.

    It depends on the number of the standing position so that each arm is tried there.
    """

    way: WayOfHolding
    """
    The way of holding.
    """

    turn: int
    """
    The number of the standing position.
    """

    ways: WaysOfHolding
    """
    What tells which grasps are possible.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "way"

    def __call__(self) -> list[Arm]:
        found = (each.arm for each in self.ways.possible(way=self.way))
        return [*{each.id: each for each in found}.values()]


@dataclass(kw_only=True, eq=False)
class ClosestGrasps(ValueOf):
    """
    The possible grasps of one way of holding, the closest to the robot first.

    Coraplex ranks them, as ``GraspsByCloseness`` ranks all grasps of a thing.
    """

    way: WayOfHolding
    """
    The way of holding.
    """

    arm: Arm
    """
    The arm that takes it.
    """

    standing_position: Pose2Dimensional
    """
    Where the robot stands.
    """

    ways: WaysOfHolding
    """
    What tells which grasps are possible.
    """

    number_of_grasps: int = 2
    """
    How many of them are tried from there.
    """

    hand: HandOnItsWay | None = None
    """
    What tells which of them the arm reaches from there, if that is known.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "way"

    def __call__(self) -> list[GraspCandidate]:
        body = self.ways.thing.root
        world = body._world
        standing = world.transform(
            spatial_object=self.standing_position.pose, target_frame=world.root
        )
        possible = self.ways.grasps_to_try(way=self.way, arm=self.arm)
        if self.hand is not None:
            in_reach = self.hand.in_reach(
                arm=self.arm, grasps=possible, standing=self.standing_position
            )
            possible = in_reach or possible
        possible.sort(
            key=lambda each: GraspCloseness.from_grasp(
                grasp=each,
                world_T_object=body.global_transform.to_np(),
                world_P_standing=standing.to_np()[:, 3],
            )
        )
        return possible[: self.number_of_grasps]


@dataclass(kw_only=True, eq=False)
class StandingToGrasp(StandingToReach):
    """
    One sample of where the robot can stand to grasp something in one way.

    A hand that comes from above does not make the arm any longer along the floor, so
    the robot stands closer then.
    """

    way: WayOfHolding
    """
    The way of holding.
    """

    ways: WaysOfHolding
    """
    What tells which grasps are possible.
    """

    def _possible_grasps(self) -> list[GraspCandidate]:
        """
        Those of the way that was decided on.
        """
        return self.ways.grasps_to_try(way=self.way, arm=self.arm)

    def _lost_reach(self) -> float:
        """
        It is counted for the grasp that comes the least from above.
        """
        return self.ways.lost_reach(way=self.way, arm=self.arm)


def pick_up_as_decided(
    ways: WaysOfHolding,
    context: StatechartContext,
    positions_per_way: int = 40,
    clearance: float = 0.0,
) -> Match[MoveAndPickUpAction]:
    """
    :param ways: How the thing can be held, the best way first.
    :param positions_per_way: How many standing positions are tried before the next way
        is.
    :param clearance: As in :func:`~kr_systems.coordinator.cram.action.left_to_coraplex.pick_up_with_arm`.
    :return: The step that picks a thing up in the first of the ways that works.
    """
    thing = ways.thing
    standing = SampledStanding(
        context=context, amount=positions_per_way, decided_clearance=clearance
    )
    way = variable(WayOfHolding, domain=ways)
    turn = variable_from(TurnsFor(way=way, standing=standing))
    arm = variable_from(ArmsWithRoom(way=way, turn=turn, ways=ways))
    position = variable_from(
        StandingToGrasp(
            target=variable(Body, domain=[thing.root]),
            arm=arm,
            turn=turn,
            standing=standing,
            way=way,
            ways=ways,
        )
    )
    grasps = ClosestGrasps(way=way, arm=arm, standing_position=position, ways=ways)
    statement = a(MoveAndPickUpAction)(
        navigate=driving(position, standing.clearance),
        face_and_look_at=facing(Pose3Dimensional(reference_frame=thing.root)),
        pick_up=a(PickUpAction)(grasp_candidate=variable_from(grasps), arm=arm),
    )
    return try_often(statement)
