"""
Ways of doing an action more carefully that ``coraplex-comparison`` and
``sensorimotor-for-coraplex`` have helpers for. Most of these ask a system themselves
whether they are needed. In here that is taken from them, since it is decided from what
all systems say, see :meth:`~kr_systems.coordinator.step.Step.settle`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

from kr_systems.careful_execution import care_settings
from kr_systems.cram_interface.actions import (
    Action,
    FaceAndLookAtAction,
    PathPlanningNavigateAction,
    PlaceAction,
    PouringAction,
    TransportAction,
)
from kr_systems.cram_interface.motions import DefaultCruiseVelocity, DefaultWeights
from kr_systems.cram_interface.plans import PlanTransformation
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.statecharts import Parallel
from kr_systems.cram_interface.things import HasFillLevel, IsGraspable
from kr_systems.careful_execution.fill_to_level import FULL
from kr_systems import Happening
from krrood.patterns.called_positionally import called_positionally
from kr_systems.careful_execution.leeway import MARGINS, Leeway
from kr_systems.knowledge_systems.properties.digital_twin import Properties
from kr_systems.careful_execution.release_on_contact import contact_before_letting_go
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from typing_extensions import TYPE_CHECKING, Any, Mapping, Self, Sequence
from kr_systems.careful_execution.turn_upright_after_pouring import (
    TurnUprightAfterPouring,
)
from kr_systems.careful_execution.what_happens import steps_in

from kr_systems.coordinator import Coordinator, OpenNumber, OpenWay
from kr_systems.coordinator.cram.reaching.reach_before_trying import ReachBeforeTrying
from kr_systems.coordinator.cram.action.describing import described
from kr_systems.coordinator.cram.reaching.keeping_away import KeepApart, LetTheArmDown
from kr_systems.coordinator.cram.reaching.looking_along_the_way import LookAlongTheWay
from kr_systems.coordinator.cram.action.measuring import Observable
from kr_systems.coordinator.cram.placing.pouring import StopTiltingAtTheLevel
from kr_systems.coordinator.cram.placing.setting_down import OpenOnlyIfItStands
from kr_systems.coordinator.cram.placing.touching import SeenInTheTwin, SenseOfTouch

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


class WayName(StrEnum):
    """
    The names of the ways.
    """

    STOP_AT_THE_LEVEL = "stop_at_the_level"
    LET_GO_ONLY_ON_CONTACT = "let_go_only_on_contact"
    KEEP_UPRIGHT = "keep_upright"
    KEEP_AWAY_FROM_OTHERS = "keep_away_from_others"


class NumberName(StrEnum):
    """
    The names of the numbers that are no field of an action in Coraplex.
    """

    TURNING_SPEED = "turning_speed"
    """
    How fast the hand turns while it pours.
    """

    LEVEL_TO_STOP_AT = "level_to_stop_at"
    """
    How full the vessel is to be in the end.
    """

    DISTANCE_TO_KEEP = "distance_to_keep"
    """
    How far away the hand stays from others.
    """

    OBSTACLE_CLEARANCE = "obstacle_clearance"
    """
    How much further than its radius the base stays away from obstacles.

    It is a field of the drive in Coraplex, and not of what is done after it.
    """


# %% what the helpers share


@dataclass(kw_only=True, eq=False)
class Helpers:
    """
    What the helpers share: the systems that they read values from, how far their
    margins may give way, and what they report.
    """

    properties: Properties = field(default_factory=Properties)
    """
    What the things are like.
    """

    flanagan: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    """
    How a movement goes.
    """

    leeway: Leeway = field(default_factory=Leeway)
    """
    How far the margins may give way.
    """

    touch: SenseOfTouch = field(default_factory=SeenInTheTwin)
    """
    What tells whether a thing stands on something.
    """

    applied: list[care_settings.Applied] = field(default_factory=list)
    """
    What was done carefully.
    """

    put_down: list[Any] = field(default_factory=list)
    """
    How putting down went.
    """

    poured: list[Any] = field(default_factory=list)
    """
    How pouring went.
    """

    look_along_the_way: LookAlongTheWay = field(default_factory=LookAlongTheWay)
    """
    What looks whether the arms, and what they hold, get past everything on a drive.
    """

    reach_before_trying: ReachBeforeTrying = field(default_factory=ReachBeforeTrying)
    """
    What looks whether an arm gets to every pose of a candidate, and gives the wrist the
    room that it needs there.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    @classmethod
    def from_coordinator(cls, *, coordinator: Coordinator) -> Self:
        """
        :return: Helpers that read values from the same systems that the coordinator
            asks.
        """
        read = {"properties", "flanagan"}
        experts = coordinator.experts
        return cls(**{each.name: each.system for each in experts if each.name in read})

    @property
    def care(self) -> dict[str, Any]:
        """
        What the helpers of ``care_settings`` are made with.
        """
        return {
            "properties": self.properties,
            "report": self.applied,
            "leeway": self.leeway,
        }


@dataclass(kw_only=True, eq=False)
class AtMost(Leeway):
    """
    The margins that all share, but no distance larger than the one that was decided.
    """

    shared: Leeway
    """
    The margins that all share.
    """

    distance: float
    """
    The distance that was decided, in m.
    """

    def __post_init__(self) -> None:
        """
        What was changed is noted together with the margins that all share.
        """
        self.changed = self.shared.changed

    def __repr__(self) -> str:
        """
        :return: The distance in words.
        """
        return f"at most {self.distance:g} m"

    def __getitem__(self, margin: str) -> float:
        """
        :return: How large a margin is, which is no more than what was decided.
        """
        kept = self.shared[margin]
        return min(kept, self.distance) if margin in ("distance", "loose") else kept

    @called_positionally
    def keeps(self, guard: str) -> bool:
        """
        :return: Whether a guard is kept, as with the margins that all share.
        """
        return self.shared.keeps(guard)


# %% the helpers, for the action that was decided on


@dataclass(kw_only=True)
class ForThisAction:
    """
    Comes before a helper, and says that it is needed just where it was decided.
    """

    one: OneAction = field(repr=False)
    """
    The action.
    """

    way: WayName
    """
    What has to be decided for it.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: Action) -> bool:
        """
        :return: Whether it was decided for the action.
        """
        return (
            self.one.adds(way=self.way)
            and self.one.is_meant(node=plan_node)
            and self.can_be_done(action=plan_node)
        )

    def can_be_done(self, *, action: Action) -> bool:
        """
        :return: Whether the helper can do it for an action.
        """
        return True

    def apply(self, *, plan_node: Action) -> None:
        """
        Applies the helper, and notes that it was added.
        """
        super().apply(plan_node=plan_node)
        done = {self.way: True, **self.used_numbers(action=plan_node)}
        self.one.note(action=plan_node, done=done)

    def used_numbers(self, *, action: Action) -> dict[str, float]:
        """
        :return: The numbers that it really went by.
        """
        return {}


@dataclass(kw_only=True)
class Upright(ForThisAction, care_settings.KeepUprightWhileMoving):
    """
    Keeps what is held upright.
    """

    way: WayName = WayName.KEEP_UPRIGHT
    """
    What has to be decided for it.
    """

    def can_be_done(self, *, action: Action) -> bool:
        """
        :return: Whether the helper can do it for the action.
        """
        return self.leeway.keeps("upright")


@dataclass(kw_only=True)
class UprightInBetween(care_settings.KeepUprightInsteadOfParking):
    """
    Does not park the arm that holds the thing before it is carried on.
    """

    one: OneAction = field(repr=False)
    """
    The action that puts the thing down.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: TransportAction) -> bool:
        """
        :return: Whether it was decided for the action.
        """
        thing, _ = self._held(plan_node)
        is_same = thing.root.name == self.one.thing.root.name
        return is_same and self.one.adds(way=WayName.KEEP_UPRIGHT)


def meant_step(*, one: OneAction, whole: Action) -> Action | None:
    """
    :param whole: An action that can consist of others.
    :return: The step in it that was decided about; none if it is not there.
    """
    steps = (getattr(whole, name) for name in steps_in(type(whole)))
    return next((each for each in steps if one.is_meant(node=each)), None)


@dataclass(kw_only=True)
class UprightWhileTurning(PlanTransformation[Action]):
    """
    Keeps what is held upright while the robot turns to the place after the drive.

    CRAM keeps it upright during the drive and :class:`Upright` in the action itself.
    In between nothing holds the arm, so keeping away from the furniture pushes it aside
    and tilts what it holds.
    """

    one: OneAction = field(repr=False)
    """
    The action that is done there with what is held.
    """

    leeway: Leeway
    """
    How much of what was decided is kept just now.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: Action) -> bool:
        """
        :return: Whether it was decided for the action that comes after the turn.
        """
        return (
            self.one.adds(way=WayName.KEEP_UPRIGHT)
            and self.leeway.keeps("upright")
            and self._turn(whole=plan_node) is not None
            and meant_step(one=self.one, whole=plan_node) is not None
        )

    @staticmethod
    def _turn(*, whole: Action) -> FaceAndLookAtAction | None:
        """
        :return: The turn among the steps of an action.
        """
        steps = (getattr(whole, name) for name in steps_in(type(whole)))
        return next((e for e in steps if isinstance(e, FaceAndLookAtAction)), None)

    def apply(self, *, plan_node: Action) -> None:
        """
        Have it kept upright beside the turn, as firmly as while it is put down.
        """
        weight = (
            DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE
            if self.leeway["upright"]
            else DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE
        )
        turn = self._turn(whole=plan_node)
        step = meant_step(one=self.one, whole=plan_node)
        both = Parallel(nodes=[turn])
        turn.statechart.replace(node=turn, replacement=both)
        both.add_node(
            node=care_settings.KeepThisUpright(
                body=self.one.thing_in(node=step).root,
                root_link=plan_node.world.root,
                end_effector=step.arm.end_effector,
                weight=weight.value,
            )
        )


@dataclass(kw_only=True)
class LettingDown(LetTheArmDown):
    """
    Lets the arm get closer to the table, just where something is put down.
    """

    one: OneAction = field(repr=False)
    """
    The action.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: Action) -> bool:
        """
        :return: Whether it is the action that was decided about.
        """
        return self.one.is_meant(node=plan_node) and super().is_applicable(
            plan_node=plan_node
        )


@dataclass(kw_only=True)
class OthersUpright(PlanTransformation[Action]):
    """
    Keeps what another hand holds upright while something is done with this one, if it
    could spill. That is so whatever is done: a full cup is not to be tilted while the
    other hand opens a door either.

    It never keeps the action from getting done.
    """

    one: OneAction = field(repr=False)
    """
    The action.
    """

    properties: Properties
    """
    What the things are like.
    """

    leeway: Leeway
    """
    How much of what was decided is kept just now.
    """

    report: list[care_settings.Applied] = field(default_factory=list)
    """
    What was done carefully.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: Action) -> bool:
        """
        :return: Whether another hand holds something that could spill.
        """
        return (
            self.one.is_meant(node=plan_node)
            and self.leeway.keeps("upright")
            and bool(self._to_keep(action=plan_node))
        )

    def _to_keep(self, *, action: Action) -> list[tuple[Arm, IsGraspable]]:
        """
        :return: What other hands hold and has to stay upright, with the arms.
        """
        return [
            (arm, thing)
            for arm, thing in held_by_other_arms(action=action)
            if any(
                word == "upright"
                for _, word in care_settings.words_of_care(
                    self.properties, {Happening.HELD}, thing
                )
            )
        ]

    def apply(self, *, plan_node: Action) -> None:
        """
        Have it kept upright beside every motion.
        """
        to_keep = self._to_keep(action=plan_node)
        for move in care_settings.moves_while_held(plan_node, frozenset()):
            both = Parallel(nodes=[move])
            move.statechart.replace(node=move, replacement=both)
            for arm, thing in to_keep:
                both.add_node(
                    node=care_settings.KeepUprightOnTheWay(
                        body=thing.root,
                        root_link=plan_node.world.root,
                        end_effector=arm.end_effector,
                    )
                )
        for _, thing in to_keep:
            name = type(plan_node).__name__
            applied = care_settings.Applied(name, thing.root.name.name, ["upright"])
            self.report.append(applied)


def held_by_other_arms(*, action: Action) -> list[tuple[Arm, IsGraspable]]:
    """
    :return: What the arms hold that an action does not use, each with its arm.
    """
    things = action.world.get_semantic_annotations_by_type(
        semantic_annotation_type=IsGraspable
    )
    return [
        (arm, thing)
        for arm in action.robot.all_arms
        if arm is not getattr(action, "arm", None)
        for thing in things
        if thing.root.parent_connection is not None
        and thing.root.parent_connection.parent is arm.end_effector.tool_frame
    ]


@dataclass(kw_only=True)
class Away(ForThisAction, KeepApart):
    """
    Keeps the hand and what it holds away from others.
    """

    way: WayName = WayName.KEEP_AWAY_FROM_OTHERS
    """
    What has to be decided for it.
    """

    def can_be_done(self, *, action: Action) -> bool:
        """
        :return: Whether the helper can do it for the action.
        """
        return self.leeway.keeps("touch")

    def used_numbers(self, *, action: Action) -> dict[str, float]:
        """
        :return: The number that it really went by.
        """
        return {NumberName.DISTANCE_TO_KEEP: self.leeway["distance"]}


@dataclass(kw_only=True)
class UntilTheLevel(ForThisAction, StopTiltingAtTheLevel):
    """
    Pours until the vessel is as full as wanted.
    """

    way: WayName = WayName.STOP_AT_THE_LEVEL
    """
    What has to be decided for it.
    """

    def can_be_done(self, *, action: PouringAction) -> bool:
        """
        :return: Whether the helper can do it for the action.
        """
        return StopTiltingAtTheLevel.is_applicable(self, plan_node=action)

    def used_numbers(self, *, action: PouringAction) -> dict[str, float]:
        """
        :return: The number that it really went by.
        """
        return {NumberName.LEVEL_TO_STOP_AT: self.level}


@dataclass(kw_only=True)
class LetGoOnContact(ForThisAction, OpenOnlyIfItStands):
    """
    Opens the hand once what it holds stands on something.
    """

    way: WayName = WayName.LET_GO_ONLY_ON_CONTACT
    """
    What has to be decided for it.
    """

    def can_be_done(self, *, action: PlaceAction) -> bool:
        """
        :return: Whether the helper can do it for the action.
        """
        return contact_before_letting_go(self.system, action) is not None


@dataclass(kw_only=True)
class Turning(care_settings.TurnSlowly):
    """
    Sets a speed that Coraplex has no field for, wherever a number was decided.
    """

    one: OneAction = field(repr=False)
    """
    The action.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        """
        :return: Whether it was decided for the action.
        """
        return self._decided is not None and self.one.is_meant(node=plan_node)

    @property
    def _decided(self) -> float | None:
        """
        The speed that was decided.
        """
        return self.one.numbers_decided.get(NumberName.TURNING_SPEED)

    @called_positionally
    def _speed(self, action: PouringAction) -> float | None:
        """
        :return: The speed that was decided, and not what the helper would take.
        """
        return self._decided

    def apply(self, *, plan_node: PouringAction) -> None:
        """
        Applies the helper, and notes that it was added.
        """
        super().apply(plan_node=plan_node)
        done = {NumberName.TURNING_SPEED: self._decided}
        self.one.note(action=plan_node, done=done)


@dataclass(kw_only=True)
class UprightInTheEnd(TurnUprightAfterPouring):
    """
    Nobody decides about it: what was poured from is always turned upright again.
    """

    one: OneAction = field(repr=False)
    """
    The action.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return self.one.is_meant(node=plan_node)


# %% the ways themselves


@dataclass(frozen=True, kw_only=True)
class Way(ABC):
    """
    One way of doing an action more carefully.
    """

    name: WayName
    """
    What it is called.
    """

    words: str
    """
    What it does, and what happens without it.
    """

    happens: frozenset[Happening]
    """
    What has to happen to the thing in an action, all of it, for this to be of use.
    """

    works_with: type[Action] = Action
    """
    The action of CRAM whose steps it is made for, if it changes one of these.
    """

    @abstractmethod
    def transformations(
        self, *, one: OneAction, helpers: Helpers
    ) -> list[PlanTransformation]:
        """
        :param helpers: What the helpers share.
        :return: What puts it into a plan.
        """

    def numbers(self) -> Sequence[OpenNumber]:
        """
        :return: The numbers that it needs.
        """
        return ()

    def is_possible(self, *, one: OneAction) -> bool:
        """
        :return: Whether it can be added to an action.
        """
        return self.happens <= one.happens and issubclass(one.action, self.works_with)


@dataclass(frozen=True, kw_only=True)
class StopAtTheLevel(Way):
    """
    Pouring stops once enough has arrived.
    """

    name: WayName = WayName.STOP_AT_THE_LEVEL
    """
    What it is called.
    """

    words: str = (
        "The hand tilts until enough runs, waits while it does, watches how much "
        "arrives, turns back as soon as the vessel is as full as wanted, and is done when nothing runs any "
        "more. Without it, it tilts to an angle that was fixed before, and whatever "
        "comes out comes out."
    )
    """
    What it does, and what happens without it.
    """

    happens: frozenset[Happening] = frozenset({Happening.EMPTIED})
    """
    What has to happen to the thing in an action for this to be of use.
    """

    works_with: type[Action] = PouringAction
    """
    It replaces the step of CRAM that tilts, and only this action has one.
    """

    def transformations(
        self, *, one: OneAction, helpers: Helpers
    ) -> list[PlanTransformation]:
        name = NumberName.LEVEL_TO_STOP_AT
        wanted = one.by_the_plan.get(name) or one.numbers_decided.get(name, FULL)
        return [
            UntilTheLevel(
                one=one,
                wanted=wanted,
                report=helpers.poured,
                system=helpers.flanagan,
                is_simulation=one.source.is_simulation,
                said_level=one.reliable_number(property_name="fill_level"),
            )
        ]

    def numbers(self) -> Sequence[OpenNumber]:
        """
        :return: The number that it needs.
        """
        return [
            OpenNumber(
                name=NumberName.LEVEL_TO_STOP_AT,
                words="How full the vessel is to be at the end, as a part of it.",
                low=0.05,
                high=FULL,
                usual=FULL,
                unit="of the vessel",
                shown_by=Observable.LIQUID,
            )
        ]

    def is_possible(self, *, one: OneAction) -> bool:
        """
        :return: Whether it is poured from something with a level.
        """
        has_level = isinstance(one.thing, HasFillLevel)
        return has_level and super().is_possible(one=one)


@dataclass(frozen=True, kw_only=True)
class LetGoOnlyOnContact(Way):
    """
    The hand opens once what it holds stands on something.
    """

    name: WayName = WayName.LET_GO_ONLY_ON_CONTACT
    """
    What it is called.
    """

    words: str = (
        "The hand opens only if what it holds stands on something, and keeps holding it "
        "otherwise. Without it, it opens at the height that it was told, whether "
        "something is there or not."
    )
    """
    What it does, and what happens without it.
    """

    happens: frozenset[Happening] = frozenset({Happening.SET_DOWN, Happening.LET_GO})
    """
    What has to happen to the thing in an action for this to be of use.
    """

    works_with: type[Action] = PlaceAction
    """
    It replaces the step of CRAM that lowers something until it is at its pose.
    """

    def transformations(
        self, *, one: OneAction, helpers: Helpers
    ) -> list[PlanTransformation]:
        return [
            LetGoOnContact(
                one=one,
                report=helpers.put_down,
                system=helpers.flanagan,
                is_simulation=one.source.is_simulation,
                touch=helpers.touch,
            )
        ]


@dataclass(frozen=True, kw_only=True)
class KeepUpright(Way):
    """
    What is held does not lean.
    """

    name: WayName = WayName.KEEP_UPRIGHT
    """
    What it is called.
    """

    words: str = (
        "What is held stays upright all the time that it is lifted, carried and set "
        "down. Without it, it may lean or lie on its side on the way."
    )
    """
    What it does, and what happens without it.
    """

    happens: frozenset[Happening] = frozenset({Happening.HELD})
    """
    What has to happen to the thing in an action for this to be of use.
    """

    def transformations(
        self, *, one: OneAction, helpers: Helpers
    ) -> list[PlanTransformation]:
        upright = Upright(one=one, **helpers.care)
        if Happening.TAKEN in one.happens:
            return [upright]
        turning = UprightWhileTurning(one=one, leeway=upright.leeway)
        return [UprightInBetween(one=one, **helpers.care), turning, upright]

    def is_possible(self, *, one: OneAction) -> bool:
        """
        :return: Whether the hand carries it, and does not tilt it on purpose. A handle
            is only held, and stays where it is attached.
        """
        is_carried = care_settings.is_carried(one.happens)
        is_tilted = Happening.EMPTIED in one.happens
        return is_carried and not is_tilted and super().is_possible(one=one)


@dataclass(frozen=True, kw_only=True)
class KeepAwayFromOthers(Way):
    """
    The hand and what it holds touch nothing else.
    """

    name: WayName = WayName.KEEP_AWAY_FROM_OTHERS
    """
    What it is called.
    """

    words: str = (
        "The hand and what it holds keep a distance to everything around that could "
        "break or be knocked over. Without it, they may touch it."
    )
    """
    What it does, and what happens without it.
    """

    happens: frozenset[Happening] = frozenset({Happening.HELD})
    """
    What has to happen to the thing in an action for this to be of use.
    """

    distances: tuple[float, ...] = field(
        default_factory=lambda: next(
            each.values for each in MARGINS if each.name == "distance"
        )
    )
    """
    From what the helper keeps if it can, down to what it still finds enough, in m.
    """

    def transformations(
        self, *, one: OneAction, helpers: Helpers
    ) -> list[PlanTransformation]:
        name = NumberName.DISTANCE_TO_KEEP
        distance = one.numbers_decided.get(name, self.distances[0])
        leeway = AtMost(shared=helpers.leeway, distance=distance)
        return [Away(one=one, **helpers.care | {"leeway": leeway})]

    def numbers(self) -> Sequence[OpenNumber]:
        """
        :return: The number that it needs.
        """
        return [
            OpenNumber(
                name=NumberName.DISTANCE_TO_KEEP,
                words="How far away from others, where there is room for that.",
                low=self.distances[-1],
                high=self.distances[0],
                usual=self.distances[0],
                unit="m",
                shown_by=Observable.PLACE,
                careful_least=self.distances[0],
            )
        ]


# %% what there is for an action


def possible_ways(one: OneAction) -> list[Way]:
    """
    They come in the order in which they change a plan. Each needs only what the ones
    before it have worked out.

    :return: The ways that can be added to an action.
    """
    ways = [
        StopAtTheLevel(),
        LetGoOnlyOnContact(),
        KeepUpright(),
        KeepAwayFromOthers(),
    ]
    return [each for each in ways if each.is_possible(one=one)]


def number_words(one: OneAction) -> Mapping[str, str]:
    """
    :return: What the numbers of the ways mean, by their names.
    """
    ways = possible_ways(one)
    return {each.name: each.words for way in ways for each in way.numbers()}


def open_ways(one: OneAction) -> list[OpenWay]:
    """
    :return: The ways to decide on, each with the numbers that the plan does not give.
    """
    found = []
    for way in possible_ways(one):
        numbers = [each for each in way.numbers() if each.name not in one.by_the_plan]
        found.append(
            OpenWay(name=way.name, words=way.words, numbers=numbers, is_careful=True)
        )
    return found


def other_speeds(one: OneAction, slowest_turn: float = 0.05) -> list[OpenNumber]:
    """
    How fast the hand turns is no field of the action in Coraplex, and only of what it
    is made of.

    :param slowest_turn: In rad/s. Anything slower takes half a minute and more for a
        quarter turn.
    :return: The speeds that the action has no field for.
    """
    if Happening.EMPTIED not in one.happens:
        return []
    fastest_turn = float(DefaultCruiseVelocity.ROTATION)
    return [
        OpenNumber(
            name=NumberName.TURNING_SPEED,
            words="How fast the hand turns what it pours from. It is a speed of the "
            "hand.",
            low=slowest_turn,
            high=fastest_turn,
            usual=fastest_turn,
            unit="rad/s",
            shown_by=Observable.FORCE,
            careful_most=slowest_turn,
        )
    ]


def numbers_of_drive(one: OneAction, most: float = 0.1) -> list[OpenNumber]:
    """
    Before most actions the robot drives to where it does them.

    :param most: The largest clearance to choose from, in m. With more, too few of the
        positions are left from which something in a kitchen can be reached.
    :return: The numbers of that drive that the plan does not give, if there is one.
    """
    name = NumberName.OBSTACLE_CLEARANCE
    if not one.drives_there or name in one.by_the_plan:
        return []
    hand = "an empty hand" if Happening.TAKEN in one.happens else "it in the hand"
    return [
        OpenNumber(
            name=name,
            words=f"{described(PathPlanningNavigateAction, name)} It is about the drive "
            f"to where this is done, with {hand}. With too little, the robot can bump "
            "into furniture on the way. The more it is, the fewer places are left to "
            "stand at. Where there is no room for it, the robot drives with less.",
            low=PathPlanningNavigateAction.obstacle_clearance,
            high=most,
            usual=PathPlanningNavigateAction.obstacle_clearance,
            unit="m",
            shown_by=Observable.PLACE,
        )
    ]


def transformations(one: OneAction, helpers: Helpers) -> list[PlanTransformation]:
    """
    They come in the order in which Coraplex has to apply them: what the end of a
    movement is stands around the rest.

    :param helpers: What the helpers share.
    :return: All that can have been decided to be added.
    """
    found, last = [], []
    for way in possible_ways(one):
        built = way.transformations(one=one, helpers=helpers)
        if way.name == WayName.STOP_AT_THE_LEVEL:
            last = built
        else:
            found += built
    if Happening.EMPTIED in one.happens:
        found.append(Turning(one=one, **helpers.care))
        last = [*last, UprightInTheEnd(one=one)]
    care = {"properties": helpers.properties, "report": helpers.applied}
    found.append(OthersUpright(one=one, leeway=helpers.leeway, **care))
    if Happening.SET_DOWN in one.happens:
        found.append(LettingDown(one=one, leeway=helpers.leeway, **care))
    return [*found, *last]
