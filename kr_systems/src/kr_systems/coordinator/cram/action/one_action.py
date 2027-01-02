"""
One action of Coraplex with the coordinator, whichever it is. What it leaves open is
decided in here::

    away = OneAction(
        coordinator=coordinator, context=executor.context, action=PlaceAction,
        things={"graspable": milk}, open="goal_pose", arm=arm,
        intention="put the milk away",
    )
    with coordinator.asking(model):
        away.step.prepare()
    away.join(executor=executor)
    ...  # the plan runs, with away.places or away.candidates for what was open
    away.finish(done=..., failure=...)

The names and types of the fields, what they mean, and the range of the numbers are read
from Coraplex. Nothing in CRAM is changed.
"""

from __future__ import annotations

import dataclasses
import functools
import weakref
from dataclasses import dataclass, field

import numpy as np
from kr_systems.cram_interface.actions import (
    Action,
    PathPlanningNavigateAction,
    PlaceAction,
)
from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.plans import (
    ConfigurationTransformation,
    PhysicallySimulatedPlanExecutor,
    PlanExecutor,
    PlanRewriting,
    RobotAccess,
)
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.simulation import MujocoSim
from kr_systems.cram_interface.statecharts import (
    LifeCycleValue,
    StatechartContext,
    TickingExecutorExtension,
)
from kr_systems.cram_interface.things import Door, HasRootBody, IsGraspable
from kr_systems.cram_interface.world import Body
from kr_systems import NOT_KNOWN, Happening
from krrood.entity_query_language.factories import a, variable, variable_from
from krrood.entity_query_language.query.match import Match
from typing_extensions import Any, Mapping, MutableMapping, Self, Sequence
from kr_systems.careful_execution.what_happens import BOOK, thing_behind
from kr_systems.world.world_agent import (
    CanDrive,
    DrivesWhileReaching,
    HandsOf,
    HasCamera,
    OpeningWidthOf,
    WorldAgent,
)

from kr_systems.coordinator import (
    Amount,
    By,
    Coordinator,
    Ending,
    Given,
    HandAbilities,
    Open,
    OpenChoice,
    OpenNumber,
    Option,
    Part,
    RobotAbilities,
    Situation,
    Source,
    Step,
    Value,
    WorldQuestion,
    in_order,
)
from kr_systems.coordinator.experience import generalized
from kr_systems.coordinator.structure import RoleBesides
from kr_systems.coordinator.cram.action.candidates import Candidates
from kr_systems.coordinator.cram.grasping.closing import CloseToWidthAsFastAsDecided
from kr_systems.coordinator.cram.action.describing import (
    body_behind,
    described,
    field_type,
    open_speeds,
    possible_names,
    required_exactness,
    summary,
)
from kr_systems.coordinator.cram.systems.experts import FollowingExpert
from kr_systems.coordinator.cram.systems.given import GivenWithStep, is_place_field
from kr_systems.coordinator.cram.grasping.holding import (
    WaysOfHolding,
    pick_up_as_decided,
)
from kr_systems.coordinator.cram.action.known_questions import known_questions
from kr_systems.coordinator.cram.action.left_to_coraplex import (
    arms_that_hold,
    free_arms,
    put_down,
)
from kr_systems.coordinator.cram.action.measuring import (
    WorldBefore,
    simulation_with_forces,
    simulation_without_forces,
)
from kr_systems.coordinator.cram.placing.places import PlacesFromCoordinator
from kr_systems.coordinator.cram.grasping.pressing import PressesAsDecided
from kr_systems.coordinator.cram.systems.sizes import sizes_of
from kr_systems.coordinator.cram.placing.spots import SpotInWords
from kr_systems.coordinator.cram.action.weighing import WeighsWhatIsCarried
from kr_systems.coordinator.cram.action.ways import (
    Helpers,
    NumberName,
    number_words,
    numbers_of_drive,
    open_ways,
    other_speeds,
    transformations,
)

# %% between the plan and what was decided


@dataclass(kw_only=True)
class AsDecided(ConfigurationTransformation[Action]):
    """
    Writes the numbers that were decided into the action, unless the plan says something
    itself.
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
        return self.one.is_meant(node=plan_node)

    def apply(self, *, plan_node: Action) -> None:
        said = vars(plan_node)
        for name, number in self.one.numbers_decided.items():
            if name in said and said[name] is None:
                setattr(plan_node, name, number)


@dataclass(kw_only=True)
class Follower(TickingExecutorExtension):
    """
    Sees which action really ran, and what stood in it.
    """

    one: OneAction
    """
    The action.
    """

    ran: dict[str, Any] | None = None
    """
    What stood in the action, by the names of what was open.

    None as long as it has not begun.
    """

    node: Action | None = field(default=None, repr=False)
    """
    The action itself, once it has begun.
    """

    clearance: float | None = field(default=None, init=False)
    """
    How far the base was to stay away from obstacles in the latest drive before the
    action, in m.

    None if there was no drive.
    """

    def after_tick(self, *, executor: Any) -> None:
        """
        Looks whether the action has begun.
        """
        if self.ran is not None:
            return
        for node in executor.statechart.nodes:
            if node.life_cycle_state is not LifeCycleValue.RUNNING:
                continue
            if isinstance(node, PathPlanningNavigateAction):
                self.clearance = node.obstacle_clearance
            if self.one.is_meant(node=node):
                self._note(node=node)

    def _note(self, *, node: Action) -> None:
        """
        Writes down what stands in the action that runs.
        """
        one = self.one
        self.node, one.arm = node, getattr(node, "arm", one.arm)
        noted, said = one.noted.get(node, {}), vars(node)
        numbers = {
            name: said.get(name, noted.get(name))
            for name in one.numbers_decided
            if name != NumberName.OBSTACLE_CLEARANCE
        }
        ways = {name: name in noted for name in one.ways_decided}
        self.ran = numbers | self._numbers_of_drive() | ways
        if one.open is not None:
            option = one.take_choice(node=node)
            nobodys = "something that nobody decided on"
            self.ran[one.open] = nobodys if option is None else option.name

    def _numbers_of_drive(self) -> dict[str, float]:
        """
        If there was no room for all of it, that is no mistake of anybody, so nothing is
        said then. What it was stands in :attr:`clearance`.

        :return: The clearance of the drive, if it was the one that was decided.
        """
        name = NumberName.OBSTACLE_CLEARANCE
        if self.clearance != self.one.numbers_decided.get(name):
            return {}
        return {} if self.clearance is None else {name: self.clearance}


# %% the action


@dataclass(kw_only=True)
class OneAction:
    """
    One action of a plan, and the step of the coordinator that decides what it leaves
    open.
    """

    coordinator: Coordinator
    """
    Whoever decides.
    """

    context: StatechartContext
    """
    What knows the world and the robot.
    """

    action: type[Action]
    """
    The class of the action.
    """

    things: Mapping[str, HasRootBody]
    """
    What the plan has decided itself, by the field.

    The first of them is what the action is about.
    """

    intention: str
    """
    What is wanted, in a few words.
    """

    arm: Arm | None = None
    """
    The arm, if the plan says it.

    Coraplex chooses it otherwise, and until then the first one that comes into question
    stands here.
    """

    open: str | None = None
    """
    The field that the plan leaves open, if any.

    The numbers that are open come from Coraplex. If it is the field for the grasp, the
    thing stands under the same name in :attr:`things`, and only how it is held is open.
    """

    told: Mapping[str, str] = field(default_factory=dict)
    """
    What the plan knows besides, by role, such as ``{"substance": "Milk"}``.
    """

    around: Sequence[HasRootBody] = ()
    """
    What stands around, and should stay where it is.
    """

    beside_the_places: Sequence[HasRootBody] = ()
    """
    What stands near the places that it can go to, as long as none of them is chosen.

    Only what works out bounds hears of it.
    """

    source: Source = field(default_factory=simulation_without_forces)
    """
    Whoever carries it out, with what that can show.
    """

    by_the_plan: Mapping[str, float] = field(default_factory=dict)
    """
    Numbers that the plan gives itself, by the names that they have in
    :class:`~kr_systems.coordinator.cram.action.ways.NumberName`.

    They are not open any more.
    """

    spot: SpotInWords | None = None
    """
    Where on a surface it is to go, in words, if somebody said so and a place is open.
    """

    drives_there: bool = False
    """
    Whether the robot drives to where it does this with Coraplex's path planning.

    How far it stays away from obstacles on the way is open then, too.
    """

    followed_by: type[Action] | None = None
    """
    What is done with the thing next, if that is known.

    To pour from something, it has to be held in another way than to put it away.
    """

    listed: Sequence[Any] | None = None
    """
    What the plan lists for the open field, if it lists something.

    Only among these it is chosen then. None if anything in the world will do.
    """

    noted: MutableMapping[Action, dict[str, Any]] = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False
    )
    """
    For each action of the plan, also in a trial, what was really added to it.
    """

    world: WorldAgent | None = None
    """
    Whoever is asked about the world, the same for all steps of a plan if somebody gives
    it.

    Otherwise each step has one of its own, which draws other places than the last.
    """

    step: Step = field(init=False)
    """
    The step that decides.
    """

    weighing: WeighsWhatIsCarried | None = field(default=None, init=False, repr=False)
    """
    Whoever weighs the thing meanwhile; none if the simulation knows no forces.
    """

    places: PlacesFromCoordinator | None = field(default=None, init=False)
    """
    Where something can go, if that is open.
    """

    candidates: Candidates | None = field(default=None, init=False)
    """
    What can be used, if that is open.
    """

    ways_of_holding: WaysOfHolding | None = field(default=None, init=False)
    """
    How the thing can be held, if that is open.
    """

    arm_of_plan: Arm | None = field(default=None, init=False)
    """
    The arm that the plan has said itself, if any.
    """

    def __post_init__(self) -> None:
        """
        Finds out what is open, and makes the step that decides it.
        """
        self.arm_of_plan = self.arm
        if self.world is None:
            seed = int(np.random.randint(2**31))
            self.world = WorldAgent(world=self.context.world, seed=seed)
        self.world.prepare()
        if self.arm is None:
            self.arm = self._first_arm()
        goal = self._open_goal()
        self.step = self._make_step(goal=goal)
        if self.places is not None:
            self.places.step = self.step

    def _first_arm(self) -> Arm:
        """
        :return: The arm that holds the thing, or else the first that is free.
        """
        queries = (
            arms_that_hold(self.thing, self.context),
            free_arms(self.context),
        )
        found = (self.world.ask(each, asked_by="coordinator").holds for each in queries)
        return next(arm for arms in found for arm in arms)

    # %% what is open

    @property
    def thing(self) -> HasRootBody:
        """
        What the action is about.
        """
        return next(iter(self.things.values()))

    @functools.cached_property
    def happens(self) -> frozenset[Happening]:
        """
        What happens to the thing in the action.

        All care follows from this, and not from which action it is.
        """
        return BOOK.to(self.action, next(iter(self.things)))

    def thing_in(self, *, node: Action) -> HasRootBody:
        """
        :param node: An action of a plan, also one in a trial.
        :return: What it is about, in the world of the plan.
        """
        return thing_behind(vars(node)[next(iter(self.things))])

    @property
    def is_a_place(self) -> bool:
        """
        Whether what is open is where something goes.
        """
        return is_place_field(self.action, self.open)

    @property
    def is_a_grasp(self) -> bool:
        """
        Whether what is open is how the thing is held.
        """
        if self.open is None:
            return False
        return field_type(self.action, self.open) is GraspCandidate

    @property
    def open_for_the_systems(self) -> str | None:
        """
        The open field, if a system can fill it with something.

        None of them has a list of grasps. What they say of the thing is held against
        them instead.
        """
        return None if self.is_a_grasp else self.open

    def _open_goal(self) -> OpenChoice | None:
        """
        :return: The field that the plan leaves open, with everything that can fill it.
        """
        if self.is_a_place:
            self.places = PlacesFromCoordinator(
                world=self.world,
                graspable=self.thing,
                goal=self.open,
                spot=self.spot,
                listed=self.listed,
            )
            return self.places.open_goal(words="Where it ends up: on or in what.")
        if self.open is None:
            return None
        if self.is_a_grasp:
            self.ways_of_holding = WaysOfHolding(one=self)
            return self.ways_of_holding.open_choice()
        self.candidates = Candidates(one=self)
        words = described(self.action, self.open)
        options = self.candidates.options()
        return OpenChoice(name=self.open, words=words, options=options)

    @property
    def pattern(self) -> Match[Action]:
        """
        The action with what is known of it, and what is open left open.
        """
        known = {
            name: self._field_value(field_name=name, thing=each)
            for name, each in self.things.items()
        }
        name = self.open_for_the_systems
        left_open = {} if name is None else {name: ...}
        has_arm = any(each.name == "arm" for each in dataclasses.fields(self.action))
        arm = {"arm": self.arm} if has_arm else {}
        return a(self.action)(**known, **arm, **left_open)

    def _field_value(self, *, field_name: str, thing: HasRootBody) -> Any:
        """
        :return: What a thing is in a field, which can ask for its body or its grasps.
        """
        kind = field_type(self.action, field_name)
        if kind is Body:
            return thing.root
        if self.ways_of_holding is not None and field_name == self.open:
            return variable(GraspCandidate, domain=self.ways_of_holding.all_grasps())
        if kind is GraspCandidate:
            return variable_from(list(thing.grasp_candidates()))
        return thing

    # %% making the step

    def _make_step(self, *, goal: OpenChoice | None) -> Step:
        """
        :param goal: The field that the plan leaves open, if any.
        :return: The step that decides everything that is open.
        """
        fields: list[Open] = [] if goal is None else [goal]
        fields += open_speeds(self.action, self.arm)
        fields += other_speeds(self)
        fields += numbers_of_drive(self)
        fields += open_ways(self)
        before = WorldBefore(
            world=self.world,
            thing=self.thing,
            goal=self.open_for_the_systems,
            is_a_place=self.is_a_place,
            exactness=required_exactness(self.action),
            happens=self.happens or None,
            others=self.around,
        )
        return self.coordinator.step(
            name=self.action.__name__,
            words=f"{self.intention}. What the robot does for it: {summary(self.action)}",
            things=self._things_in_words(),
            fields=fields,
            names=self._general_names(goal=goal),
            sort=self._sort_of_step(),
            is_in_simulation=self.source.is_simulation,
            measures=before.measures(),
            world_questions=self._known_questions(goal=goal),
            given=GivenWithStep(
                designator=self.pattern,
                action=self.action,
                things=self.things,
                open_field=self.open_for_the_systems,
                is_a_place=self.is_a_place,
                is_a_grasp=self.is_a_grasp,
                told=self.told,
                around=self.around,
                beside_the_places=self.beside_the_places,
                held_meanwhile=self._held_meanwhile(),
                arm=self.arm,
                source=self.source,
            ),
            given_values=self._given_values(),
            measured_before=[
                claim
                for each in self.things.values()
                if isinstance(each, IsGraspable)
                for claim in sizes_of(thing=each)
            ],
        )

    def _held_meanwhile(self) -> list[IsGraspable]:
        """
        :return: What the hands hold that takes no part in the action.
        """
        own = {each.root for each in self.things.values()}
        things = self.context.world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        hands = {
            each.end_effector.tool_frame
            for each in self.context.require_extension(
                extension_type=RobotAccess
            ).robot.all_arms
        }
        return [
            each
            for each in things
            if each.root not in own
            and each.root.parent_connection is not None
            and each.root.parent_connection.parent in hands
        ]

    def _known_questions(self, *, goal: OpenChoice | None) -> list[WorldQuestion]:
        """
        :param goal: The field that the plan leaves open, if any.
        :return: What a model can have looked up of whatever takes part or can be chosen.
        """
        options = [] if goal is None else goal.options
        things = {
            each.name: each.thing
            for each in options
            if isinstance(each.thing, HasRootBody)
        }
        return known_questions(world=self.world, things={**self.things, **things})

    @functools.cached_property
    def _robot_abilities(self) -> RobotAbilities | None:
        """
        What the robot can do, as the world agent says.

        None if the arm is of no robot.
        """
        robot = self.arm._robot
        if robot is None:
            return None
        ask = functools.partial(self.world.ask, asked_by="coordinator")
        openings = [
            ask(OpeningWidthOf(hand=each)).holds
            for each in ask(HandsOf(robot=robot)).holds
        ]
        return RobotAbilities(
            can_drive=ask(CanDrive(robot=robot)).holds,
            drives_while_reaching=ask(DrivesWhileReaching(robot=robot)).holds,
            has_camera=ask(HasCamera(robot=robot)).holds,
            hands=tuple(
                HandAbilities()
                if each is NOT_KNOWN
                else HandAbilities(opening=Amount(value=round(each, 3), unit="m"))
                for each in openings
            ),
        )

    def _things_in_words(self) -> dict[str, str]:
        """
        :return: By role, everything that takes part, with what the plan says besides.
        """
        words = self._descriptions()
        if self.is_a_place:
            words["moves"] = self.thing.root.name.name
        if self.spot is not None:
            words["where on it"] = str(self.spot)
        words |= self.told
        if self.followed_by is not None:
            words["what is done with it next"] = (
                f"{self.followed_by.__name__}: {summary(self.followed_by)}"
            )
        if self.by_the_plan:
            words["the plan says itself"] = self._own_numbers_in_words()
        if self._robot_abilities is not None:
            words["the robot"] = str(self._robot_abilities)
        return words

    def _descriptions(self) -> dict[str, str]:
        """
        :return: By the field, what each thing is.
        """
        return {
            name: f"{each.root.name.name}, a {type(each).__name__}: {summary(type(each))}"
            for name, each in self.things.items()
        }

    def _own_numbers_in_words(self) -> str:
        """
        :return: The numbers that the plan gives itself.
        """
        words = number_words(self)
        return "; ".join(
            f"{words.get(name, name)} {number:g}"
            for name, number in self.by_the_plan.items()
        )

    def _sort_of_step(self) -> Situation:
        """
        In the task, "milk" is what is poured, also if the carton is called so.

        :return: What sort of step it is, without the name of anything that takes part.
        """
        kinds = {name: type(each).__name__ for name, each in self.things.items()}
        kinds |= self.told
        if self.followed_by is not None:
            kinds[str(RoleBesides.DONE_NEXT)] = self.followed_by.__name__
        names = {
            word: name.replace("_", " ")
            for name, each in self.things.items()
            for word in possible_names(each)
        }
        for role, each in self.told.items():
            names |= dict.fromkeys((each, each.lower()), role.replace("_", " "))
        parts = [Part(role=role, kind=kind) for role, kind in kinds.items()]
        numbers = [
            Given(name=name, amount=Amount(value=number))
            for name, number in self.by_the_plan.items()
        ]
        return Situation(
            action=self.action.__name__,
            parts_in_it=in_order(parts),
            robot=self._robot_abilities,
            task=generalized(text=self.intention, names=names),
            given=in_order(numbers),
        )

    def _general_names(self, *, goal: OpenChoice | None) -> dict[str, str]:
        """
        With them, what is worked out for this carton on this table fits the next one.

        :param goal: The field that the plan leaves open, if any.
        :return: What each name stands for in general.
        """
        doors = self.context.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Door
        )
        found = {each.root.name.name: "a door" for each in doors}
        found |= {each.root.name.name: "something around" for each in self.around}
        for each in [] if goal is None else goal.options:
            if isinstance(each.thing, HasRootBody):
                found.setdefault(each.thing.root.name.name, "that one")
        found |= {each: role.replace("_", " ") for role, each in self.told.items()}
        descriptions = self._descriptions()
        for name, each in self.things.items():
            general = name.replace("_", " ")
            found[each.root.name.name] = found[descriptions[name]] = general
        if self.by_the_plan:
            found[self._own_numbers_in_words()] = "numbers of its own"
        return found

    def _given_values(self) -> list[Value]:
        """
        If the hand meets something earlier or later than it was told, whoever said it
        was wrong, and not who worked with it.

        :return: What is told of where the thing goes.
        """
        if Happening.SET_DOWN not in self.happens:
            return []
        return [
            Value(
                thing=self.thing.root.name.name,
                kind=type(self.thing).__name__,
                property_name="position",
                value=None,
                source="the digital twin" if self.is_a_place else "the plan",
                is_a_fact=True,
            )
        ]

    # %% what was decided

    def reliable_number(self, *, property_name: str) -> float | None:
        """
        :return: The number that everybody goes by who works with a property of the
            thing. None if nobody knows one, or whoever does has been wrong too often.
        """
        found = self.step.reliable_value(property_name=property_name)
        if found is None or not isinstance(found.value, int | float):
            return None
        return float(found.value)

    @property
    def numbers_decided(self) -> dict[str, float]:
        """
        Those that somebody gave a reason for.

        Where nothing is to be minded, the plan keeps its own number, which may be a
        more careful one.
        """
        found = {}
        for each in self.step.to_decide:
            decision = self.step.decisions.get(each.name)
            if not isinstance(each, OpenNumber) or decision is None:
                continue
            if decision.is_made and decision.settled_by is not By.USUAL:
                found[each.name] = decision.number
        return found

    @property
    def obstacle_clearance(self) -> float:
        """
        How much further than its radius the base is to stay away from obstacles on its
        way to where this is done, in m.
        """
        name = NumberName.OBSTACLE_CLEARANCE
        decided = self.numbers_decided | self.by_the_plan
        return decided.get(name, PathPlanningNavigateAction.obstacle_clearance)

    @property
    def ways_decided(self) -> list[str]:
        """
        The ways for which it is decided whether they are added.
        """
        decisions = self.step.decisions
        names = (each.name for each in self.step.ways)
        return [each for each in names if each in decisions and decisions[each].is_made]

    def adds(self, *, way: str) -> bool:
        """
        :return: Whether it was decided to add a way.
        """
        return way in self.ways_decided and self.step.decisions[way].is_added

    # %% carrying it out

    @functools.cached_property
    def follower(self) -> Follower:
        """
        Whoever sees what really ran.
        """
        return Follower(one=self)

    @property
    def designator(self) -> Match:
        """
        The step for Coraplex, which works out where to stand, with which arm, and the
        exact grasp: picking up if how to hold it is open, and putting down otherwise.
        """
        if self.is_a_grasp:
            return pick_up_as_decided(
                self.ways_of_holding, self.context, clearance=self.obstacle_clearance
            )
        return put_down(
            self.thing,
            self.places,
            self.context,
            positions_per_place=12,
            clearance=self.obstacle_clearance,
        )

    def join(self, *, executor: PlanExecutor, helpers: Helpers | None = None) -> None:
        """
        Has what was decided written into the plan of an executor, before anything else
        changes it, and what really ran looked at.

        :param helpers: What the helpers share, if there is more than one action in the
            plan, or if somebody wants to see what they report.
        """
        if helpers is None:
            helpers = Helpers.from_coordinator(coordinator=self.coordinator)
        added = [AsDecided(one=self), *transformations(self, helpers)]
        self._rewrite_plan(executor=executor, added=added)
        helpers.look_along_the_way.join(executor=executor)
        helpers.reach_before_trying.join(executor=executor)
        executor.extensions.append(self.follower)
        self._use_forces(executor=executor)
        for each in self.coordinator.experts:
            if isinstance(each, FollowingExpert):
                executor.extensions.append(each.follow(one=self))
        for each in self.coordinator.listeners:
            each.join(executor=executor)

    def weigh_in(self, *, simulation: MujocoSim) -> WeighsWhatIsCarried:
        """
        From now on what comes out is what this simulation shows.

        :param simulation: The running simulation with forces.
        :return: Whoever weighs the thing while the action runs.
        """
        self.source = simulation_with_forces()
        self.weighing = WeighsWhatIsCarried(one=self, simulation=simulation)
        return self.weighing

    def _use_forces(self, *, executor: PlanExecutor) -> None:
        """
        Where the simulation knows forces, the hand closes as fast and presses as hard
        as was decided, and what it carries is weighed.
        """
        has_forces = isinstance(executor, PhysicallySimulatedPlanExecutor)
        if not has_forces:
            return
        executor.extensions.append(self.weigh_in(simulation=executor.simulation))
        if Happening.TAKEN in self.happens:
            CloseToWidthAsFastAsDecided.take_over(executor=executor)
            executor.extensions.append(
                PressesAsDecided(one=self, simulation=executor.simulation)
            )

    @staticmethod
    def _rewrite_plan(
        *, executor: PlanExecutor, added: list[ConfigurationTransformation]
    ) -> None:
        """
        What is tried out in a copy of the world gets the extensions that the executor
        was made with, and has to be done in the same way as what is carried out.

        :param added: What is to be applied before anything else.
        """
        rewriting = executor.context.get_extension(extension_type=PlanRewriting)
        if rewriting is None:
            executor.context.add_extension(
                extension=PlanRewriting(transformations=added)
            )
        else:
            rewriting.transformations[:0] = added
        extensions = executor.supplied_context_extensions
        supplied = next(
            (each for each in extensions if isinstance(each, PlanRewriting)), None
        )
        if supplied is None:
            extensions.append(PlanRewriting(transformations=[*added]))
        elif supplied is not rewriting:
            supplied.transformations[:0] = added

    def note(self, *, action: Action, done: Mapping[str, Any]) -> None:
        """
        Writes down what was really added to an action of the plan.

        :param done: By name, the ways and the numbers.
        """
        self.noted.setdefault(action, {}).update(done)

    def is_meant(self, *, node: Action) -> bool:
        """
        The same may be done in an earlier step of the plan too, and that is not this
        one. A trial has the thing in a copy of the world.

        :return: Whether an action of the plan is the one that was decided about.
        """
        if not isinstance(node, self.action) or self.step.ending is not None:
            return False
        body = body_behind(vars(node)[next(iter(self.things))])
        if body.name != self.thing.root.name:
            return False
        return self.open is None or self._choice_behind(node=node) is not None

    def _choice_behind(self, *, node: Action) -> Option | None:
        """
        :return: The option that stands in an action. Nothing is changed by asking.
        """
        value = vars(node)[self.open]
        if self.places is not None:
            return self.places.option_behind(pose=value)
        if self.ways_of_holding is not None:
            return self.ways_of_holding.option_behind(grasp=value)
        return self.candidates.option_behind(body=body_behind(value))

    def take_choice(self, *, node: Action) -> Option | None:
        """
        What stands in the action is what holds from now on.

        :return: The option that stands in an action.
        """
        value = vars(node)[self.open]
        if self.places is not None:
            return self.places.take(pose=value)
        if self.ways_of_holding is not None:
            return self.ways_of_holding.take(grasp=value)
        return self.candidates.take(body=body_behind(value))

    def finish(self, *, done: bool, failure: str = "") -> Ending:
        """
        Holds what came out against what was expected, and learns from it.

        :param done: Whether the plan says that it was done.
        :param failure: What went wrong, if something did.
        """
        if self.follower.ran:
            self.step.reached(**self.follower.ran)
        elif self.step.ending is None and done:
            done, failure = False, "the action never ran"
        return self.step.finish(
            done=done,
            source=self.source,
            failure=failure,
            measured=() if self.weighing is None else self.weighing.measured,
        )


@dataclass(kw_only=True)
class PuttingAway(OneAction):
    """
    Something is put down, and only where, and how fast, is open.
    """

    graspable: IsGraspable
    """
    What is put away.
    """

    action: type[Action] = field(default=PlaceAction, init=False)
    """
    It is always putting down.
    """

    things: Mapping[str, HasRootBody] = field(init=False)
    """
    Only what is put away is decided.
    """

    open: str | None = field(default="goal_pose", init=False)
    """
    Where it goes is not decided.
    """

    def __post_init__(self) -> None:
        """
        Says which field the thing stands in.
        """
        self.things = {"graspable": self.graspable}
        super().__post_init__()
