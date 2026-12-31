"""
Carries a plan out, and looks at the digital twin again after every step.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PlanExecutor,
    SimulatedPlanExecutor,
)
from coraplex.querying.predicates import GripperHolds
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.executor import ExecutorExtension
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.align_planes import KeepHeldBodyUpright
from kr_systems import Model
from krrood.entity_query_language.factories import ConditionType, entity, variable
from krrood.entity_query_language.query.match import Match
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.asking.known import KnownAction
from kr_systems.knowledge_systems.frames.digital_twin import Frames, NamedSpot
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    IsGraspable,
)
from semantic_digital_twin.world import World
from typing_extensions import Any, Self

from kr_systems.planner.execution.backing_off import BackingOff
from kr_systems.planner.goals.aims import ConditionInWorld, GoalInWorld
from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.execution.drawing_in import DrawInArmsAction
from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.table_setting.goals import SetTable
from kr_systems.planner.goals.goals_from_frames import RoomStateInWorld
from kr_systems.planner.goals.needs import Need, SpotOn, is_only_noted
from kr_systems.planner.goals.needs_from_frames import NeedsFromFrames
from kr_systems.planner.execution.places import Place, Places
from kr_systems.planner.plans.planning import (
    Attempt,
    Bring,
    FailedDeed,
    NoSkill,
    Plan,
    PlannedStep,
    Planner,
    hand_actions,
)
from kr_systems.planner.table_setting.settings import SettingsFromFrames
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.execution.skills import Skill, SkillBook
from kr_systems.planner.execution.statements import LinkedAction, StatementWriter
from kr_systems.planner.plans.surroundings import Surroundings
from kr_systems.planner.plans.written_plans import (
    Revision,
    WrittenPlan,
    WrittenStep,
    revision_after,
)

# %% one step


@dataclass(kw_only=True)
class Carrier(ABC):
    """
    Something that can carry out the steps of a plan.

    Whether a step worked is seen in the digital twin.
    """

    @abstractmethod
    def carry_out(self, *, action: Bring | FrameAction, goal: GoalInWorld) -> bool:
        """
        Try to do something.

        :param action: What to do.
        :param goal: What it is for, which knows where things can go.
        :return: Whether everything was done as far as the carrier can tell.
        """

    def cannot_do(self, *, action: FrameAction) -> bool:
        """
        :return: Whether there is no skill for an action at all.
        """
        return False

    def goes_without(self, frame: KnownAction, role: str) -> bool:
        """
        :param role: The name of a role in the frame.
        :return: Whether there is a skill for an action that has no use for a role, such
            as for what lies under something that is cut.
        """
        return False

    def linked(self, *, action: FrameAction) -> LinkedAction | None:
        """
        :return: An action with the action of CRAM that carries it out, or None if that
            is not known.
        """
        return None

    def observe(self, *, action: Bring | FrameAction, succeeded: bool) -> None:
        """
        Hear from the digital twin whether a step worked.
        """


@dataclass(kw_only=True)
class Errand:
    """
    One step that a robot carries out.
    """

    linked: tuple[LinkedAction, ...]
    """
    What a hand does, one after the other, and the action of CRAM for each.
    """

    goal: GoalInWorld
    """
    What it is for.
    """

    @property
    def last(self) -> LinkedAction:
        """
        What is done in the end.
        """
        return self.linked[-1]

    @property
    def thing(self) -> HasRootBody:
        """
        What it is about: what is brought, or else what the last action is done with.
        """
        released = self.last.action.released
        return released or next(iter(self.last.things.values()))

    @property
    def spot(self) -> NamedSpot | HasRootBody | None:
        """
        Where it goes, if it is brought somewhere.
        """
        place = self.last.place
        return place.spot if isinstance(place, SpotOn) else place

    @property
    def place_name(self) -> str:
        """
        The same in words, or nothing if it is brought nowhere.
        """
        spot = self.spot
        if spot is None:
            return ""
        return spot.label if isinstance(spot, NamedSpot) else spot.root.name.name

    @property
    def held(self) -> tuple[HasRootBody, ...]:
        """
        Everything that a hand holds for it at some time.
        """
        found = [each.held for each in self.linked]
        found += [each.action.taken for each in self.linked]
        return tuple(each for each in found if each is not None)

    def places(self) -> list[Place]:
        """
        :return: Where the thing can go, the best place first.
        """
        return Places(goal=self.goal).of(thing=self.thing, destination=self.last.place)


KNOWN_SKILLS = Path(__file__).with_name("skills.json")
"""
The links that a language model has proposed so far, and how often each has worked.
"""


@dataclass(kw_only=True)
class CoraplexCarrier(Carrier):
    """
    Lets a robot carry steps out with Coraplex, which finds where to stand, how to grasp
    and how to move.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    executor_type: type[PlanExecutor] = KinematicallySimulatedPlanExecutor
    """
    How the movements are run.
    """

    watchers: list[ExecutorExtension] = field(default_factory=list)
    """
    What looks on while the robot moves, and changes nothing.
    """

    skills: SkillBook = field(
        default_factory=lambda: SkillBook(path=KNOWN_SKILLS, is_kept=False)
    )
    """
    Knows which action of CRAM carries out which action of the frames.
    """

    failures: list[str] = field(default_factory=list, init=False)
    """
    Why something could not be done, in the words of Coraplex, one after the other.
    """

    _found_out_why: bool = field(default=False, init=False)
    """
    Whether it is noted already which link of the last errand has failed.
    """

    # %% which action of CRAM

    def linked(self, *, action: FrameAction) -> LinkedAction | None:
        """
        A link that has never worked is only tried in simulation.

        :return: An action with the action of CRAM that carries it out, or None if CRAM
            has none that works with such things.
        """
        is_trial = issubclass(self.executor_type, SimulatedPlanExecutor)
        for skill in self._skills_for(frame=action.frame):
            linked = LinkedAction(action=action, skill=skill)
            if linked.suits and (skill.is_confirmed or is_trial):
                return linked
        return None

    def goes_without(self, frame: KnownAction, role: str) -> bool:
        skills = self._skills_for(frame=frame)
        return any(role not in each.roles.values() for each in skills)

    def _skills_for(self, *, frame: KnownAction) -> list[Skill]:
        """
        :return: What carries an action of the frames out, the best first.
        """
        changes = (f"{each.slot} becomes {each.becomes}" for each in frame.changes)
        return self.skills.skills_for(frame=frame, changes=tuple(changes))

    def errand(
        self, *, action: Bring | FrameAction, goal: GoalInWorld
    ) -> Errand | None:
        """
        :return: A step with the actions of CRAM that carry it out, or None if CRAM has
            none for a part of it.
        """
        linked = [self.linked(action=each) for each in hand_actions(action=action)]
        if None in linked:
            return None
        return Errand(linked=tuple(linked), goal=goal)

    def cannot_do(self, *, action: FrameAction) -> bool:
        return self.linked(action=action) is None

    def observe(self, *, action: Bring | FrameAction, succeeded: bool) -> None:
        if self._found_out_why:
            return
        parts = hand_actions(action=action)
        for each in parts if succeeded else parts[-1:]:
            linked = self.linked(action=each)
            if linked is not None:
                self.skills.observe(skill=linked.skill, succeeded=succeeded)

    # %% doing it

    def carry_out(self, *, action: Bring | FrameAction, goal: GoalInWorld) -> bool:
        """
        If a link to CRAM fails that has never worked, the next one is tried at once.
        """
        self._found_out_why = False
        errand = self.errand(action=action, goal=goal)
        while errand is not None:
            if self._run(errand=errand):
                self._found_out_why = False
                return True
            failed = self._what_failed(errand=errand)
            self.skills.observe(skill=failed.skill, succeeded=False)
            self._found_out_why = True
            following = self.errand(action=action, goal=goal)
            if following is None or failed.skill in [
                each.skill for each in following.linked
            ]:
                break
            errand = following
        if errand is None:
            return False
        if errand.last.action.released is None or not self._is_held(thing=errand.thing):
            return False
        room = Surroundings(
            world=goal.world, frames=goal.frames, before=PartsBefore(world=goal.world)
        )
        aside = next(iter(goal.asides(room=room)), None)
        if aside is not None:
            put_aside = replace(errand.last, destination=aside)
            self._run(errand=Errand(linked=(put_aside,), goal=goal))
        return False

    def _what_failed(self, *, errand: Errand) -> LinkedAction:
        """
        :return: The part of an errand that went wrong: taking the thing if no hand
            holds it, and what comes then otherwise.
        """
        first = errand.linked[0]
        taken = first.action.taken
        if taken is not None and not self._is_held(thing=taken):
            return first
        return errand.last

    def _run(self, *, errand: Errand) -> bool:
        """
        :return: Whether Coraplex could do the errand.
        """
        executor = self._executor()
        return self._carry_out(
            executor=executor,
            errand=errand,
            steps=self._steps(errand=errand, executor=executor),
        )

    def _executor(self) -> PlanExecutor:
        """
        :return: What runs the movements of one errand, without hitting anything.
        """
        context = StatechartContext.with_extensions(
            world=self.robot._world,
            extensions=[RobotAccess(robot=self.robot), StatementGrounding()],
        )
        executor = self.executor_type(context=context, collision_avoidance=True)
        executor.extensions.extend(self.watchers)
        return executor

    def _steps(
        self,
        *,
        errand: Errand,
        executor: PlanExecutor,
        clearances: Mapping[str, float] | None = None,
        keeps_upright: bool = False,
    ) -> list[StatechartNode | Match]:
        """
        :param clearances: How far the base stays away from furniture on the way to each
            action of CRAM, by its name, in metres.
        :param keeps_upright: Whether the hand with a thing is pulled in without tilting
            it before the robot drives.
        :return: The steps of an errand, without picking up what is in a hand already.
        """
        writer = StatementWriter(
            context=executor.context,
            places=Places(goal=errand.goal),
            clearances=clearances or {},
        )
        statements = [
            writer.statement(linked=each) for each in self._still_to_do(errand=errand)
        ]
        return self.with_arms_out_of_the_way(
            statements=statements, errand=errand, keeps_upright=keeps_upright
        )

    def _still_to_do(self, *, errand: Errand) -> tuple[LinkedAction, ...]:
        """
        :return: The parts of an errand, without taking what is in a hand already.
        """
        return tuple(
            each
            for each in errand.linked
            if each.action.taken is None or not self._is_held(thing=each.action.taken)
        )

    def with_arms_out_of_the_way(
        self,
        *,
        statements: list[Match],
        errand: Errand,
        keeps_upright: bool = False,
    ) -> list[StatechartNode | Match]:
        """
        Every statement begins with driving, and nobody drives with an arm stretched out
        or reaches far with the torso down. So the arms are pulled in before and after
        each, whatever it does.

        :param keeps_upright: As in :meth:`_steps`.
        :return: The statements with that between them.
        """
        is_holding = keeps_upright and self._holds_any(errand=errand)
        steps = [self._park(errand=errand, keeps_upright=is_holding), *self._rise()]
        for number, each in enumerate(statements):
            if number:
                steps.append(self._park(errand=errand, keeps_upright=keeps_upright))
            steps.append(each)
        return [*steps, self._park(errand=errand)]

    def _holds_any(self, *, errand: Errand) -> bool:
        """
        :return: Whether a hand holds something for an errand already.
        """
        return any(self._is_held(thing=each) for each in errand.held)

    def _rise(self) -> list[MoveTorsoAction]:
        """
        :return: Raising the torso, if the robot has one that can.
        """
        torso = getattr(self.robot, "torso", None)
        if torso is None:
            return []
        return [MoveTorsoAction(torso_state=TorsoState.HIGH)]

    def _busy_arms(self, *, errand: Errand | None = None) -> list[Arm]:
        """
        :param errand: What is brought now, if anything is.
        :return: The arms that still hold something else, after it could not be put
            down.
        """
        expected = [None]
        if errand is not None:
            expected += [each.root for each in errand.held]
        return [
            arm
            for arm in self.robot.all_arms
            if arm.end_effector.held_body not in expected
        ]

    def _park(
        self, *, errand: Errand | None = None, keeps_upright: bool = False
    ) -> ParkArmsAction | DrawInArmsAction:
        """
        :param keeps_upright: Whether what is in the hands must not be tilted.
        :return: Pulling the arms in, so that they hit nothing on the way, but not one
            that still holds something else, since that would tilt it.
        """
        busy = self._busy_arms(errand=errand)
        pull_in = DrawInArmsAction if keeps_upright else ParkArmsAction
        return pull_in(arms=[arm for arm in self.robot.all_arms if arm not in busy])

    def _carry_out(
        self,
        *,
        executor: PlanExecutor,
        steps: list[StatechartNode | Match],
        errand: Errand | None = None,
    ) -> bool:
        """
        What another hand still holds stays upright meanwhile, since it may be full.

        :return: Whether the robot could do all of the steps, which it cannot begin
            without a free hand.
        """
        if len(self._busy_arms(errand=errand)) == len(self.robot.all_arms):
            return False
        self._back_off()
        keep_upright = [
            KeepHeldBodyUpright(
                root_link=self.robot._world.root, end_effector=arm.end_effector
            )
            for arm in self._busy_arms(errand=errand)
        ]
        whole = Sequence(nodes=steps)
        if keep_upright:
            whole = Parallel(nodes=[whole, *keep_upright])
        statechart = Statechart(context=executor.context)
        statechart.add_node(node=whole)
        executor.compile(statechart=statechart)
        outcome = executor.attempt()
        if not outcome.succeeded:
            what = "arms" if errand is None else str(errand.last.action)
            failure = outcome.failure
            self.failures.append(f"{what}: {type(failure).__name__}: {failure}")
        return outcome.succeeded

    def _back_off(self) -> None:
        """
        Take a hand back that a failure has left in something, since nothing else could
        begin.
        """
        steps = BackingOff(robot=self.robot).steps()
        if steps:
            executor = self._executor()
            statechart = Statechart(context=executor.context)
            statechart.add_node(node=Sequence(nodes=steps))
            executor.compile(statechart=statechart)
            executor.attempt()

    def _is_held(self, *, thing: IsGraspable) -> bool:
        """
        :return: Whether the thing is in a hand of the robot.
        """
        arm = variable(Arm, domain=self.robot.all_arms)
        holds = GripperHolds(end_effector=arm.end_effector, body=thing.root)
        return bool(entity(arm).where(holds).tolist())


# %% the whole goal


@dataclass(kw_only=True)
class DoneStep:
    """
    A step that was carried out, and whether it worked.
    """

    step: PlannedStep
    """
    The step.
    """

    succeeded: bool
    """
    Whether the digital twin shows afterwards what the step was for. What nobody can see
    there counts as done if the robot could do it.
    """


@dataclass(kw_only=True)
class Report:
    """
    How reaching a goal went.
    """

    done: tuple[DoneStep, ...]
    """
    What was done, in this order.
    """

    still_missing: tuple[Any, ...]
    """
    What is not so at the end.
    """

    not_known_here: tuple[Any, ...]
    """
    What belongs to the goal and could not be checked.
    """

    not_met: tuple[Need, ...] = ()
    """
    What would have been needed for something that is missing, and nothing brought about.
    """

    missing_skills: tuple[FrameAction, ...] = ()
    """
    What would have had to be done and CRAM has no action for.
    """

    plans: tuple[Revision, ...] = ()
    """
    The first plan, and each one that was different from the one before.
    """

    @property
    def reached_goal(self) -> bool:
        """
        Whether everything that can be checked is so.
        """
        return not self.still_missing


@dataclass(kw_only=True)
class Reacher:
    """
    Reaches a goal: it plans, does the first step, looks at the digital twin and plans
    again.
    """

    carrier: Carrier
    """
    What carries the steps out.
    """

    from_frames: NeedsFromFrames
    """
    What the frames say that the actions need, and what was observed about it.
    """

    tried: list[Attempt | FailedDeed | NoSkill] = field(
        default_factory=list, init=False
    )
    """
    What was tried since the start.

    Nothing is brought to the same spot twice, and nothing that did not work is tried
    again, so it always comes to an end.
    """

    opened: list[HasMovableJoint] = field(default_factory=list, init=False)
    """
    What was opened since the start, and is shut in the end.
    """

    noted: State = field(default_factory=State, init=False)
    """
    What was done since the start and cannot be seen in the digital twin.
    """

    revisions: list[Revision] = field(default_factory=list, init=False)
    """
    The first plan, and each one that was different from the one before.
    """

    missing_skills: list[FrameAction] = field(default_factory=list, init=False)
    """
    What had to be done and there was no skill for.
    """

    once_reached: set[str] = field(default_factory=set, init=False)
    """
    The parts of the goal that were so at some time.
    """

    before: PartsBefore = field(init=False)
    """
    Knows which doors and drawers are in front of things.
    """

    @classmethod
    def from_known(
        cls, *, frames: Frames, carrier: Carrier, model: Model | None = None
    ) -> Self:
        """
        :param frames: What is known of actions.
        :param model: The language model that is asked how something is brought about
            that no frame tells.
        """
        needs = NeedsFromFrames(frames=frames, model=model)
        return cls(carrier=carrier, from_frames=needs)

    def reach_condition(self, *, condition: ConditionType, world: World) -> Report:
        """
        :param condition: What is to be so, in EQL.
        :return: What was done, and what is still not so.
        """
        frames = self.from_frames.frames
        return self.reach_in_world(
            look=lambda: ConditionInWorld(
                condition=condition, world=world, known=frames
            )
        )

    def reach_state(
        self,
        *,
        word: str,
        world: World,
        fillers: Mapping[str, HasRootBody] | None = None,
    ) -> Report:
        """
        :param word: How the room should be, in a word such as ``tidy``. If no frame is
            about it, the language model is asked to describe it.
        :param fillers: The surfaces that are meant, by the slots of the frame, such as
            ``place``.
        :return: What was done, and what is still not so.
        """
        goal = RoomStateInWorld.from_word(
            word=word,
            world=world,
            known=self.from_frames.frames,
            model=self.from_frames.model,
            fillers=fillers,
        )
        return self.reach_in_world(look=lambda: goal)

    def reach_in_world(self, *, look: Callable[[], GoalInWorld]) -> Report:
        """
        :param look: Compares the goal with the world as it is then.
        :return: What was done, and what is still not so.
        """
        goal = look()
        self.tried, self.opened, self.revisions = [], [], []
        self.noted, self.missing_skills, self.once_reached = State(), [], set()
        self.before = PartsBefore(world=goal.world)
        done, seen, plan, number, last = [], set(), None, 0, None
        while True:
            goal = look()
            planner = self._planner(goal=goal)
            step = planner.next_step(state=self.noted)
            missing = planner.words_of_missing(state=self.noted)
            number += 1
            if plan is None or not plan.goes_on_with(
                number=number, step=step, missing=missing
            ):
                plan, number = planner.plan(state=self.noted), 0
                self._write_down(plan=plan, last=last)
            if step is None:
                break
            moment = planner.moment(step=step, state=self.noted)
            if moment in seen:
                break
            unable = self._first_without_skill(steps=(step, *plan.steps[number:]))
            if unable is not None:
                self.missing_skills.append(unable)
                self.tried.append(NoSkill(frame=unable.frame.name, deed=unable.deed))
                plan, last = None, DoneStep(step=step, succeeded=False)
                continue
            seen.add(moment)
            last = self._do(step=step, goal=goal)
            done.append(last)
            if last.succeeded:
                for need in step.went_without:
                    self.from_frames.went_without(need=need, action=step.action)
        missing = tuple(goal.missing(state=self.noted))
        return Report(
            done=tuple(done),
            still_missing=missing,
            not_known_here=goal.not_known_here,
            not_met=tuple(planner.cannot_be_met.values()) if missing else (),
            missing_skills=tuple(self.missing_skills),
            plans=tuple(self.revisions),
        )

    def _planner(self, *, goal: GoalInWorld) -> Planner:
        """
        :return: What plans from the world as it is now, and knows what was tried.
        """
        self.before.look_again()
        return Planner(
            comparison=goal,
            tried=self.tried,
            opened=self.opened,
            once_reached=self.once_reached,
            from_frames=self.from_frames,
            before=self.before,
            goes_without=self.carrier.goes_without,
        )

    def _first_without_skill(
        self, *, steps: tuple[PlannedStep, ...]
    ) -> FrameAction | None:
        """
        Nothing is begun that cannot be finished.

        :return: The first part of a plan that the carrier has no skill for.
        """
        found = (self._without_skill(step=each) for each in steps)
        return next((each for each in found if each is not None), None)

    def _without_skill(self, *, step: PlannedStep) -> FrameAction | None:
        """
        :return: The first part of a step that the carrier has no skill for.
        """
        return next(
            (each for each in step.hand_actions if self.carrier.cannot_do(action=each)),
            None,
        )

    def _write_down(self, *, plan: Plan, last: DoneStep | None) -> None:
        """
        Keep a plan if it is the first, or not what was left of the one before.
        """
        written = self.written(plan=plan)
        if not self.revisions:
            self.revisions.append(Revision(number=1, written=written))
            return
        if last is None:
            return
        revision = revision_after(
            before=self.revisions[-1],
            done=last.step,
            succeeded=last.succeeded,
            written=written,
        )
        if revision is not None:
            self.revisions.append(revision)

    def written(self, *, plan: Plan) -> WrittenPlan:
        """
        :return: A plan with the actions of CRAM that carry it out.
        """
        steps = []
        for step in plan.steps:
            linked = []
            for action in step.hand_actions:
                link = self.carrier.linked(action=action)
                if link is None:
                    break
                linked.append(link)
            missing = self._without_skill(step=step)
            steps.append(
                WrittenStep(step=step, linked=tuple(linked), missing_skill=missing)
            )
        return WrittenPlan(plan=plan, steps=tuple(steps))

    # %% one step

    def _do(self, *, step: PlannedStep, goal: GoalInWorld) -> DoneStep:
        """
        Carry out one step, look whether it worked, and remember it.

        :return: The step, and whether it worked.
        """
        action = step.action
        was_done = self.carrier.carry_out(action=action, goal=goal)
        last = step.hand_actions[-1]
        succeeded = all(
            each.is_met(state=State()) if each.can_be_checked else was_done
            for each in last.shown
        )
        self.carrier.observe(action=action, succeeded=succeeded)
        if succeeded:
            notes = [each for each in last.changes if is_only_noted(condition=each)]
            self.noted = self.noted.add_facts(*notes)
            if last.opened is not None:
                self.opened.append(last.opened)
        if isinstance(action, Bring):
            self.tried.append(Attempt(thing=action.thing, spot=action.spot))
        elif not succeeded:
            self.tried.append(FailedDeed(deed=last.deed))
        return DoneStep(step=step, succeeded=succeeded)


@dataclass(kw_only=True)
class TableSetter(Reacher):
    """
    Reaches a table that is set, as the frames say that a meal needs it.
    """

    settings: SettingsFromFrames
    """
    What the frames say about a table that is set.
    """

    model: Model | None = None
    """
    The language model that is asked what an action needs that has no frame.
    """

    from_frames: NeedsFromFrames = field(init=False)
    """
    What the frames say that the actions need, and what was observed about it.
    """

    def __post_init__(self) -> None:
        self.from_frames = NeedsFromFrames(
            frames=self.settings.frames, model=self.model
        )

    def reach(self, *, goal: SetTable) -> Report:
        """
        :param goal: How the table should be.
        :return: What was done, and what is still missing.
        """
        first = Comparison(goal=goal, settings=self.settings)
        return self.reach_in_world(look=first.look_again)
