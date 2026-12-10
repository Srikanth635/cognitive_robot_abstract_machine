"""
The plan carrying out one step of an activity that brings a thing to its place: the
robot fetches a thing of the step's kind and delivers it to a spot where it fills its
slot, the reasoner's orchestrator deciding what the two stages leave open.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from coraplex.robot_plans.actions.base import Action
from krrood.entity_query_language.factories import a, variable
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

from llm_reasoner.belief_state.believed_home import BelievedHome, SupposedPlace
from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.resting_spots import NoSpotReason, RestingSpotFinder
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.trials import TrialRequest, TrialRunner, TriedAction
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import StepToCarryOut
from llm_reasoner.planner.goal_check import GoalChecker, LaidActivity, SlotToFill
from llm_reasoner.plans.exceptions import SlotNotBroughtByStep
from llm_reasoner.plans.stage_actions import (
    CarryAndPlaceAction,
    StandAndPickUpAction,
    WayOfFetching,
)
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.resolver.context import Task


# %% what a transport comes to
class TransportStage(StrEnum):
    """
    The stages of a transport, each in the words the orchestrator is told it by.
    """

    WAY_OF_FETCHING = (
        "This chooses how the robot fetches the thing to bring: one of the kinds of "
        "fetching offered, each said by its description. Choose from what you find of "
        "the things, what they rest on and the gripper, such as whether the gripper can "
        "take hold of a thing where it lies; the values of the way chosen are asked "
        "for next."
    )
    """
    The way the robot fetches a thing of the kind the step brings.
    """

    FETCH = (
        "This action fetches the thing to bring: the robot drives to where it stands "
        "and picks the thing up. Which grasp an arm reaches depends on where the "
        "robot stands: pair a standing pose only with the arm and the grasp it was "
        "found to work with. Your proposals are tried in simulation in the order you "
        "give them and the first that works is carried out, so give several."
    )
    """
    The robot picks up a thing of the kind the step brings.
    """

    DELIVER = (
        "This action delivers the thing the robot holds: the robot carries it to where "
        "it stands and puts it down at one of the spots offered for it. Which spot "
        "the arm reaches depends on where the robot stands: pair a standing pose only "
        "with the spot it was found to work for. Your proposals are tried in "
        "simulation in the order you give them and the first that works is carried "
        "out, so give several."
    )
    """
    The robot puts the thing it fetched down where it fills its slot.
    """


@dataclass(frozen=True, kw_only=True)
class Rehearsal:
    """
    One fetch and delivery tried together in a hypothetical world in Isaac.
    """

    trial_number: int
    """
    The number of the trial the inner world ran them in.
    """

    ran_through: bool
    """
    Whether every action of the trial ran and succeeded.
    """

    fills_the_slot: bool
    """
    Whether, where the trial left it, the thing fills its slot by the goal check.
    """

    other_things_moved: dict[str, float]
    """
    How far each other object lying free moved during the trial, in metres, by its
    handle; measured only, judged nowhere.
    """

    @property
    def worked(self) -> bool:
        """
        Whether the trial ran through and left the thing filling its slot.
        """
        return self.ran_through and self.fills_the_slot


@dataclass(frozen=True, kw_only=True)
class UnsettledStage:
    """
    A stage the orchestrator left open: it found no value for some of its slots.
    """

    stage: TransportStage
    """
    The stage.
    """

    slots_left_open: list[str]
    """
    The access paths of the slots it found no value for.
    """

    reason: str
    """
    The orchestrator's answer, in words.
    """


@dataclass(frozen=True, kw_only=True)
class TransportOutcome:
    """
    How the transport for a step ended.
    """

    rehearsals: list[Rehearsal]
    """
    The fetches and deliveries tried in Isaac, in the order tried.
    """

    carried_out: PlanOutcome | None
    """
    How carrying out the first pair that worked ended in the believed world; ``None``
    when none worked.
    """

    thing: str | None
    """
    The handle of the thing carried; ``None`` when nothing was carried out.
    """

    arm: str | None
    """
    The handle of the arm that carried it; ``None`` when nothing was carried out.
    """

    no_spot_reasons: dict[str, NoSpotReason]
    """
    Why a thing a fetch would take was offered no spot, by the thing's handle.
    """

    unsettled: list[UnsettledStage] = field(default_factory=list)
    """
    The stages the orchestrator left open, in the order asked.
    """

    @property
    def succeeded(self) -> bool:
        """
        Whether a pair that worked in Isaac was carried out in the believed world.
        """
        return self.carried_out is not None and self.carried_out.succeeded


# %% the plan
@dataclass(kw_only=True)
class TransportForStep:
    """
    The robot fetches a thing that lies free of the kind filling one slot
    :attr:`step` brings a thing for, and delivers it to where it fills that slot:
    :attr:`orchestrator` settles both stages, the fetches and deliveries are tried in
    Isaac through :attr:`runner`, and the first pair that works is carried out once in
    the believed world.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the plan changes.
    """

    robot: AbstractRobot
    """
    The robot performing the plan.
    """

    orchestrator: Orchestrator
    """
    The agent asked for what the stages leave open.
    """

    runner: TrialRunner
    """
    Runs the trials of fetches and deliveries in hypothetical worlds in Isaac.
    """

    stereotype: ActivityStereotype
    """
    The description of the activity as written for the home.
    """

    step: StepToCarryOut
    """
    The step carried out.
    """

    slot_key: str
    """
    The key of the slot of :attr:`step` the thing is brought for; a step bringing
    several things takes a transport for each.
    """

    def run(self) -> TransportOutcome:
        """
        Settle the fetch, then for each fetch in turn the delivery of what it takes,
        try each pair in Isaac and carry out the first that works.

        :return: How the transport ended.
        :raises SlotNotBroughtByStep: When :attr:`step` brings nothing for
            :attr:`slot_key`.
        """
        if self.slot_key not in self.step.slot_keys:
            raise SlotNotBroughtByStep(
                step_name=self.step.step_name,
                slot_key=self.slot_key,
                slot_keys_of_step=self.step.slot_keys,
            )
        laid = GoalChecker(
            home=BelievedHome(belief_state=self.belief_state)
        ).laid_frames(stereotype=self.stereotype)
        slot = laid.laid_frame(set_number=self.step.set_number).slot_to_fill(
            slot_key=self.slot_key
        )
        free_things = self._free_things(slot=slot, laid=laid)
        rehearsals: list[Rehearsal] = []
        no_spot_reasons: dict[str, NoSpotReason] = {}
        unsettled: list[UnsettledStage] = []
        ways = self._settled(
            stage=TransportStage.WAY_OF_FETCHING,
            slot=slot,
            query=a(WayOfFetching)(kind=...),
            unsettled=unsettled,
        )
        fetches = [
            fetch
            for way in ways[:1]
            for fetch in self._settled(
                stage=TransportStage.FETCH,
                slot=slot,
                query=way.kind.query_leaving_open(
                    things=free_things,
                    grasps=[
                        grasp
                        for thing in free_things
                        for grasp in self.belief_state.grasps.grasps_of(graspable=thing)
                    ],
                    arms=self.robot.all_arms,
                ),
                unsettled=unsettled,
            )
        ]
        deliveries_by_taking: dict[tuple[int, int], list[CarryAndPlaceAction]] = {}
        handles = self.belief_state.handles
        for fetch in fetches:
            thing = self._thing_taken(fetch=fetch, things=free_things)
            arm = fetch.pick_up.arm
            taking = (id(thing), id(arm))
            if taking not in deliveries_by_taking:
                deliveries_by_taking[taking] = self._deliveries(
                    slot=slot,
                    thing=thing,
                    arm=arm,
                    no_spot_reasons=no_spot_reasons,
                    unsettled=unsettled,
                )
            for deliver in deliveries_by_taking[taking]:
                rehearsals.append(
                    self._rehearsal(
                        slot=slot, thing=thing, fetch=fetch, deliver=deliver
                    )
                )
                if rehearsals[-1].worked:
                    return TransportOutcome(
                        rehearsals=rehearsals,
                        carried_out=self._carried_out(fetch=fetch, deliver=deliver),
                        thing=handles.handle_of(individual=thing),
                        arm=handles.handle_of(individual=arm),
                        no_spot_reasons=no_spot_reasons,
                        unsettled=unsettled,
                    )
        return TransportOutcome(
            rehearsals=rehearsals,
            carried_out=None,
            thing=None,
            arm=None,
            no_spot_reasons=no_spot_reasons,
            unsettled=unsettled,
        )

    # %% settling, trying and carrying out
    def _settled(
        self,
        *,
        stage: TransportStage,
        slot: SlotToFill,
        query: Match,
        unsettled: list[UnsettledStage],
    ) -> list[Action]:
        """
        :param query: The action of the stage, with what it leaves open.
        :param unsettled: Where the stage is kept when the orchestrator leaves it open.
        :return: The actions :attr:`orchestrator` proposes for the stage, best first,
            nothing run; none when it leaves the stage open.
        """
        settled = LanguageModelBackend(
            orchestrator=self.orchestrator, task=self.task(stage=stage, slot=slot)
        ).settle(expression=query)
        resolution = settled.resolution
        if resolution is not None and resolution.slots_left_open:
            unsettled.append(
                UnsettledStage(
                    stage=stage,
                    slots_left_open=resolution.slots_left_open,
                    reason=resolution.explanation,
                )
            )
        return settled.instances

    def _deliveries(
        self,
        *,
        slot: SlotToFill,
        thing: IsGraspable,
        arm: Arm,
        no_spot_reasons: dict[str, NoSpotReason],
        unsettled: list[UnsettledStage],
    ) -> list[CarryAndPlaceAction]:
        """
        :param no_spot_reasons: Where the reason is kept when the thing is offered no
            spot.
        :param unsettled: Where the delivery is kept when the orchestrator leaves it
            open.
        :return: The deliveries of the thing by the arm :attr:`orchestrator` proposes
            among the spots offered for it; none when it is offered no spot.
        """
        handle = self.belief_state.handles.handle_of(individual=thing)
        found = RestingSpotFinder(belief_state=self.belief_state).spots(
            slot=slot, thing=handle
        )
        if not found.spots:
            no_spot_reasons[handle] = found.reason_for_none
            return []
        self.belief_state.spots.offer(thing=thing, spots=found.spots)
        return self._settled(
            stage=TransportStage.DELIVER,
            slot=slot,
            query=self._deliver(thing=thing, arm=arm),
            unsettled=unsettled,
        )

    def _rehearsal(
        self,
        *,
        slot: SlotToFill,
        thing: IsGraspable,
        fetch: StandAndPickUpAction,
        deliver: CarryAndPlaceAction,
    ) -> Rehearsal:
        """
        :return: How the fetch and the delivery went, tried together in Isaac.
        """
        (trial,) = self.runner.run_trials(
            requests=[
                TrialRequest(
                    tried_actions=[
                        TriedAction(action=action, stated_fields={})
                        for action in self._parked_between(fetch=fetch, deliver=deliver)
                    ],
                    filling=None,
                )
            ]
        )
        world = self.belief_state.world
        handles = self.belief_state.handles
        moves = {move.body_id: move for move in trial.free_object_moves}
        thing_move = moves.get(thing.root.id)
        return Rehearsal(
            trial_number=trial.number,
            ran_through=trial.ran_through,
            fills_the_slot=thing_move is not None
            and slot.supporting_thing is not None
            and slot.would_be_filled_by(
                thing=handles.handle_of(individual=thing),
                home=BelievedHome(
                    belief_state=self.belief_state,
                    supposed_place=SupposedPlace(
                        body=thing.root,
                        world_T_body=HomogeneousTransformationMatrix(
                            data=thing_move.world_T_body_at_end,
                            reference_frame=world.root,
                        ),
                        support=BodyFacts.root_entity(
                            individual=handles.individual_of(
                                handle=slot.supporting_thing
                            )
                        ),
                    ),
                ),
            ),
            other_things_moved={
                handles.handle_of(
                    individual=world.get_kinematic_structure_entity_by_id(body_id)
                ): move.distance_moved
                for body_id, move in moves.items()
                if body_id != thing.root.id
            },
        )

    def _carried_out(
        self, *, fetch: StandAndPickUpAction, deliver: CarryAndPlaceAction
    ) -> PlanOutcome:
        """
        :return: How the fetch and the delivery ended, carried out once in the believed
            world in kinematic simulation, nothing left open in them.
        """
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=self.belief_state.world,
                extensions=[RobotAccess(robot=self.robot)],
            ),
            collision_avoidance=True,
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(
            node=Sequence(nodes=self._parked_between(fetch=fetch, deliver=deliver))
        )
        executor.compile(statechart=statechart)
        return executor.attempt()

    def _parked_between(
        self, *, fetch: StandAndPickUpAction, deliver: CarryAndPlaceAction
    ) -> list[Action]:
        """
        :return: The fetch and the delivery, the arms parked before, between and after.
        """
        return [
            ParkArmsAction(arms=self.robot.all_arms),
            fetch,
            ParkArmsAction(arms=self.robot.all_arms),
            deliver,
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    @staticmethod
    def _thing_taken(
        *, fetch: StandAndPickUpAction, things: list[IsGraspable]
    ) -> IsGraspable:
        """
        :param things: The things the fetch chooses among.
        :return: The thing whose grasp the fetch takes, itself or a part of it.
        """
        graspable = fetch.pick_up.grasp_candidate.graspable
        (thing,) = [
            each
            for each in things
            if each is graspable or graspable.root in each.bodies
        ]
        return thing

    # %% the two stages
    def _free_things(
        self, *, slot: SlotToFill, laid: LaidActivity
    ) -> list[IsGraspable]:
        """
        :return: The graspable things of the kinds filling the slot that fill no slot
            of the activity yet and lie inside nothing, since the fetch opens nothing.
        """
        home = BelievedHome(belief_state=self.belief_state)
        return [
            individual
            for kind in slot.kinds
            for name in home.things_of_kind(kind=kind)
            if name not in laid.things_taken
            and isinstance(
                individual := self.belief_state.handles.individual_of(handle=name),
                IsGraspable,
            )
            and not self.belief_state.relations.enclosing_bodies(body=individual.root)
        ]

    def _deliver(self, *, thing: IsGraspable, arm: Arm) -> CarryAndPlaceAction:
        """
        :return: The delivery of the thing the arm holds, left open where the robot
            stands and at which of the spots offered for the thing it puts it down.
        """
        return a(CarryAndPlaceAction)(
            navigate=a(NavigateAction)(planar_goal_pose=...),
            place=a(PlaceAction)(
                arm=arm,
                graspable=thing,
                goal_pose=variable(
                    Pose,
                    domain=[
                        spot.pose
                        for spot in self.belief_state.spots.spots_offered(thing=thing)
                    ],
                ),
            ),
        )

    def task(self, *, stage: TransportStage, slot: SlotToFill) -> Task:
        """
        :param stage: A stage of the transport.
        :param slot: The slot the thing brought fills.
        :return: What the orchestrator is told the stage serves: the activity, the
            step, what the thing is to lie by and rest on, and the stage itself.
        """
        parts = [
            f"{self.stereotype.activity}: {self.step.step.label}",
            f"the thing brought is a {' or a '.join(slot.kinds)}",
        ]
        if slot.locating_things:
            parts.append(f"it is to lie by {', '.join(slot.locating_things)}")
        if slot.supporting_thing is not None:
            parts.append(f"it is to rest on {slot.supporting_thing}")
        return Task(goal="; ".join(parts) + ".", constraints=stage)
