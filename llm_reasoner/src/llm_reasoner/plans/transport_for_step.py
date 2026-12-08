"""
The plan carrying out one step of an activity that brings a thing to its place: the
robot fetches a thing of the step's kind and delivers it to a spot where it fills its
slot, the reasoner's orchestrator deciding what the two stages leave open.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanOutcome
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.resting_spots import NoSpotReason, RestingSpotFinder
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import StepToCarryOut
from llm_reasoner.planner.goal_check import GoalChecker, LaidActivity, SlotToFill
from llm_reasoner.plans.exceptions import SlotNotBroughtByStep
from llm_reasoner.plans.stage_actions import CarryAndPlaceAction, StandAndPickUpAction
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.resolver.context import Task


# %% what a transport comes to
class TransportStage(StrEnum):
    """
    The stages of a transport, each in the words the orchestrator is told it by.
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
class TransportOutcome:
    """
    How the transport for a step ended.
    """

    fetch: PlanOutcome
    """
    How fetching the thing ended.
    """

    deliver: PlanOutcome | None
    """
    How delivering the thing ended; ``None`` when the transport stopped before.
    """

    thing: str | None
    """
    The handle of the thing fetched; ``None`` when none was.
    """

    arm: str | None
    """
    The handle of the arm that fetched it; ``None`` when none did.
    """

    no_spot_reason: NoSpotReason | None
    """
    Why the thing fetched was offered no spot to be put down at; ``None`` when it was
    offered one or nothing was fetched.
    """

    @property
    def succeeded(self) -> bool:
        """
        Whether the thing was fetched and delivered.
        """
        return (
            self.fetch.succeeded and self.deliver is not None and self.deliver.succeeded
        )


# %% the plan
@dataclass(kw_only=True)
class TransportForStep:
    """
    The robot fetches a thing that lies free of the kind filling one slot
    :attr:`step` brings a thing for, and delivers it to where it fills that slot, each
    of the two stages tried in kinematic simulation with :attr:`orchestrator` giving
    what it leaves open.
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
        Run the two stages one after the other, the robot avoiding collisions.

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
        fetch = self._attempt(
            stage=TransportStage.FETCH,
            slot=slot,
            action=self._fetch(things=free_things),
        )
        held = [
            (thing, arm)
            for arm in self.robot.all_arms
            for thing in self.belief_state.relations.things_held_by_gripper(
                gripper=arm.end_effector
            )
            if any(thing is free for free in free_things)
        ]
        if not fetch.succeeded or not held:
            return TransportOutcome(
                fetch=fetch, deliver=None, thing=None, arm=None, no_spot_reason=None
            )
        thing, arm = held[0]
        handles = self.belief_state.handles
        found = RestingSpotFinder(belief_state=self.belief_state).spots(
            slot=slot, thing=handles.handle_of(individual=thing)
        )
        self.belief_state.spots.offer(thing=thing, spots=found.spots)
        return TransportOutcome(
            fetch=fetch,
            deliver=self._attempt(
                stage=TransportStage.DELIVER,
                slot=slot,
                action=self._deliver(thing=thing, arm=arm),
            )
            if found.spots
            else None,
            thing=handles.handle_of(individual=thing),
            arm=handles.handle_of(individual=arm),
            no_spot_reason=found.reason_for_none,
        )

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

    def _fetch(self, *, things: list[IsGraspable]) -> StandAndPickUpAction:
        """
        :return: The fetch of one of the things, left open where the robot stands, by
            which grasp of which thing it takes hold and with which arm.
        """
        return a(StandAndPickUpAction)(
            navigate=a(NavigateAction)(planar_goal_pose=...),
            pick_up=a(PickUpAction)(
                grasp_candidate=variable(
                    GraspCandidate,
                    domain=[
                        grasp
                        for thing in things
                        for grasp in self.belief_state.grasps.grasps_of(graspable=thing)
                    ],
                ),
                arm=variable(Arm, domain=self.robot.all_arms),
            ),
        )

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

    def _attempt(
        self, *, stage: TransportStage, slot: SlotToFill, action: StatechartNode
    ) -> PlanOutcome:
        """
        :param stage: The stage the action is of.
        :param slot: The slot the thing brought fills.
        :param action: The action of the stage, with what it leaves open.
        :return: How the action ended, run between parked arms in kinematic simulation
            with the orchestrator told what the stage serves.
        """
        executor = KinematicallySimulatedPlanExecutor(
            context=StatechartContext.with_extensions(
                world=self.belief_state.world,
                extensions=[
                    RobotAccess(robot=self.robot),
                    StatementGrounding(
                        query_backend=LanguageModelBackend(
                            orchestrator=self.orchestrator,
                            task=self.task(stage=stage, slot=slot),
                        )
                    ),
                ],
            ),
            collision_avoidance=True,
        )
        statechart = Statechart(context=executor.context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=self.robot.all_arms),
                    action,
                    ParkArmsAction(arms=self.robot.all_arms),
                ]
            )
        )
        executor.compile(statechart=statechart)
        return executor.attempt()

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
