"""
The plan carrying out an activity in a home one transport at a time: after each, how far
the activity is done is checked anew and the steps still to carry out are drawn again
from it, until the activity is done or a transport does not bring what it was for.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from semantic_digital_twin.robots.robot_parts import AbstractRobot

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.trials import TrialRunner
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import DraftPlan, StepToCarryOut
from llm_reasoner.planner.goal_check import (
    GoalCheck,
    GoalChecker,
    HomeToCheck,
    SlotState,
)
from llm_reasoner.plans.transport_for_step import TransportForStep, TransportOutcome


# %% bringing the thing of one slot
class Transporter(ABC):
    """
    Brings a thing for one slot of a step of an activity to where it fills that slot.
    """

    @abstractmethod
    def transport(
        self, *, stereotype: ActivityStereotype, step: StepToCarryOut, slot_key: str
    ) -> TransportOutcome:
        """
        :param stereotype: The description of the activity as written for the home.
        :param step: A step of the activity still to carry out.
        :param slot_key: The key of a slot the step brings a thing for.
        :return: How the transport ended.
        """


@dataclass(kw_only=True)
class RobotTransporter(Transporter):
    """
    The robot carries a transport out by :class:`TransportForStep`: settled by
    :attr:`orchestrator`, tried in Isaac through :attr:`runner`, and carried out once in
    the world it believes.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the transports change.
    """

    robot: AbstractRobot
    """
    The robot performing the transports.
    """

    orchestrator: Orchestrator
    """
    The agent asked for what a transport leaves open.
    """

    runner: TrialRunner
    """
    Runs the trials of a transport's fetches and deliveries in Isaac.
    """

    def transport(
        self, *, stereotype: ActivityStereotype, step: StepToCarryOut, slot_key: str
    ) -> TransportOutcome:
        return TransportForStep(
            belief_state=self.belief_state,
            robot=self.robot,
            orchestrator=self.orchestrator,
            runner=self.runner,
            stereotype=stereotype,
            step=step,
            slot_key=slot_key,
        ).run()


# %% what carrying out an activity comes to
class ActivityEnding(StrEnum):
    """
    Why carrying out an activity stopped.
    """

    GOAL_REACHED = "goal_reached"
    """
    Every needed slot of the activity is laid.
    """

    TRANSPORT_FAILED = "transport_failed"
    """
    The last transport did not fetch and deliver its thing.
    """

    SLOT_STILL_OPEN = "slot_still_open"
    """
    The last transport delivered its thing, but its slot is not laid.
    """

    NO_STEP_LEFT = "no_step_left"
    """
    Needed slots are not laid, and no step of the activity brings a thing for them.
    """


@dataclass(frozen=True, kw_only=True)
class SlotTransport:
    """
    One transport carried out for a slot of a step.
    """

    step: StepToCarryOut
    """
    The step the transport was carried out for.
    """

    slot_key: str
    """
    The key of the slot the transport brought a thing for.
    """

    outcome: TransportOutcome
    """
    How the transport ended.
    """


@dataclass(frozen=True, kw_only=True)
class ActivityOutcome:
    """
    How carrying out an activity ended.
    """

    transports: list[SlotTransport]
    """
    The transports carried out, in order.
    """

    ending: ActivityEnding
    """
    Why carrying out the activity stopped.
    """

    goal_check: GoalCheck
    """
    How far the activity was done when it stopped.
    """


# %% the plan
@dataclass(kw_only=True)
class TransportsForActivity:
    """
    Carries out the steps of an activity in a home one transport at a time, the first
    open slot of the first step of a draft drawn anew from the home as it stands after
    every transport; a slot counts as brought only once the home shows it laid.
    """

    home: HomeToCheck
    """
    The home the activity is carried out in, as the goal check asks it.
    """

    stereotype: ActivityStereotype
    """
    The description of the activity as written for the home, with its steps.
    """

    transporter: Transporter
    """
    Brings the thing of each slot.
    """

    def run(self) -> ActivityOutcome:
        """
        :return: The transports carried out and why they stopped: the activity done,
            the last transport failed or left its slot open, or no step brings a thing
            for the slots still open.
        """
        checker = GoalChecker(home=self.home)
        transports: list[SlotTransport] = []
        while True:
            goal_check = checker.check(stereotype=self.stereotype)
            draft = DraftPlan.from_description(
                stereotype=self.stereotype, goal_check=goal_check
            )
            ending = self._ending(
                goal_check=goal_check, draft=draft, transports=transports
            )
            if ending is not None:
                return ActivityOutcome(
                    transports=transports, ending=ending, goal_check=goal_check
                )
            (step, *_) = draft.steps
            (slot_key, *_) = step.slot_keys
            transports.append(
                SlotTransport(
                    step=step,
                    slot_key=slot_key,
                    outcome=self.transporter.transport(
                        stereotype=self.stereotype, step=step, slot_key=slot_key
                    ),
                )
            )

    @staticmethod
    def _ending(
        *, goal_check: GoalCheck, draft: DraftPlan, transports: list[SlotTransport]
    ) -> ActivityEnding | None:
        """
        :param goal_check: How far the activity is done now.
        :param draft: The steps still to carry out, drawn from it.
        :param transports: The transports carried out so far.
        :return: Why carrying out the activity stops here; ``None`` when it goes on.
        """
        if transports:
            last = transports[-1]
            if not last.outcome.succeeded:
                return ActivityEnding.TRANSPORT_FAILED
            slot_check = goal_check.frame_check(
                set_number=last.step.set_number
            ).slot_check(slot_key=last.slot_key)
            if slot_check.state is not SlotState.LAID:
                return ActivityEnding.SLOT_STILL_OPEN
        if goal_check.is_done:
            return ActivityEnding.GOAL_REACHED
        if not draft.steps:
            return ActivityEnding.NO_STEP_LEFT
        return None
