"""
Planning an activity for one home from a task in words: the instructions a person would
follow, the activity described in general and then for the home, how far it is done
there, the steps still to carry out, and how those steps relate to the instructions.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import ActivityViews, ActivityViewWriter
from llm_reasoner.planner.frame_checks import GoalCheck
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.planner.home_to_check import HomeToCheck
from llm_reasoner.planner.instruction_store import InstructionStore
from llm_reasoner.planner.instructions import InstructionWriter, WrittenInstructions
from llm_reasoner.planner.step_account import StepAccount, StepAccountWriter
from llm_reasoner.planner.steps_view import SlotStandings


# %% what planning gives
@dataclass(frozen=True, kw_only=True)
class PlannedActivity:
    """
    An activity planned for one home, with everything its plan rests on.
    """

    instructions: WrittenInstructions
    """
    The instructions a person would follow, written for any home.
    """

    in_general: ActivityStereotype
    """
    The activity as described for any home: what it needs and how its things are
    arranged.
    """

    in_home: ActivityStereotype
    """
    A copy of :attr:`in_general` with what the home changes of it and the steps still to
    carry out there.
    """

    goal_check: GoalCheck
    """
    How far the activity was done in the home when its steps were written.
    """

    step_account: StepAccount
    """
    How the steps relate to the instructions.
    """


# %% the planner
@dataclass(kw_only=True)
class ActivityPlanner:
    """
    Plans an activity for a home by asking language models for each part of the plan,
    every part checked before the next is asked for.

    .. note:: What the models state stays a hypothesis; the home is only read.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the activity is described in.
    """

    instruction_writer: InstructionWriter
    """
    Writes the instructions for the task.
    """

    instruction_store: InstructionStore
    """
    Keeps every set of instructions written.
    """

    view_writer: ActivityViewWriter
    """
    Writes each view of the activity.
    """

    account_writer: StepAccountWriter
    """
    Says how the steps relate to the instructions.
    """

    def plan(self, *, task: str, home: HomeToCheck) -> PlannedActivity:
        """
        :param task: The task, in words.
        :param home: The home the activity is carried out in.
        :return: The activity planned for the home.
        :raises AnswerRepairsExhausted: When a model's statement is refused after the
            repairs allowed.
        """
        instructions = self.instruction_writer.write(task=task)
        self.instruction_store.keep(instructions=instructions)
        in_general = ActivityStereotype.from_activity(
            activity=task, vocabulary=self.vocabulary
        )
        for view in (ActivityViews.needs, ActivityViews.arrangement):
            self.view_writer.write(
                stereotype=in_general, instructions=instructions, view=view
            )
        in_home = in_general.duplicate()
        self.view_writer.write(
            stereotype=in_home,
            instructions=instructions,
            view=ActivityViews.home(kinds=home.kinds()),
        )
        goal_check = GoalChecker(home=home).check(stereotype=in_home)
        self.view_writer.write(
            stereotype=in_home,
            instructions=instructions,
            view=ActivityViews.steps(
                standings=SlotStandings.from_goal_check(
                    stereotype=in_home, goal_check=goal_check
                )
            ),
        )
        return PlannedActivity(
            instructions=instructions,
            in_general=in_general,
            in_home=in_home,
            goal_check=goal_check,
            step_account=self.account_writer.write(
                instructions=instructions, stereotype=in_home
            ),
        )
