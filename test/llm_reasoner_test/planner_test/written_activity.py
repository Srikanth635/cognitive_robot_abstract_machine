"""
Setting a table for two as a scripted model writes it: the views of the activity in
general, and what one home changes of them.
"""

from __future__ import annotations

from pathlib import Path

from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_planner import ActivityPlanner
from llm_reasoner.planner.activity_views import ActivityViews, ActivityViewWriter
from llm_reasoner.planner.frame_checks import GoalCheck
from llm_reasoner.planner.home_kinds import HomeKinds
from llm_reasoner.planner.instruction_store import InstructionStore
from llm_reasoner.planner.instructions import InstructionWriter, InstructionWriterFile
from llm_reasoner.planner.step_account import StepAccountFile, StepAccountWriter
from llm_reasoner.planner.steps_view import SlotStandings
from llm_reasoner.tools import ToolRequest

from ..scripted_client import ScriptedToolClient
from .stated_home import HomeOfStatedFacts
from .table_for_two import (
    HeldKind,
    TableForTwo,
    account_statement,
    arrangement_statement,
    home_statement,
    instructions,
    needs_statement,
    steps_statement,
)


# %% asking a scripted model
def tool_turn(*, definition_file: Path, arguments: dict[str, Any]) -> ModelTurn:
    """
    :param definition_file: The definition of the tool the model calls.
    :return: A turn in which a model calls the tool with the arguments.
    """
    tool = GiveAnswer(definition_file=definition_file).definition.name
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call_1", tool_name=tool, arguments=arguments)
        ]
    )


def stating(*, arguments: dict[str, Any]) -> ModelTurn:
    """
    :return: A turn in which a model states the arguments as fragments.
    """
    return tool_turn(
        definition_file=SliceWriterFile.STATE_FRAGMENTS, arguments=arguments
    )


def writer_stating_in_turn(
    *, statements: list[dict[str, Any]], profiles: ActionProfiles
) -> ActivityViewWriter:
    """
    :return: A writer of the views of an activity whose model states the statements,
        one per view asked for, in order.
    """
    return ActivityViewWriter(
        writer=SliceWriter(
            profiles=profiles,
            client=ScriptedToolClient(
                turns=[stating(arguments=statement) for statement in statements]
            ),
            suite=StereotypeSuite.from_vocabulary(
                vocabulary=profiles.queries.vocabulary
            ),
        )
    )


def writer_stating(
    *, statement: dict[str, Any], profiles: ActionProfiles
) -> ActivityViewWriter:
    """
    :return: A writer of the views of an activity whose model states the statement.
    """
    return writer_stating_in_turn(statements=[statement], profiles=profiles)


# %% the written activity
def table_for_two_in_general(
    *, profiles: ActionProfiles, resting_on_the_table: bool = False
) -> ActivityStereotype:
    """
    :param resting_on_the_table: Whether the arrangement also says that the table
        supports the plate.
    :return: The stereotype of setting a table for two holding what the activity needs
        and how its things are arranged.
    """
    stereotype = ActivityStereotype.from_activity(
        activity=TableForTwo.ACTIVITY, vocabulary=profiles.queries.vocabulary
    )
    for view, statement in (
        (ActivityViews.needs, needs_statement()),
        (
            ActivityViews.arrangement,
            arrangement_statement(resting_on_the_table=resting_on_the_table),
        ),
    ):
        writer_stating(statement=statement, profiles=profiles).write(
            stereotype=stereotype, instructions=instructions(), view=view
        )
    return stereotype


def table_for_two_in_home(
    *,
    profiles: ActionProfiles,
    statement: dict[str, Any] | None = None,
    resting_on_the_table: bool = False,
) -> ActivityStereotype:
    """
    :param statement: What the home changes, when not what :func:`home_statement`
        states.
    :param resting_on_the_table: Whether the arrangement also says that the table
        supports the plate.
    :return: A copy of the general stereotype holding what one home changes of it.
    """
    in_home = table_for_two_in_general(
        profiles=profiles, resting_on_the_table=resting_on_the_table
    ).duplicate()
    writer_stating(
        statement=home_statement() if statement is None else statement,
        profiles=profiles,
    ).write(
        stereotype=in_home,
        instructions=instructions(),
        view=ActivityViews.home(
            kinds=HomeKinds(count_by_kind={kind.value: 2 for kind in HeldKind})
        ),
    )
    return in_home


def steps_view(
    *, stereotype: ActivityStereotype, goal_check: GoalCheck
) -> DescriptionSlice:
    """
    :param stereotype: The description of an activity as written for a home.
    :param goal_check: How far the activity is done in that home.
    :return: The view of the steps still to carry out there.
    """
    return ActivityViews.steps(
        standings=SlotStandings.from_goal_check(
            stereotype=stereotype, goal_check=goal_check
        )
    )


# %% the home and the planner
def home_with_nothing_laid() -> HomeOfStatedFacts:
    """
    :return: A home with two plates, two forks, two seats and a table, nothing laid.
    """
    return HomeOfStatedFacts(
        things_by_kind={
            HeldKind.PLATE: ["plate_a", "plate_b"],
            HeldKind.FORK: ["fork_a", "fork_b"],
            HeldKind.SEAT: ["seat_a", "seat_b"],
            HeldKind.TABLE: ["table"],
        }
    )


def planner_stating(*, profiles: ActionProfiles, directory: Path) -> ActivityPlanner:
    """
    :param directory: Where the planner keeps the instructions it has written.
    :return: A planner whose models state the instructions of :func:`instructions`,
        the views of setting a table for two, its steps, and :func:`account_statement`.
    """
    return ActivityPlanner(
        vocabulary=profiles.queries.vocabulary,
        instruction_writer=InstructionWriter(
            client=ScriptedToolClient(
                turns=[
                    tool_turn(
                        definition_file=InstructionWriterFile.GIVE_INSTRUCTIONS,
                        arguments=instructions().to_statement(),
                    )
                ]
            )
        ),
        instruction_store=InstructionStore(directory=directory),
        view_writer=writer_stating_in_turn(
            statements=[
                needs_statement(),
                arrangement_statement(),
                home_statement(),
                steps_statement(),
            ],
            profiles=profiles,
        ),
        account_writer=StepAccountWriter(
            client=ScriptedToolClient(
                turns=[
                    tool_turn(
                        definition_file=StepAccountFile.GIVE_ACCOUNT,
                        arguments=account_statement(),
                    )
                ]
            )
        ),
    )
