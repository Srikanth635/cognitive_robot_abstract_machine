"""
Setting a table for two as a scripted model writes it: the views of the activity in
general, and what one home changes of them.
"""

from __future__ import annotations

from typing_extensions import Any

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import ActivityViews, ActivityViewWriter
from llm_reasoner.planner.home_kinds import HomeKinds
from llm_reasoner.tools import ToolRequest

from ..scripted_client import ScriptedToolClient
from .table_for_two import (
    HeldKind,
    TableForTwo,
    arrangement_statement,
    home_statement,
    instructions,
    needs_statement,
)


# %% asking a scripted model
def stating(*, arguments: dict[str, Any]) -> ModelTurn:
    """
    :return: A turn in which a model states the arguments as fragments.
    """
    tool = GiveAnswer(definition_file=SliceWriterFile.STATE_FRAGMENTS).definition.name
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call_1", tool_name=tool, arguments=arguments)
        ]
    )


def writer_stating(
    *, statement: dict[str, Any], profiles: ActionProfiles
) -> ActivityViewWriter:
    """
    :return: A writer of the views of an activity whose model states the statement.
    """
    return ActivityViewWriter(
        writer=SliceWriter(
            profiles=profiles,
            client=ScriptedToolClient(turns=[stating(arguments=statement)]),
            suite=StereotypeSuite.from_vocabulary(
                vocabulary=profiles.queries.vocabulary
            ),
        )
    )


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
    ).write_for_home(
        stereotype=in_home,
        instructions=instructions(),
        kinds=HomeKinds(count_by_kind={kind.value: 2 for kind in HeldKind}),
    )
    return in_home
