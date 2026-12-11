"""
Planning setting a table for two for a home with nothing laid, every model scripted: the
instructions kept, the general description and its copy for the home, the steps still to
carry out there, and how they relate to the instructions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.activity_planner import PlannedActivity
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.planner.instruction_store import InstructionStore
from llm_reasoner.planner.step_account import StatedAccount

from .table_for_two import NeededThing, TableForTwo, account_statement, step_name
from .written_activity import home_with_nothing_laid, planner_stating


# %% the planned activity
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def store_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    :return: The directory the planner keeps its instructions in.
    """
    return tmp_path_factory.mktemp("instructions")


@pytest.fixture(scope="module")
def planned(profiles: ActionProfiles, store_directory: Path) -> PlannedActivity:
    """
    :return: Setting a table for two as planned for a home with nothing laid.
    """
    return planner_stating(profiles=profiles, directory=store_directory).plan(
        task=TableForTwo.ACTIVITY, home=home_with_nothing_laid()
    )


# %% what planning gives
def test_the_steps_still_to_carry_out_are_written_for_the_home(
    planned: PlannedActivity,
) -> None:
    assert [
        planned.in_home.identifier(fragment=step)
        for step in planned.in_home.description.has_step
    ] == [step_name(key=NeededThing.PLATE), step_name(key=NeededThing.FORK)]


def test_the_description_in_general_is_left_without_the_home_and_its_steps(
    planned: PlannedActivity,
) -> None:
    assert (
        list(planned.in_general.description.has_step),
        len(planned.in_general.fragments) < len(planned.in_home.fragments),
    ) == ([], True)


def test_the_goal_check_the_steps_were_written_against_is_kept(
    planned: PlannedActivity,
) -> None:
    assert planned.goal_check == GoalChecker(home=home_with_nothing_laid()).check(
        stereotype=planned.in_home
    )


def test_the_instructions_written_are_kept(
    planned: PlannedActivity, store_directory: Path
) -> None:
    assert InstructionStore(directory=store_directory).kept() == [planned.instructions]


def test_the_steps_are_accounted_for_against_the_instructions(
    planned: PlannedActivity,
) -> None:
    stated = StatedAccount.from_statement(stated=account_statement())

    assert (
        planned.step_account.carried_out,
        planned.step_account.dropped,
        planned.step_account.added,
    ) == (stated.carried_out, stated.dropped, stated.added)
