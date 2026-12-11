"""
The view of the steps of an activity, written by a scripted model for one home and
checked against how far the activity is done there, and the steps to carry out that
follow from it.
"""

from __future__ import annotations

import pytest

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.activity_views import (
    ActivityViewFile,
    ActivityViewName,
    ActivityViews,
)
from llm_reasoner.planner.draft_plan import DraftPlan
from llm_reasoner.planner.steps_view import SlotStandings, StepsCheck
from llm_reasoner.planner.frame_checks import GoalCheck
from llm_reasoner.planner.goal_check import GoalChecker

from .stated_home import HomeOfStatedFacts
from .table_for_two import (
    HeldKind,
    NeededThing,
    instructions,
    specification_name,
    step_name,
    steps_statement,
)
from .written_activity import (
    stating,
    steps_view,
    table_for_two_in_home,
    writer_stating,
)
from ..scripted_client import ScriptedToolClient
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.planner.activity_views import ActivityViewWriter


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture
def in_home(profiles: ActionProfiles) -> ActivityStereotype:
    """
    :return: Setting a table for two as one home changes it, without steps yet.
    """
    return table_for_two_in_home(profiles=profiles)


@pytest.fixture
def home() -> HomeOfStatedFacts:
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


def checked(*, home: HomeOfStatedFacts, in_home: ActivityStereotype) -> GoalCheck:
    """
    :return: How far the activity is done in the home.
    """
    return GoalChecker(home=home).check(stereotype=in_home)


def with_steps(
    *,
    in_home: ActivityStereotype,
    home: HomeOfStatedFacts,
    profiles: ActionProfiles,
    bringing: tuple[NeededThing, ...] | None = None,
) -> ActivityStereotype:
    """
    :param bringing: The things the stated steps bring, in the order of the steps,
        when not the plate and then the fork.
    :return: The stereotype after a model stated the steps for the home as it stands.
    """
    writer_stating(
        statement=steps_statement(bringing=bringing), profiles=profiles
    ).write(
        stereotype=in_home,
        instructions=instructions(),
        view=steps_view(
            stereotype=in_home, goal_check=checked(home=home, in_home=in_home)
        ),
    )
    return in_home


def repairs_after(
    *,
    refused: dict,
    in_home: ActivityStereotype,
    home: HomeOfStatedFacts,
    profiles: ActionProfiles,
) -> int:
    """
    :return: How often a statement was sent back when the model states the refused
        statement and then one that holds.
    """
    writer = ActivityViewWriter(
        writer=SliceWriter(
            profiles=profiles,
            client=ScriptedToolClient(
                turns=[
                    stating(arguments=refused),
                    stating(arguments=steps_statement()),
                ]
            ),
            suite=StereotypeSuite.from_vocabulary(
                vocabulary=profiles.queries.vocabulary
            ),
        )
    )
    return writer.write(
        stereotype=in_home,
        instructions=instructions(),
        view=steps_view(
            stereotype=in_home, goal_check=checked(home=home, in_home=in_home)
        ),
    ).repairs


# %% what the view writes
def test_the_description_holds_a_step_for_each_thing_to_bring(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    written = with_steps(in_home=in_home, home=home, profiles=profiles)

    assert sorted(
        written.identifier(fragment=step) for step in written.description.has_step
    ) == sorted(step_name(key=key) for key in (NeededThing.PLATE, NeededThing.FORK))
    assert {step.has_action_kind for step in written.description.has_step} == {
        ActionKind.TRANSPORTING
    }


def test_a_step_names_the_step_it_directly_precedes(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    named = with_steps(
        in_home=in_home, home=home, profiles=profiles
    ).fragments_by_identifier()

    assert named[step_name(key=NeededThing.PLATE)].directly_precedes == [
        named[step_name(key=NeededThing.FORK)]
    ]


# %% the steps to carry out
def carried_out(*, plan: DraftPlan) -> list[tuple[str, int | None]]:
    """
    :return: The name of every step of the plan with the set it is carried out for.
    """
    return [(each.step_name, each.set_number) for each in plan.steps]


def test_with_nothing_laid_every_step_is_carried_out_for_each_set_in_turn(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    written = with_steps(in_home=in_home, home=home, profiles=profiles)

    plan = DraftPlan.from_description(
        stereotype=written, goal_check=checked(home=home, in_home=written)
    )

    assert carried_out(plan=plan) == [
        (step_name(key=NeededThing.PLATE), 0),
        (step_name(key=NeededThing.FORK), 0),
        (step_name(key=NeededThing.PLATE), 1),
        (step_name(key=NeededThing.FORK), 1),
    ]


def test_a_step_whose_thing_is_laid_at_a_seat_is_not_carried_out_there(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    written = with_steps(in_home=in_home, home=home, profiles=profiles)
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))}

    plan = DraftPlan.from_description(
        stereotype=written, goal_check=checked(home=home, in_home=written)
    )

    assert carried_out(plan=plan) == [
        (step_name(key=NeededThing.FORK), 0),
        (step_name(key=NeededThing.PLATE), 1),
        (step_name(key=NeededThing.FORK), 1),
    ]


def test_a_step_for_the_activity_as_a_whole_keeps_its_place_among_the_steps(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    del home.things_by_kind[HeldKind.TABLE]
    written = with_steps(
        in_home=in_home,
        home=home,
        profiles=profiles,
        bringing=(NeededThing.PLATE, NeededThing.FORK, NeededThing.TABLE),
    )

    plan = DraftPlan.from_description(
        stereotype=written, goal_check=checked(home=home, in_home=written)
    )

    assert carried_out(plan=plan) == [
        (step_name(key=NeededThing.PLATE), 0),
        (step_name(key=NeededThing.FORK), 0),
        (step_name(key=NeededThing.PLATE), 1),
        (step_name(key=NeededThing.FORK), 1),
        (step_name(key=NeededThing.TABLE), None),
    ]


def test_a_step_to_carry_out_names_the_slots_it_fills(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    written = with_steps(in_home=in_home, home=home, profiles=profiles)

    plan = DraftPlan.from_description(
        stereotype=written, goal_check=checked(home=home, in_home=written)
    )

    assert [each.slot_keys for each in plan.steps[:2]] == [
        (NeededThing.PLATE,),
        (NeededThing.FORK,),
    ]


# %% what the model is told
def test_the_view_tells_how_every_slot_stands_after_its_brief(
    in_home: ActivityStereotype, home: HomeOfStatedFacts
) -> None:
    standings = SlotStandings.from_goal_check(
        stereotype=in_home, goal_check=checked(home=home, in_home=in_home)
    )

    view = ActivityViews.steps(standings=standings)

    assert view.name is ActivityViewName.STEPS
    assert view.brief.startswith(ActivityViewFile.STEPS.read_text().strip())
    assert view.brief.endswith(standings.worded())


def test_the_view_checks_the_steps_against_how_every_slot_stands(
    in_home: ActivityStereotype, home: HomeOfStatedFacts
) -> None:
    standings = SlotStandings.from_goal_check(
        stereotype=in_home, goal_check=checked(home=home, in_home=in_home)
    )

    assert ActivityViews.steps(standings=standings).further_checks == (
        StepsCheck(standings=standings),
    )


def test_a_standing_names_the_role_specification_a_step_refers_to(
    in_home: ActivityStereotype, home: HomeOfStatedFacts
) -> None:
    standings = SlotStandings.from_goal_check(
        stereotype=in_home, goal_check=checked(home=home, in_home=in_home)
    )

    assert {
        standing.slot_key: (
            standing.role_specification_name,
            standing.is_to_do,
            standing.open_count,
            standing.frame_count,
        )
        for standing in standings.standings
    } == {
        NeededThing.TABLE: (specification_name(key=NeededThing.TABLE), False, 0, 1),
        NeededThing.PLATE: (specification_name(key=NeededThing.PLATE), True, 2, 2),
        NeededThing.FORK: (specification_name(key=NeededThing.FORK), True, 2, 2),
        NeededThing.SPOON: (specification_name(key=NeededThing.SPOON), False, 0, 2),
        NeededThing.SEAT: (specification_name(key=NeededThing.SEAT), False, 0, 2),
    }


# %% what is refused
@pytest.mark.parametrize(
    "bringing",
    [
        pytest.param((NeededThing.PLATE,), id="a needed thing without a step"),
        pytest.param(
            (NeededThing.PLATE, NeededThing.FORK, NeededThing.SPOON),
            id="a step for a thing the home leaves out",
        ),
        pytest.param(
            (NeededThing.SEAT, NeededThing.PLATE, NeededThing.FORK),
            id="a step for a thing that is laid",
        ),
        pytest.param(
            (NeededThing.FORK, NeededThing.PLATE),
            id="a thing before the thing it is located by",
        ),
    ],
)
def test_steps_that_do_not_fit_how_the_activity_stands_are_sent_back(
    in_home: ActivityStereotype,
    home: HomeOfStatedFacts,
    profiles: ActionProfiles,
    bringing: tuple[NeededThing, ...],
) -> None:
    assert (
        repairs_after(
            refused=steps_statement(bringing=bringing),
            in_home=in_home,
            home=home,
            profiles=profiles,
        )
        == 1
    )


def test_a_step_of_a_kind_no_action_of_the_robot_carries_out_is_sent_back(
    in_home: ActivityStereotype, home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    holding = steps_statement()
    for stated in holding[FragmentKey.FRAGMENTS]:
        stated["has_action_kind"] = ActionKind.HOLDING.name

    assert (
        repairs_after(refused=holding, in_home=in_home, home=home, profiles=profiles)
        == 1
    )
