"""
The check of how far an activity is done in one home, asked of a home that holds exactly
the things and the facts a test states.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import pytest

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.goal_check import (
    ConditionOutcome,
    GoalCheck,
    GoalChecker,
    HomeToCheck,
    OpenReason,
    SlotState,
)

from .table_for_two import (
    HeldKind,
    HomeFrame,
    NeededThing,
    home_statement,
    override_name,
)
from .written_activity import table_for_two_in_home


# %% a home of stated facts
@dataclass(kw_only=True)
class HomeOfStatedFacts(HomeToCheck):
    """
    A home that holds the things a test names and in which exactly the stated relations
    hold.
    """

    things_by_kind: dict[str, list[str]]
    """
    The things of each kind, by the kind's name.
    """

    facts: set[tuple[RelationDefinition, tuple[str, ...]]] = field(default_factory=set)
    """
    The relations that hold, each with the things it holds of in the order of its
    arguments.
    """

    unjudged: set[RelationDefinition] = field(default_factory=set)
    """
    The relations the home cannot judge.
    """

    def things_of_kind(self, *, kind: str) -> list[str]:
        return list(self.things_by_kind.get(kind, []))

    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        if relation in self.unjudged:
            return ConditionOutcome.CANNOT_BE_JUDGED
        if (relation, tuple(things)) in self.facts:
            return ConditionOutcome.HOLDS
        return ConditionOutcome.DOES_NOT_HOLD


def laid_out(*, plate: str, fork: str, seat: str) -> set:
    """
    :return: The facts of a plate lying in front of a seat with a fork to its left.
    """
    return {
        (RelationDefinition.IN_FRONT_OF, (plate, seat)),
        (RelationDefinition.LEFT_OF, (fork, plate, seat)),
    }


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies, whose vocabulary the views use.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def in_home(profiles: ActionProfiles) -> ActivityStereotype:
    """
    :return: Setting a table for two as one home changes it: a plate, a fork and a
        seat fill their slots, and nothing fills the slot of the spoon.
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


def slots_of(*, check: GoalCheck, place_setting: int) -> dict[str, tuple]:
    """
    :return: For every slot of one place setting, by its key: its state, what fills it
        and why it is open.
    """
    return {
        slot.slot_key: (slot.state, slot.filled_by, slot.open_reason)
        for slot in check.sets[place_setting].slots
    }


# %% nothing laid
def test_in_a_home_with_nothing_laid_every_needed_thing_is_open(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    check = checked(home=home, in_home=in_home)

    assert not check.is_done
    assert [slots_of(check=check, place_setting=number) for number in (0, 1)] == [
        {
            NeededThing.PLATE: (SlotState.OPEN, None, OpenReason.NOTHING_IN_PLACE),
            NeededThing.FORK: (
                SlotState.OPEN,
                None,
                OpenReason.LOCATED_BY_SOMETHING_NOT_LAID,
            ),
            NeededThing.SPOON: (SlotState.LEFT_OUT, None, None),
            NeededThing.SEAT: (SlotState.LAID, seat, None),
        }
        for seat in ("seat_a", "seat_b")
    ]


def test_what_is_needed_once_for_the_activity_is_laid_when_the_home_holds_it(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    check = checked(home=home, in_home=in_home)

    assert {
        slot.slot_key: (slot.state, slot.filled_by) for slot in check.activity.slots
    } == {NeededThing.TABLE: (SlotState.LAID, "table")}


# %% laying things
def test_a_plate_in_front_of_a_seat_is_laid_there_and_its_fork_is_still_missing(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_b", "seat_a"))}

    slots = slots_of(check=checked(home=home, in_home=in_home), place_setting=0)

    assert slots[NeededThing.PLATE] == (SlotState.LAID, "plate_b", None)
    assert slots[NeededThing.FORK] == (
        SlotState.OPEN,
        None,
        OpenReason.NOTHING_IN_PLACE,
    )


def test_a_place_setting_is_done_when_every_needed_thing_is_laid(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = laid_out(plate="plate_a", fork="fork_a", seat="seat_a")

    check = checked(home=home, in_home=in_home)

    assert [each.is_done for each in check.sets] == [True, False]
    assert not check.is_done


def test_the_activity_is_done_when_every_place_setting_is(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = laid_out(plate="plate_a", fork="fork_a", seat="seat_a") | laid_out(
        plate="plate_b", fork="fork_b", seat="seat_b"
    )

    assert checked(home=home, in_home=in_home).is_done


def test_a_fork_left_of_a_plate_that_is_not_laid_does_not_count(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = {(RelationDefinition.LEFT_OF, ("fork_a", "plate_a", "seat_a"))}

    slots = slots_of(check=checked(home=home, in_home=in_home), place_setting=0)

    assert slots[NeededThing.FORK] == (
        SlotState.OPEN,
        None,
        OpenReason.LOCATED_BY_SOMETHING_NOT_LAID,
    )


def test_one_thing_fills_one_slot_only(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.things_by_kind[HeldKind.FORK] = ["fork_a"]
    home.facts = laid_out(plate="plate_a", fork="fork_a", seat="seat_a") | laid_out(
        plate="plate_b", fork="fork_a", seat="seat_b"
    )

    check = checked(home=home, in_home=in_home)

    assert slots_of(check=check, place_setting=0)[NeededThing.FORK] == (
        SlotState.LAID,
        "fork_a",
        None,
    )
    assert slots_of(check=check, place_setting=1)[NeededThing.FORK] == (
        SlotState.OPEN,
        None,
        OpenReason.NOTHING_OF_ITS_KIND,
    )


# %% conditions stated on the frame of the activity
@pytest.mark.parametrize(
    ("resting", "state"),
    [
        pytest.param(set(), SlotState.OPEN, id="not on the table"),
        pytest.param(
            {(RelationDefinition.SUPPORTS, ("table", "plate_a"))},
            SlotState.LAID,
            id="on the table",
        ),
    ],
)
def test_a_thing_of_a_set_also_meets_what_the_frame_of_the_activity_says_of_it(
    home: HomeOfStatedFacts, profiles: ActionProfiles, resting: set, state: SlotState
) -> None:
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))} | resting
    in_home = table_for_two_in_home(profiles=profiles, resting_on_the_table=True)

    slots = slots_of(check=checked(home=home, in_home=in_home), place_setting=0)

    assert slots[NeededThing.PLATE][0] is state


# %% what cannot be decided
def test_a_position_the_home_cannot_judge_leaves_the_thing_open_and_says_so(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.unjudged = {RelationDefinition.IN_FRONT_OF}

    slots = slots_of(check=checked(home=home, in_home=in_home), place_setting=0)

    assert slots[NeededThing.PLATE] == (
        SlotState.OPEN,
        None,
        OpenReason.CANNOT_BE_JUDGED,
    )


def test_a_slot_the_home_says_nothing_of_is_open_for_want_of_a_kind(
    home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    saying_nothing_of_the_fork = deepcopy(home_statement())
    fragments = saying_nothing_of_the_fork[FragmentKey.FRAGMENTS]
    fragments[:] = [
        entry
        for entry in fragments
        if entry[FragmentKey.IDENTIFIER] != override_name(key=NeededThing.FORK)
    ]
    (place_setting,) = [
        entry
        for entry in fragments
        if entry[FragmentKey.IDENTIFIER] == HomeFrame.PLACE_SETTING
    ]
    place_setting["has_override"].remove(override_name(key=NeededThing.FORK))
    in_home = table_for_two_in_home(
        profiles=profiles, statement=saying_nothing_of_the_fork
    )

    slots = slots_of(check=checked(home=home, in_home=in_home), place_setting=0)

    assert slots[NeededThing.FORK] == (SlotState.OPEN, None, OpenReason.NO_KIND_STATED)


# %% the outcomes of conditions
@pytest.mark.parametrize(
    ("outcomes", "together"),
    [
        ([ConditionOutcome.HOLDS, ConditionOutcome.HOLDS], ConditionOutcome.HOLDS),
        (
            [ConditionOutcome.HOLDS, ConditionOutcome.CANNOT_BE_JUDGED],
            ConditionOutcome.CANNOT_BE_JUDGED,
        ),
        (
            [ConditionOutcome.DOES_NOT_HOLD, ConditionOutcome.CANNOT_BE_JUDGED],
            ConditionOutcome.DOES_NOT_HOLD,
        ),
    ],
)
def test_conditions_that_all_have_to_hold_are_judged_together(
    outcomes: list[ConditionOutcome], together: ConditionOutcome
) -> None:
    assert ConditionOutcome.combine_all(outcomes=outcomes) is together


@pytest.mark.parametrize(
    ("outcomes", "together"),
    [
        (
            [ConditionOutcome.DOES_NOT_HOLD, ConditionOutcome.HOLDS],
            ConditionOutcome.HOLDS,
        ),
        (
            [ConditionOutcome.DOES_NOT_HOLD, ConditionOutcome.CANNOT_BE_JUDGED],
            ConditionOutcome.CANNOT_BE_JUDGED,
        ),
        (
            [ConditionOutcome.DOES_NOT_HOLD, ConditionOutcome.DOES_NOT_HOLD],
            ConditionOutcome.DOES_NOT_HOLD,
        ),
    ],
)
def test_conditions_of_which_one_has_to_hold_are_judged_together(
    outcomes: list[ConditionOutcome], together: ConditionOutcome
) -> None:
    assert ConditionOutcome.combine_any(outcomes=outcomes) is together


def test_the_opposite_of_what_cannot_be_judged_cannot_be_judged_either() -> None:
    assert [outcome.opposite for outcome in ConditionOutcome] == [
        ConditionOutcome.DOES_NOT_HOLD,
        ConditionOutcome.HOLDS,
        ConditionOutcome.CANNOT_BE_JUDGED,
    ]
