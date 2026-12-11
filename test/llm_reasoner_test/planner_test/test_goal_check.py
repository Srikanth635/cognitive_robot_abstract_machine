"""
The check of how far an activity is done in one home, asked of a home that holds exactly
the things and the facts a test states.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import pytest

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    BooleanExpression,
    Conjunction,
    Disjunction,
    Negation,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentDefinition,
    RelationDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.exceptions import SlotKeyNotInFrame
from llm_reasoner.planner.frame_checks import GoalCheck, OpenReason, SlotState
from llm_reasoner.planner.frame_laying import SlotToFill
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.planner.home_to_check import ConditionOutcome

from .stated_home import HomeOfStatedFacts
from .table_for_two import (
    ArrangementName,
    HeldKind,
    HomeFrame,
    NeededThing,
    entity_name,
    home_statement,
    override_name,
)
from .written_activity import table_for_two_in_home


# %% facts of a laid place setting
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


def test_a_slot_names_the_slots_whose_things_locate_its_thing(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    (place_setting, _) = checked(home=home, in_home=in_home).sets

    assert {slot.slot_key: slot.located_by for slot in place_setting.slots} == {
        NeededThing.PLATE: (NeededThing.SEAT,),
        NeededThing.FORK: (NeededThing.PLATE, NeededThing.SEAT),
        NeededThing.SPOON: (),
        NeededThing.SEAT: (),
    }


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


# %% a slot still to fill
def slot_to_fill(
    *, home: HomeOfStatedFacts, in_home: ActivityStereotype, key: NeededThing
) -> SlotToFill:
    """
    :return: The slot of that thing in the first place setting, as the home stands.
    """
    laid = GoalChecker(home=home).laid_frames(stereotype=in_home)
    return laid.laid_frame(set_number=0).slot_to_fill(slot_key=key)


def supposing(*, home: HomeOfStatedFacts, fact: tuple) -> HomeOfStatedFacts:
    """
    :return: A home like the given one in which the fact holds as well.
    """
    supposed = deepcopy(home)
    supposed.facts.add(fact)
    return supposed


def test_a_thing_would_fill_a_slot_in_a_home_where_it_lies_as_stated(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    plate_slot = slot_to_fill(home=home, in_home=in_home, key=NeededThing.PLATE)
    in_front_of_the_seat = supposing(
        home=home, fact=(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))
    )

    assert plate_slot.would_be_filled_by(thing="plate_a", home=in_front_of_the_seat)
    assert not plate_slot.would_be_filled_by(thing="plate_b", home=in_front_of_the_seat)
    assert not plate_slot.would_be_filled_by(thing="plate_a", home=home)


def test_a_thing_would_fill_a_slot_only_beside_the_thing_laid_for_what_locates_it(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))}
    fork_slot = slot_to_fill(home=home, in_home=in_home, key=NeededThing.FORK)

    assert fork_slot.would_be_filled_by(
        thing="fork_a",
        home=supposing(
            home=home,
            fact=(RelationDefinition.LEFT_OF, ("fork_a", "plate_a", "seat_a")),
        ),
    )
    assert not fork_slot.would_be_filled_by(
        thing="fork_a",
        home=supposing(
            home=home,
            fact=(RelationDefinition.LEFT_OF, ("fork_a", "plate_b", "seat_a")),
        ),
    )


def test_a_slot_to_fill_names_the_things_laid_that_locate_its_thing(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    fork_before = slot_to_fill(home=home, in_home=in_home, key=NeededThing.FORK)
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))}
    fork_after = slot_to_fill(home=home, in_home=in_home, key=NeededThing.FORK)

    assert fork_before.locating_things == ("seat_a",)
    assert fork_after.locating_things == ("plate_a", "seat_a")


def test_a_slot_to_fill_names_the_thing_its_thing_is_said_to_rest_on(
    home: HomeOfStatedFacts, profiles: ActionProfiles
) -> None:
    on_the_table = table_for_two_in_home(profiles=profiles, resting_on_the_table=True)

    plate_slot = slot_to_fill(home=home, in_home=on_the_table, key=NeededThing.PLATE)
    fork_slot = slot_to_fill(home=home, in_home=on_the_table, key=NeededThing.FORK)

    assert plate_slot.supporting_thing == "table"
    assert plate_slot.locating_things == ("seat_a",)
    assert fork_slot.supporting_thing is None


def test_a_slot_to_fill_names_the_kinds_that_fill_it(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    plate_slot = slot_to_fill(home=home, in_home=in_home, key=NeededThing.PLATE)

    assert plate_slot.kinds == (HeldKind.PLATE,)


def test_a_slot_to_fill_is_asked_only_of_a_key_the_frame_has(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    laid = GoalChecker(home=home).laid_frames(stereotype=in_home)

    with pytest.raises(SlotKeyNotInFrame):
        laid.laid_frame(set_number=0).slot_to_fill(slot_key=NeededThing.TABLE)


def test_the_things_laid_for_the_activity_are_those_filling_any_of_its_slots(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    home.facts = {(RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))}

    laid = GoalChecker(home=home).laid_frames(stereotype=in_home)

    assert laid.things_taken == {"table", "seat_a", "plate_a", "seat_b"}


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


# %% conditions combining relations
def atom_copy(*, atom: AtomicCondition) -> AtomicCondition:
    """
    :return: A copy of the atom whose bindings still bind the entities the atom's do.
    """
    return deepcopy(
        atom,
        {
            id(binding.binds_entity): binding.binds_entity
            for binding in atom.has_pattern.has_argument_binding
        },
    )


def right_of(*, left_of: AtomicCondition) -> AtomicCondition:
    """
    :return: The same things related the other way: the first to the right of the
        second, seen from the third.
    """
    turned = atom_copy(atom=left_of)
    turned.has_pattern.uses_relation = RelationDefinition.RIGHT_OF
    for binding in turned.has_pattern.has_argument_binding:
        binding.binds_argument = {
            ArgumentDefinition.LEFT_OF_ARGUMENT1: ArgumentDefinition.RIGHT_OF_ARGUMENT1,
            ArgumentDefinition.LEFT_OF_ARGUMENT2: ArgumentDefinition.RIGHT_OF_ARGUMENT2,
            ArgumentDefinition.LEFT_OF_ARGUMENT3: ArgumentDefinition.RIGHT_OF_ARGUMENT3,
        }[binding.binds_argument]
    return turned


def left_of_the_spoon(
    *, left_of: AtomicCondition, in_home: ActivityStereotype
) -> AtomicCondition:
    """
    :return: The fork to the left of the spoon instead of the plate, seen from the seat.
    """
    of_the_spoon = atom_copy(atom=left_of)
    (reference,) = [
        binding
        for binding in of_the_spoon.has_pattern.has_argument_binding
        if binding.binds_argument is ArgumentDefinition.LEFT_OF_ARGUMENT2
    ]
    reference.binds_entity = in_home.fragments_by_identifier()[
        entity_name(key=NeededThing.SPOON)
    ]
    return of_the_spoon


def fork_located_by(
    *,
    in_home: ActivityStereotype,
    expression: Callable[[AtomicCondition, ActivityStereotype], BooleanExpression],
) -> ActivityStereotype:
    """
    :param expression: Makes, from the condition of the fork lying left of the plate
        and the stereotype it belongs to, the expression the fork is located by.
    :return: A copy of the stereotype whose fork is located by that expression.
    """
    changed = in_home.duplicate()
    condition = changed.fragments_by_identifier()[ArrangementName.FORK_LEFT_OF_PLATE]
    (left_of,) = condition.has_expression
    condition.has_expression = [expression(left_of, changed)]
    return changed


def fork_slot(*, home: HomeOfStatedFacts, in_home: ActivityStereotype) -> tuple:
    """
    :return: How the fork of the first place setting stands, with the plate in front of
        the first seat.
    """
    home.facts.add((RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a")))
    return slots_of(check=checked(home=home, in_home=in_home), place_setting=0)[
        NeededThing.FORK
    ]


@pytest.mark.parametrize(
    ("relation", "state"),
    [
        pytest.param(RelationDefinition.LEFT_OF, SlotState.LAID, id="left"),
        pytest.param(RelationDefinition.RIGHT_OF, SlotState.LAID, id="right"),
        pytest.param(None, SlotState.OPEN, id="neither"),
    ],
)
def test_a_thing_lies_as_stated_when_one_of_several_places_holds(
    home: HomeOfStatedFacts,
    in_home: ActivityStereotype,
    relation: RelationDefinition | None,
    state: SlotState,
) -> None:
    either_side = fork_located_by(
        in_home=in_home,
        expression=lambda left_of, _: Disjunction(
            has_operand=[left_of, right_of(left_of=left_of)]
        ),
    )
    if relation is not None:
        home.facts.add((relation, ("fork_a", "plate_a", "seat_a")))

    assert fork_slot(home=home, in_home=either_side)[0] is state


@pytest.mark.parametrize(
    ("left", "state"),
    [
        pytest.param(False, SlotState.LAID, id="not left"),
        pytest.param(True, SlotState.OPEN, id="left"),
    ],
)
def test_a_thing_lies_as_stated_when_a_negated_place_does_not_hold(
    home: HomeOfStatedFacts, in_home: ActivityStereotype, left: bool, state: SlotState
) -> None:
    not_left = fork_located_by(
        in_home=in_home, expression=lambda left_of, _: Negation(has_operand=[left_of])
    )
    home.things_by_kind[HeldKind.FORK] = ["fork_a"]
    if left:
        home.facts.add((RelationDefinition.LEFT_OF, ("fork_a", "plate_a", "seat_a")))

    assert fork_slot(home=home, in_home=not_left)[0] is state


@pytest.mark.parametrize(
    ("relations", "state"),
    [
        pytest.param(
            {RelationDefinition.LEFT_OF, RelationDefinition.RIGHT_OF},
            SlotState.LAID,
            id="both",
        ),
        pytest.param({RelationDefinition.LEFT_OF}, SlotState.OPEN, id="one"),
    ],
)
def test_a_thing_lies_as_stated_only_when_every_joined_place_holds(
    home: HomeOfStatedFacts,
    in_home: ActivityStereotype,
    relations: set[RelationDefinition],
    state: SlotState,
) -> None:
    both_sides = fork_located_by(
        in_home=in_home,
        expression=lambda left_of, _: Conjunction(
            has_operand=[left_of, right_of(left_of=left_of)]
        ),
    )
    home.facts |= {
        (relation, ("fork_a", "plate_a", "seat_a")) for relation in relations
    }

    assert fork_slot(home=home, in_home=both_sides)[0] is state


def test_what_a_condition_says_of_a_slot_left_out_is_not_asked(
    home: HomeOfStatedFacts, in_home: ActivityStereotype
) -> None:
    beside_the_spoon_too = fork_located_by(
        in_home=in_home,
        expression=lambda left_of, changed: Conjunction(
            has_operand=[
                left_of,
                left_of_the_spoon(left_of=left_of, in_home=changed),
            ]
        ),
    )
    home.facts.add((RelationDefinition.LEFT_OF, ("fork_a", "plate_a", "seat_a")))

    assert fork_slot(home=home, in_home=beside_the_spoon_too)[0] is SlotState.LAID


# %% the search for things
@dataclass(kw_only=True)
class HomeCountingQuestions(HomeOfStatedFacts):
    """
    A home of stated facts that counts the relations it is asked about.
    """

    questions: int = 0
    """
    How many relations it was asked about.
    """

    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        self.questions += 1
        return super().relation_outcome(relation=relation, things=things)


def questions_asked_laying(
    *, things_of_each_kind: int, in_home: ActivityStereotype
) -> int:
    """
    :param things_of_each_kind: How many plates and how many forks the home holds,
        every plate in front of every seat and every fork left of every plate.
    :return: How many relations checking the activity asks the home about.
    """
    plates = [f"plate_{number}" for number in range(things_of_each_kind)]
    forks = [f"fork_{number}" for number in range(things_of_each_kind)]
    seats = ["seat_a", "seat_b"]
    home = HomeCountingQuestions(
        things_by_kind={
            HeldKind.PLATE: plates,
            HeldKind.FORK: forks,
            HeldKind.SEAT: seats,
            HeldKind.TABLE: ["table"],
        },
        facts={
            (RelationDefinition.IN_FRONT_OF, (plate, seat))
            for plate in plates
            for seat in seats
        }
        | {
            (RelationDefinition.LEFT_OF, (fork, plate, seat))
            for fork in forks
            for plate in plates
            for seat in seats
        },
    )
    assert checked(home=home, in_home=in_home).is_done
    return home.questions


def test_the_search_stops_once_every_slot_is_laid(
    in_home: ActivityStereotype,
) -> None:
    assert questions_asked_laying(
        things_of_each_kind=6, in_home=in_home
    ) == questions_asked_laying(things_of_each_kind=2, in_home=in_home)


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
