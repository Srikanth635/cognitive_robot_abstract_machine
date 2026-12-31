"""
It changes by itself whom it trusts.

The evidence is kept, a change can be undone, and nothing of it ever overrules the world
or a warning.
"""

import itertools

import pytest
from .conftest import KINEMATIC, PHYSICS, ROBOT

from kr_systems.coordinator_oo import By, CoordinatorError, OnlyInSimulation, Says, how_sure

SORT = "goal of PutAction"
ON_THE_GOAL = "it stands on the goal"
number = itertools.count()


def against_the_shelf(kitchen):
    kitchen.causes.says["risks"] = [{"words": "it slides off the shelf"}]
    kitchen.model.means = [("slides off", "shelf", Says.AGAINST, False, ON_THE_GOAL)]


def one_run(kitchen, stands, source=PHYSICS, **things):
    """
    In a situation of its own, unless the test says which.
    """
    step = kitchen.prepared(**(things or {"day": next(number)}))
    kitchen.stands = stands
    step.finish(done=True, source=source)
    return step


def earned(kitchen, times=4):
    against_the_shelf(kitchen)
    for _ in range(times):
        one_run(kitchen, stands=False)


def test_how_sure_it_is():
    assert how_sure(0, 0) == 0.5
    assert how_sure(3, 0) < 0.95 < how_sure(4, 0)
    assert how_sure(7, 1) > 0.95 > how_sure(7, 3)


def test_it_changes_by_itself_once_it_is_sure_enough(kitchen):
    earned(kitchen, 3)
    assert (
        kitchen.prepared().decisions["goal"].value == "shelf"
        and not kitchen.coordinator.trust_changes
    )
    one_run(kitchen, stands=False)
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == (
        "ledge",
        By.EXPERT,
    ) and "more often than places" in goal.because
    [change] = kitchen.coordinator.trust_changes
    assert (change.trusted, change.over, change.sort) == ("causes", "places", SORT)
    assert len(change.evidence) == 4 and all(
        each.agrees and each.source == PHYSICS.name for each in change.evidence
    )


def test_it_falls_back_by_itself(kitchen):
    earned(kitchen)
    for clash in range(3):
        noted = kitchen.coordinator.trust.note(
            sort=SORT,
            followed="causes",
            other="places",
            chosen="ledge",
            instead="shelf",
            situation=f"later {clash}",
        )
        kitchen.coordinator.trust.settle(
            clash=noted, right="places", what="said so", source="a person"
        )
    assert (
        not kitchen.coordinator.trust_changes
        and kitchen.prepared().decisions["goal"].value == "shelf"
    )


def test_it_can_be_undone_and_is_kept(make_kitchen):
    kitchen = make_kitchen()
    earned(kitchen)
    kitchen.coordinator.trust.undo(change=kitchen.coordinator.trust_changes[0])
    again = make_kitchen()
    against_the_shelf(again)
    assert again.prepared().decisions["goal"].value == "shelf"
    [change] = again.coordinator.trust_changes
    assert change.is_undone and len(change.evidence) == 4
    one_run(again, stands=False)  # one more is not enough, it has to be earned anew
    assert again.prepared().decisions["goal"].value == "shelf"


def test_it_is_kept_in_the_file(make_kitchen):
    earned(make_kitchen())
    again = make_kitchen()
    against_the_shelf(again)
    assert again.prepared().decisions["goal"].value == "ledge"


def test_trust_never_overrules_the_world(kitchen):
    earned(kitchen)
    kitchen.room["ledge"] = False
    assert kitchen.prepared().decisions["goal"].value != "ledge"


def test_trust_never_overrules_a_warning(kitchen):
    earned(kitchen)
    kitchen.materials.says["care"] = [{"words": "it breaks on the ledge"}]
    kitchen.model.means = [
        *kitchen.model.means,
        ("breaks on", "ledge", Says.AGAINST, True, None),
    ]
    goal = kitchen.prepared().decisions["goal"]
    assert goal.value != "ledge" and "ledge" in goal.left_out


def test_it_is_learned_for_this_sort_of_question_only(kitchen):
    earned(kitchen)
    assert kitchen.coordinator.trust.leads(system="causes", over="places", sort=SORT)
    assert not kitchen.coordinator.trust.leads(
        system="causes", over="places", sort="goal of PourAction"
    )


def test_the_same_run_again_shows_nothing_new(kitchen):
    against_the_shelf(kitchen)
    for _ in range(10):
        one_run(kitchen, stands=False, day="always the same")
    assert (
        len(kitchen.coordinator.clashes) == 10 and not kitchen.coordinator.trust_changes
    )


def test_a_source_that_cannot_show_it_teaches_nothing(kitchen):
    against_the_shelf(kitchen)
    kitchen.model.means = [
        ("slides off", "shelf", Says.AGAINST, False, "nothing pressed on it too hard")
    ]
    for _ in range(6):
        one_run(kitchen, stands=True, source=KINEMATIC)
    assert all(each.right is None for each in kitchen.coordinator.clashes)


def test_a_motion_that_failed_teaches_nothing_about_trust(kitchen):
    against_the_shelf(kitchen)
    step = kitchen.prepared()
    kitchen.stands = False
    step.finish(done=False, source=PHYSICS, failure="stuck")
    assert kitchen.coordinator.clashes[0].right is None


# The option that lost


def wants_the_ledge(kitchen):
    kitchen.causes.says["risks"] = [
        {"words": "the ledge is better", "option": "ledge", "says": Says.FOR}
    ]


def test_the_option_that_lost_is_tried_in_simulation_only(kitchen):
    wants_the_ledge(kitchen)
    step = kitchen.prepared()
    with pytest.raises(OnlyInSimulation):
        step.try_instead(field_name="goal", option="ledge", source=ROBOT)
    assert (
        step.try_instead(field_name="goal", option="ledge", source=PHYSICS).settled_by
        is By.A_TRY
    )


def test_what_the_world_or_a_warning_ruled_out_is_not_tried(kitchen):
    kitchen.room["ledge"] = False
    step = kitchen.prepared()
    with pytest.raises(CoordinatorError):
        step.try_instead(field_name="goal", option="ledge", source=PHYSICS)


@pytest.mark.parametrize(
    "first, second, right",
    [
        (False, True, "causes"),
        (True, False, "places"),
        (True, True, None),
        (False, False, None),
    ],
)
def test_both_are_compared(kitchen, first, second, right):
    wants_the_ledge(kitchen)
    followed = one_run(kitchen, stands=first, day=1)
    other = kitchen.prepared(day=1)
    other.try_instead(field_name="goal", option="ledge", source=PHYSICS)
    kitchen.stands = second
    other.finish(done=True, source=PHYSICS)
    [clash] = kitchen.coordinator.clashes_during_step(step=followed)
    for ending in (followed.ending, other.ending):
        ending.mistake = None  # what it was does not matter here
    assert kitchen.coordinator.compare(
        clash=clash, followed=followed.ending, instead=other.ending
    ) is (right is not None)
    assert clash.right == right


def test_what_went_wrong_with_both_does_not_matter(kitchen):
    """
    Coraplex pours and leaves the carton tilted, whatever it pours into.

    Which vessel was right shows all the same.
    """
    wants_the_ledge(kitchen)
    followed, other = (
        one_run(kitchen, stands=False, day=1),
        one_run(kitchen, stands=False, day=1),
    )
    [clash] = kitchen.coordinator.clashes_during_step(step=followed)
    followed.ending.missed, other.ending.missed = (
        frozenset({"it is upright", ON_THE_GOAL}),
        frozenset({"it is upright"}),
    )
    other.ending.decided = {"goal": "ledge"}
    for ending in (followed.ending, other.ending):
        ending.mistake = None
    assert (
        kitchen.coordinator.compare(
            clash=clash, followed=followed.ending, instead=other.ending
        )
        and clash.right == "causes"
    )


def test_a_person_can_say_who_was_right(kitchen):
    wants_the_ledge(kitchen)
    [clash] = kitchen.coordinator.clashes_during_step(step=kitchen.prepared())
    kitchen.coordinator.trust.settle(
        clash=clash,
        right="causes",
        what="it belongs there in this house",
        source="a person",
    )
    assert clash.evidence[0].source == "a person" and not clash.evidence[0].agrees
    with pytest.raises(CoordinatorError):
        kitchen.coordinator.trust.settle(
            clash=clash, right="materials", what="said so", source="a person"
        )
