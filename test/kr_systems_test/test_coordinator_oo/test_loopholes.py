"""
The ten loopholes that were found in the design, one after the other.
"""

import pytest
from .conftest import KINEMATIC, PHYSICS, ROBOT, SPEED
from kr_systems.knowledge_core import Evidence, Standing

from kr_systems.coordinator_oo import By, Ended, Fact, Grade, Mistake, Says
from kr_systems.coordinator_oo.questions import WhatToAsk

CARE = {"words": "lower it slowly, or it spills"}


# 1 The world can be wrong


@pytest.mark.parametrize("grade", [Grade.NOTED, Grade.USUAL, Grade.NOT_SEEN])
def test_1_only_what_is_measured_now_rules_something_out(kitchen, grade):
    kitchen.room["shelf"], kitchen.grade = False, grade
    assert kitchen.prepared().decisions["goal"].value == "shelf"


def test_1_a_wrong_fact_is_nobody_elses_mistake(kitchen):
    step = kitchen.prepared()
    kitchen.stands = False
    ending = step.finish(done=True, source=KINEMATIC, wrong_facts=step.facts[:1])
    assert (
        ending.mistake is Mistake.A_FACT
        and step.facts[0].standing is Standing.DISAGREED
    )
    assert step.decisions["goal"].standing is Standing.OPEN


# 2 A failed try rules out only that try


def test_2_one_try_does_not_rule_out_the_place(kitchen):
    step = kitchen.prepared()
    step.did_not_work(option=step.decisions["goal"].chosen, why="the arm did not reach")
    step.settle()
    assert step.decisions["goal"].value == "shelf"


def test_2_the_next_best_comes_once_everything_was_tried(kitchen):
    step = kitchen.prepared()
    second = step.next_best(field_name="goal")
    assert (second.value, second.is_first_choice, second.earlier.value) == (
        "ledge",
        False,
        "shelf",
    )
    assert step.next_best(field_name="goal").value is None


# 3 "Succeeded" is not success


def test_3_that_it_is_done_is_not_enough(kitchen):
    step = kitchen.prepared()
    kitchen.stands = False
    assert step.finish(done=True, source=KINEMATIC).ended is Ended.NOT_AS_WANTED


def test_3_a_yes_of_another_library_is_a_yes(kitchen):
    import numpy

    step = kitchen.prepared()
    kitchen.stands = numpy.bool_(True)
    assert step.finish(done=True, source=KINEMATIC).ended is Ended.AS_WANTED


def test_3_second_best_is_called_so(kitchen):
    kitchen.room["shelf"] = False
    assert (
        kitchen.prepared().finish(done=True, source=KINEMATIC).ended
        is Ended.SECOND_BEST
    )


def test_3_what_cannot_be_shown_is_not_a_success(kitchen):
    kitchen.model.afterwards, kitchen.found = (
        ["nothing pressed on it too hard"],
        True,
    )  # whatever this simulation makes up of forces does not count
    ending = kitchen.prepared().finish(done=True, source=KINEMATIC)
    assert ending.ended is Ended.CANNOT_TELL and len(ending.not_shown) == 1


# 4 It must not learn from its own mistakes


def test_4_what_it_put_there_itself_is_no_evidence(kitchen):
    kitchen.room["shelf"] = False
    step = kitchen.prepared()
    step.finish(done=True, source=KINEMATIC)
    assert kitchen.coordinator.is_own_doing(thing="jar", place="ledge")
    assert not kitchen.coordinator.is_own_doing(
        thing="jar", place="shelf"
    )  # there somebody else has put it
    assert not kitchen.coordinator.is_own_doing(thing="mug", place="ledge")


# 5 Its model knows the household


def test_5_a_choice_that_rests_on_nothing_that_was_said_is_not_taken(kitchen):
    for each in kitchen.places.says["usual"]:
        each["rank"] = 0
    kitchen.model.left = ("ledge", ())  # "because everybody knows that"
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == (
        "shelf",
        By.EXPERT,
    )  # the expert finds both equally good, and that is what counts


def test_5_and_if_no_expert_speaks_for_them_either_nothing_is_done(kitchen):
    kitchen.places.says["usual"] = []
    kitchen.model.left = ("ledge", ())
    goal = kitchen.prepared().decisions["goal"]
    assert goal.value is None and goal.settled_by is By.NOBODY


def test_5_what_nobody_said_becomes_a_question(kitchen):
    for each in kitchen.places.says["usual"]:
        each["rank"] = 0
    kitchen.model.left, kitchen.model.missing = (
        ("ledge", ("on the ledge",)),
        "Is the ledge wet?",
    )
    assert kitchen.prepared().missing == ["Is the ledge wet?"]


# 6 Agreement is no proof


def test_6_votes_are_not_counted(kitchen):
    for expert, topic in ((kitchen.materials, "care"), (kitchen.causes, "risks")):
        expert.says[topic] = [
            {
                "words": f"{expert.name} would take the ledge",
                "option": "ledge",
                "says": Says.FOR,
            }
        ]
    goal = kitchen.prepared().decisions["goal"]
    assert goal.value == "shelf" and len(goal.overruled) == 2


# 7 A decision can get lost


def test_7_a_decision_that_never_reached_the_action(kitchen):
    kitchen.materials.says["care"], kitchen.model.means, kitchen.model.numbers = (
        [CARE],
        [("slowly", SPEED, Says.TAKE_CARE, False, None)],
        {SPEED: (0.1, ())},
    )
    step = kitchen.prepared()
    assert [each.field for each in step.reached(goal="shelf", **{SPEED: 0.39})] == [
        SPEED
    ]
    kitchen.stands = False
    ending = step.finish(done=True, source=KINEMATIC)
    assert (ending.mistake, ending.whose) == (Mistake.THE_WAY, SPEED)


# 8 Two warnings can pull apart


def two_warnings(kitchen, lasting, cannot):
    kitchen.materials.says["care"] = [CARE, {"words": "do it fast, or it breaks"}]
    kitchen.model.means = [
        ("slowly", SPEED, Says.TAKE_CARE, False, None),
        ("fast", SPEED, Says.TAKE_CARE, lasting, None),
    ]
    kitchen.model.numbers = {SPEED: (0.2, cannot)}
    return kitchen.prepared()


def test_8_a_number_that_keeps_to_both(kitchen):
    speed = two_warnings(kitchen, True, ()).decisions[SPEED]
    assert speed.value == 0.2 and len(speed.rests_on) == 2


def test_8_none_does_and_something_could_break_for_good(kitchen):
    step = two_warnings(kitchen, True, ("fast",))
    assert not step.is_ready and step.decisions[SPEED].settled_by is By.CARE


def test_8_none_does_and_it_can_be_undone(kitchen):
    step = two_warnings(kitchen, False, ("fast",))
    assert step.is_ready and [
        each.said.words for each in step.decisions[SPEED].overruled
    ] == ["do it fast, or it breaks"]


def test_8_a_number_out_of_range_is_not_taken(kitchen):
    kitchen.materials.says["care"], kitchen.model.means = (
        [CARE],
        [("slowly", SPEED, Says.TAKE_CARE, True, None)],
    )
    kitchen.model.numbers = {SPEED: (7, ())}
    assert not kitchen.prepared().is_ready


# 9 Kept answers never improve


def test_9_a_kept_answer_is_asked_again_once_what_it_rests_on_has_changed(kitchen):
    kitchen.materials.says["care"], kitchen.model.means, kitchen.model.numbers = (
        [CARE],
        [("slowly", SPEED, Says.TAKE_CARE, False, None)],
        {SPEED: (0.1, ())},
    )
    step = kitchen.prepared()
    before = len(kitchen.model.asked)
    kitchen.prepared()
    assert len(kitchen.model.asked) == before
    step.said[-1].original.evidence.append(
        Evidence(agrees=False, what="it did not spill", source="the robot")
    )
    kitchen.prepared()
    assert kitchen.model.subjects()[before:] == [
        "what it means",
        *["numbers"] * 3,
    ]  # a number is asked for three times at once


def test_9_what_failed_is_part_of_the_next_question(kitchen):
    step = kitchen.prepared()
    for each in step.said:
        each.original.evidence.append(
            Evidence(agrees=True, what="it is so", source="the robot")
        )
    kitchen.stands = False
    ending = step.finish(done=True, source=ROBOT)
    assert (
        ending.mistake is Mistake.THE_COORDINATOR
        and step.decisions["goal"].standing is Standing.DISAGREED
    )
    assert "it does not stand there" in kitchen.step().went_wrong[0]
    kitchen.materials.says["care"], kitchen.model.means, kitchen.model.numbers = (
        [CARE],
        [("slowly", SPEED, Says.TAKE_CARE, False, None)],
        {SPEED: (0.1, ())},
    )
    kitchen.prepared()
    assert "what_went_wrong_before" in kitchen.model.asked[-1].text


# 10 Things change after it was decided


def test_10_it_looks_again_right_before(kitchen):
    step = kitchen.prepared()
    assert step.recheck() == [] and len(kitchen.coordinator.decisions) == 2
    kitchen.room["shelf"] = False
    assert [each.words for each in step.recheck()] == ["there is no room on the shelf"]
    assert (
        step.decisions["goal"].value == "ledge"
        and step.decisions["goal"].earlier.value == "shelf"
    )


def test_10_what_was_chosen_and_has_become_possible_stays_chosen(kitchen):
    """
    Once the robot opened the fridge for the milk, which was a change, and then nobody
    was there to say anew that the milk goes into the fridge.
    """
    step = kitchen.prepared()
    chosen = step.decisions["goal"]
    chosen.chosen.look = lambda: [
        Fact(words="its door is open now", holds=True, option="shelf")
    ]
    assert [each.words for each in step.recheck()] == ["its door is open now"]
    assert step.decisions["goal"] is chosen


# Whose mistake it was


def test_a_motion_that_failed_counts_against_no_system(kitchen):
    ending = kitchen.prepared().finish(
        done=False, source=KINEMATIC, failure="the arm did not reach"
    )
    assert (ending.ended, ending.mistake) == (Ended.NOT_DONE, Mistake.THE_MOTION)


def test_a_statement_that_turned_out_wrong(kitchen):
    step = kitchen.prepared()
    kitchen.stands, kitchen.places.wrong = False, ["the jar is usually on the shelf"]
    ending = step.finish(done=True, source=KINEMATIC)
    assert (ending.mistake, ending.whose) == (Mistake.A_STATEMENT, "places")


def test_it_stays_open_if_nobody_has_looked_at_what_was_said(kitchen):
    step = kitchen.prepared()
    kitchen.stands = False
    ending = step.finish(done=True, source=KINEMATIC)
    assert ending.mistake is Mistake.OPEN and all(
        each.standing is Standing.OPEN for each in step.decisions.values()
    )


def test_a_run_teaches_only_what_could_have_gone_wrong_in_it(kitchen):
    step = kitchen.prepared()
    step.finish(done=True, source=KINEMATIC)
    assert (
        step.decisions["goal"].standing is Standing.AGREED
        and step.decisions[SPEED].standing is Standing.OPEN
    )
    other = kitchen.prepared()
    other.finish(done=True, source=PHYSICS)
    assert other.decisions[SPEED].standing is Standing.AGREED


def test_what_may_end_either_way_is_said_and_not_demanded(kitchen):
    """
    Once it wrote down that what it poured from must not be higher than before, and then
    called good pourings "not as wanted".
    """
    step = kitchen.prepared()
    assert [str(each) for each in step.expected] == ["it stands on the goal"]
    good = {
        "experts": [],
        "questions": [],
        "afterwards": [
            {"what": each, "has_to_be": "so", "because": ""}
            for each in ("it stands on the goal", "nothing pressed on it too hard")
        ],
    }
    problems = lambda *left: [
        each
        for each in WhatToAsk().check(step, good | {"afterwards": [*left]})
        if "afterwards" in each
    ]  # noqa: E731
    assert not problems(*good["afterwards"])
    assert any("missing" in each for each in problems(good["afterwards"][0]))
    assert problems(
        *(each | {"has_to_be": "either way"} for each in good["afterwards"])
    )
