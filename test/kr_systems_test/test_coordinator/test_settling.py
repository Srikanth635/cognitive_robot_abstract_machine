"""
World, warnings, expert, reasoning, in this order.
"""

import pytest
from .conftest import KINEMATIC, PHYSICS, SPEED, WAY, Told
from kr_systems import Evidence, NoAnswer

from kr_systems.coordinator import By, CoordinatorError, Ended, RobotIsMoving, Says

SHELF_BREAKS = {"words": "whatever is put on the shelf falls and breaks"}


def test_the_expert_decides_by_its_own_order(kitchen):
    step = kitchen.prepared()
    goal = step.decisions["goal"]
    assert (goal.value, goal.settled_by, goal.is_first_choice) == (
        "shelf",
        By.EXPERT,
        True,
    )
    assert step.is_ready and step.decisions[SPEED].settled_by is By.USUAL
    assert "what is left" not in str(
        kitchen.model.subjects()
    )  # no model is asked what a rule can tell


def test_the_world_comes_first(kitchen):
    kitchen.room["shelf"] = False
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by, goal.is_first_choice) == (
        "ledge",
        By.WORLD,
        False,
    )
    assert [str(each) for each in goal.left_out["shelf"]] == [
        "there is no room on the shelf (measured now)"
    ]


def test_nothing_is_possible(kitchen):
    kitchen.room = {"shelf": False, "ledge": False}
    step = kitchen.prepared()
    assert (
        step.decisions["goal"].value is None
        and step.decisions["goal"].settled_by is By.WORLD
        and not step.is_ready
    )


def test_nobody_is_asked_while_nothing_is_possible(kitchen):
    kitchen.room = {"shelf": False, "ledge": False}
    step = kitchen.prepared()
    assert step.questions == [] and [*kitchen.model.subjects()] == []


def test_everybody_is_asked_once_something_has_become_possible(kitchen):
    kitchen.room = {"shelf": False, "ledge": False}
    step = kitchen.prepared()
    kitchen.room = {"shelf": True, "ledge": True}
    with step.coordinator.asking(kitchen.model):
        step.recheck()
    goal = step.decisions["goal"]
    assert step.is_ready and step.questions
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT)


def test_something_else_first_does_not_rule_out(kitchen):
    kitchen.room["shelf"], kitchen.needs["shelf"] = False, "open the door"
    assert kitchen.prepared().decisions["goal"].value == "shelf"


def test_a_warning_of_lasting_damage_rules_out_and_comes_before_the_expert(kitchen):
    kitchen.causes.says["risks"] = [SHELF_BREAKS]
    kitchen.model.means = [("breaks", "shelf", Says.AGAINST, True, None)]
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("ledge", By.CARE)


def test_a_warning_of_what_can_be_undone_does_not(kitchen):
    kitchen.causes.says["risks"] = [{"words": "on the shelf it may tip over"}]
    kitchen.model.means = [("tip over", "shelf", Says.AGAINST, False, None)]
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT)
    assert [each.expert.name for each in goal.overruled] == ["causes"]


def test_a_danger_of_the_action_as_such_rules_out_no_option(kitchen):
    """
    Once the knife was left out for cutting bread, since a blade can slip.
    """
    kitchen.causes.says["risks"] = [SHELF_BREAKS]
    kitchen.model.means = [(SHELF_BREAKS["words"], "shelf", Says.AGAINST, True, None)]
    kitchen.model.dangers_of_the_action = (SHELF_BREAKS["words"],)
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT) and [
        each.expert.name for each in goal.overruled
    ] == ["causes"]


def test_a_guess_of_the_expert_is_weighed_with_the_rest(kitchen):
    for each in kitchen.places.says["usual"]:
        each["is_makeshift"] = True
    kitchen.model.left = ("ledge", ("or else on the ledge",))
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("ledge", By.REASONING)


UNFIT = {"option": "shelf", "says": Says.AGAINST, "words": "the shelf is full already"}


def test_a_favourite_that_does_not_suit_is_weighed(kitchen):
    """
    Once milk was poured into a full mug, since a mug is usual for drinking, and nobody
    had measured that it was full.
    """
    kitchen.causes.says["risks"] = [UNFIT]
    kitchen.model.left = ("ledge", ("or else on the ledge",))
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("ledge", By.REASONING)
    [clash] = kitchen.coordinator.clashes
    assert (clash.followed, clash.other, clash.chosen, clash.instead) == (
        "causes",
        "places",
        "ledge",
        "shelf",
    )


def test_what_only_a_model_claims_settles_nothing_until_it_is_seen(kitchen):
    """
    Once a model that described drawers said that nothing can stand on them.

    That is no reason to leave them out.
    """
    claimed = kitchen.causes.says["risks"] = [
        UNFIT | {"original": Told(words=UNFIT["words"], said_by="some model")}
    ]
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT)
    claimed[0]["original"].evidence.append(
        Evidence(agrees=True, what="it was full", source="a camera")
    )
    kitchen.model.left = ("ledge", ("or else on the ledge",))
    assert kitchen.prepared(day="another").decisions["goal"].value == "ledge"


def test_having_tried_both_shows_who_was_right(kitchen):
    """
    After that the one who was right comes first by itself, and no model has to weigh it
    any more.
    """
    kitchen.causes.says["risks"] = [UNFIT]
    kitchen.model.left = ("ledge", ("or else on the ledge",))
    for day in range(4):
        followed = kitchen.prepared(day=day)
        [clash] = kitchen.coordinator.clashes_during_step(step=followed)
        kitchen.stands = True
        well = followed.finish(done=True, source=PHYSICS)
        lost = kitchen.prepared(day=day)
        lost.try_instead(field_name="goal", option=clash.instead, source=PHYSICS)
        kitchen.stands = False
        assert kitchen.coordinator.compare(
            clash=clash, followed=well, instead=lost.finish(done=True, source=PHYSICS)
        )
    goal = kitchen.prepared(day="another").decisions["goal"]
    assert (goal.value, goal.settled_by) == (
        "ledge",
        By.EXPERT,
    ) and "causes" in goal.because


def test_what_nobody_speaks_for_is_not_taken_only_because_it_is_left(kitchen):
    """
    Once milk was to be poured into a soap bottle, since the plate was not hollow and
    the mug was full.
    """
    kitchen.places.says["usual"] = [UNFIT]
    kitchen.model.left = ("none of them", ())
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == (None, By.REASONING)


def test_reasoning_only_for_what_is_left(kitchen):
    for each in kitchen.places.says["usual"]:
        each["rank"] = 0
    kitchen.model.left = ("ledge", ("or else on the ledge",))
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by, goal.said_by) == (
        "ledge",
        By.REASONING,
        "a scripted model",
    )
    assert goal.is_hypothesis


def test_reasoning_may_say_none(kitchen):
    kitchen.places.says["usual"] = []
    kitchen.model.means, kitchen.materials.says["care"] = (
        [("odd", "shelf", Says.AGAINST, False, None)],
        [{"words": "it is odd"}],
    )
    step = kitchen.prepared()
    assert step.decisions["goal"].value is None and not step.is_ready


def test_without_a_model_it_stops_and_says_so(kitchen):
    kitchen.causes.says["risks"] = [SHELF_BREAKS]
    step = kitchen.step()
    assert not step.prepare()  # nobody can be asked
    goal = step.decisions["goal"]
    assert (
        goal.settled_by is By.NOBODY
        and "may be a warning" in goal.because
        and "causes" in goal.because
    )
    assert {*kitchen.causes.asked, *kitchen.materials.asked, *kitchen.places.asked} == {
        "risks",
        "care",
        "usual",
    }  # everybody is asked all the same


def test_a_model_that_keeps_breaking_the_rules_is_not_believed(kitchen):
    kitchen.model.experts = {"goal": "places"}  # and nobody for the speed
    step = kitchen.prepared()
    assert kitchen.model.subjects().count("what to ask") == 3
    assert not step.expected and not step.usual_expert and not step.is_ready


def test_equally_good_ones_do_not_stop_the_robot(kitchen):
    for each in kitchen.places.says["usual"]:
        each["rank"] = 0
    kitchen.model.left = ("any of them", ("room on the shelf",))
    step = kitchen.prepared()
    assert (
        step.is_ready
        and step.decisions["goal"].value == "shelf"
        and "equally good" in step.decisions["goal"].because
    )


def test_equally_good_ones_without_anybody_to_ask(kitchen):
    for each in kitchen.places.says["usual"]:
        each["rank"] = 0
    kitchen.model._left = lambda text: None
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == (
        "shelf",
        By.EXPERT,
    ) and "nobody gave a reason" in goal.because


def test_any_is_not_offered_if_nobody_speaks_for_them(kitchen):
    kitchen.places.says["usual"] = []
    kitchen.model.left = ("any of them", ("room on the shelf",))
    assert not kitchen.prepared().is_ready
    assert "any of them" not in str(
        [
            each.form
            for each in kitchen.model.asked
            if each.subject.startswith("what is left")
        ][0]
    )


def test_every_number_is_thought_of(kitchen):
    kitchen.causes.says["risks"] = [SHELF_BREAKS]
    answer = kitchen.model._means
    kitchen.model._means = lambda text: answer(text) | {"nothing_to_mind": []}
    step = kitchen.prepared()
    assert (
        not step.is_ready and "neither in any reading" in kitchen.model.asked[-1].text
    )


def test_a_system_that_breaks_keeps_nobody_from_answering(kitchen):
    kitchen.causes.says["risks"] = RuntimeError("the file is gone")
    step = kitchen.prepared()
    assert step.is_ready
    assert "the file is gone" in next(
        each.problem for each in step.questions if each.expert is kitchen.causes
    )


def test_warnings_are_asked_for_whether_the_model_thinks_of_them_or_not(kitchen):
    step = kitchen.prepared()
    assert [each.topic for each in step.questions if each.is_added] == ["risks"]


def test_what_cannot_warn_is_not_added(kitchen):
    from kr_systems.coordinator import Topic

    kitchen.materials.topics += (Topic(name="colour", words="what colour it is"),)
    kitchen.prepared()
    assert "colour" not in kitchen.materials.asked


def test_no_model_is_asked_while_the_robot_moves(kitchen):
    step = kitchen.step()
    with (
        kitchen.coordinator.asking(kitchen.model),
        kitchen.coordinator.moving(),
        pytest.raises(RobotIsMoving),
    ):
        step.prepare()
    assert not kitchen.model.asked


def test_what_was_answered_is_kept(make_kitchen):
    make_kitchen().prepared()
    again = make_kitchen()
    step = again.step()
    assert step.prepare() and not again.model.asked  # without any model
    assert step.expected[0].said_by == "a scripted model"


def test_two_systems_of_one_name_or_no_field_are_refused(kitchen):
    from kr_systems.coordinator import Coordinator

    with pytest.raises(CoordinatorError):
        Coordinator(experts=[kitchen.places, kitchen.places])
    with pytest.raises(CoordinatorError):
        kitchen.coordinator.step(name="x", words="x", things={}, fields=[])


def test_something_that_no_action_or_thing_was_made_for(kitchen):
    """
    Nothing in the coordinator knows a jar from a glorp.
    """
    step = kitchen.prepared(moves="glorp")
    assert (
        step.is_ready
        and step.finish(done=True, source=KINEMATIC).ended is Ended.AS_WANTED
    )


def test_a_model_that_is_not_there(kitchen):
    kitchen.model.answer = lambda question: (_ for _ in ()).throw(NoAnswer("no"))
    assert not kitchen.prepared().is_ready


def test_a_system_that_keeps_no_list_of_its_questions_can_still_answer(kitchen):
    import contextlib
    from types import SimpleNamespace

    kitchen.places.system = SimpleNamespace(
        asking=lambda model, most: contextlib.nullcontext(SimpleNamespace())
    )
    step = kitchen.prepared()
    assert (
        step.is_ready
        and step.decisions["goal"].settled_by is By.EXPERT
        and not kitchen.coordinator.lent
    )


def test_what_the_expert_says_of_the_option_itself_comes_before_what_a_model_made_of_the_rest(
    kitchen,
):
    """
    Once nothing was good for wiping, since the sponge was told to be against it by what
    holds for the countertop, and the whisk by what holds for the whisk.
    """
    kitchen.places.says["usual"] = [
        {
            "words": "the shelf is not fit for it",
            "option": "shelf",
            "says": Says.AGAINST,
        },
        {"words": "the jar soaks up water"},
    ]
    kitchen.model.means = [("soaks up", "ledge", Says.AGAINST, False, None)]
    kitchen.model.left = ("ledge", ("soaks up",))
    goal = kitchen.prepared().decisions["goal"]
    assert goal.value == "ledge" and "shelf" in goal.left_out


def test_a_warning_that_leaves_only_what_does_not_suit_is_weighed(kitchen):
    """
    Once the sponge was ruled out for wiping by what water does to the countertop, and
    only a screwdriver was left.
    """
    kitchen.places.says["usual"] = [
        {
            "words": "the shelf is not fit for it",
            "option": "shelf",
            "says": Says.AGAINST,
        }
    ]
    kitchen.causes.says["risks"] = [{"words": "the jar swells once it is wet"}]
    kitchen.model.means = [("swells", "ledge", Says.AGAINST, True, None)]
    kitchen.model.left = ("ledge", ("swells",))
    assert kitchen.prepared().decisions["goal"].value == "ledge"


def test_nothing_is_taken_if_the_systems_say_of_each_that_it_does_not_suit(kitchen):
    kitchen.places.says["usual"] = [
        {
            "words": "the shelf is not fit for it",
            "option": "shelf",
            "says": Says.AGAINST,
        }
    ]
    kitchen.causes.says["risks"] = [
        {"words": "the ledge breaks", "option": "ledge", "says": Says.AGAINST}
    ]
    kitchen.model.means = [("the ledge breaks", "ledge", Says.AGAINST, True, None)]
    kitchen.model.left = ("none of them", ("there is room on the shelf",))
    assert kitchen.prepared().decisions["goal"].value is None


def test_a_warning_that_is_met_with_care_rules_out_no_option(kitchen):
    """
    Once a mug was put on the sofa, since "it breaks if it is knocked against something
    hard" was held against every hard place.
    """
    kitchen.causes.says["risks"] = [SHELF_BREAKS]
    kitchen.model.means = [
        ("breaks", "shelf", Says.AGAINST, True, None),
        ("breaks", SPEED, Says.TAKE_CARE, False, None),
    ]
    kitchen.model.numbers = {SPEED: (0.05, ())}
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT) and [
        each.expert.name for each in goal.overruled
    ] == ["causes"]


def test_its_own_word_on_an_option_comes_before_what_a_model_made_of_the_rest_for_that_option(
    kitchen,
):
    """
    Once the milk was poured into a mug that is full, as the properties said, since they
    also said that milk spills, and a model took that to speak for the mug.
    """
    kitchen.places.says["usual"] = [
        {"words": "the shelf is full", "option": "shelf", "says": Says.AGAINST},
        {"words": "the jar spills"},
    ]
    kitchen.model.means = [("spills", "shelf", Says.FOR, False, None)]
    goal = kitchen.prepared().decisions["goal"]
    assert goal.value != "shelf" and "shelf" in goal.left_out


def test_the_wrong_one_of_the_three_words_is_taken_as_it_can_only_be_meant(kitchen):
    """
    Once nothing was wiped, since a model said three times that care is to be taken with
    a sponge, and only numbers can have that.
    """
    kitchen.can_wait()
    kitchen.causes.says["risks"] = [{"words": "it breaks if it is dropped"}]
    kitchen.model.means = [
        ("dropped", "ledge", Says.TAKE_CARE, True, None),
        ("dropped", SPEED, Says.AGAINST, False, None),
        ("dropped", WAY, Says.TAKE_CARE, False, None),
    ]
    kitchen.model.numbers = {SPEED: (0.05, ())}
    step = kitchen.prepared()
    assert {
        (each.about, each.says)
        for each in step.readings
        if "dropped" in each.said.words
    } == {(SPEED, Says.TAKE_CARE), (WAY, Says.FOR)}
    assert (
        kitchen.model.subjects().count("what it means") == 1
    )  # and nobody had to ask twice


def test_a_danger_that_nobody_has_seen_rules_nothing_out_and_is_kept_with_it(kitchen):
    """
    Once a whisk on a table was not grasped from above, since it might have been hot.
    """
    kitchen.causes.says["risks"] = [SHELF_BREAKS | {"is_unseen": True}]
    kitchen.model.means = [("breaks", "shelf", Says.AGAINST, True, None)]
    goal = kitchen.prepared().decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.EXPERT)
    assert "nobody has seen" in goal.unsure_because


def test_the_last_one_left_is_taken_without_a_model_if_nobody_minds(kitchen):
    kitchen.room["ledge"] = False
    kitchen.places.says["usual"] = []
    step = kitchen.prepared()
    goal = step.decisions["goal"]
    assert (goal.value, goal.settled_by) == ("shelf", By.WORLD)
    assert "what is left" not in str(kitchen.model.subjects())


def test_what_is_left_once_the_others_were_taken_is_asked_about(kitchen):
    """
    Once the floor was taken for a mug without a question, since the table was used up.
    """
    step = kitchen.prepared()
    assert step.next_best(field_name="goal").settled_by is not By.WORLD


def test_a_number_that_is_as_careful_as_can_be_is_not_asked_for(kitchen):
    kitchen.careful_most = 0.4
    kitchen.materials.says["care"] = [{"words": "the jar breaks"}]
    kitchen.model.means = [("jar breaks", SPEED, Says.TAKE_CARE, True, None)]
    speed = kitchen.prepared().decisions[SPEED]
    assert (speed.number, speed.settled_by) == (0.4, By.USUAL)
    assert "careful" in speed.because


def test_what_the_action_says_of_the_ending_is_not_asked(kitchen):
    step = kitchen.step()
    step.measures[1].wanted = False
    with kitchen.coordinator.asking(kitchen.model, most=30):
        step.prepare()
    assert [each.name for each in step.open_measures] == ["it stands on the goal"]
    assert {each.measure.name: each.wanted for each in step.expected}[
        "nothing pressed on it too hard"
    ] is False
