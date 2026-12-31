"""
A model that would have to know something of the world picks one of the known questions,
and the world answers it.
"""

import pytest
from kr_systems.knowledge_core import NOT_KNOWN

from kr_systems.coordinator_oo import Amount, By, Fact, Said, WorldQuestion
from kr_systems.coordinator_oo.structure import AskedOfWorld, ToldByWorld

HEIGHT = "how high it is"


@pytest.fixture
def heights():
    return {"shelf": 1.8, "ledge": 0.9}


@pytest.fixture
def unsure(kitchen, heights):
    return make_unsure(kitchen, heights)


def make_unsure(kitchen, heights):
    """
    Nobody says where the jar goes, so a model has to choose, and wants to know the
    height of the shelf first.
    """

    def look(name):
        if heights[name] is NOT_KNOWN:
            return Fact(words=f"nobody knows how high the {name} is", holds=NOT_KNOWN)
        return Fact(words=f"the {name} is {heights[name]} m high", what=Amount(value=heights[name], unit="m"))

    kitchen.places.says = {"usual": []}
    kitchen.world_questions = [WorldQuestion(name=HEIGHT, answered_by="HeightOf", about=["shelf", "ledge"], look=look)]
    kitchen.model.look_up = ((HEIGHT, "shelf"),)
    kitchen.model.left = ("ledge", ("room on the ledge", "m high"))
    return kitchen


def times_left(kitchen):
    return kitchen.model.subjects().count("what is left")


def test_the_answer_is_there_when_it_is_asked_once_more(unsure):
    step = unsure.prepared()
    asked = [each.text for each in unsure.model.asked if each.subject.startswith("what is left")]
    assert len(asked) == 2 and "1.8 m high" not in asked[0] and "1.8 m high" in asked[1]
    (found,) = step.looked_up
    assert found.said_by == "a scripted model" and found.fact.said_by is None, "it picked, and the world answered"
    decision = step.decisions["goal"]
    assert decision.chosen.name == "ledge" and decision.settled_by is By.REASONING
    assert found.fact in decision.rests_on
    assert step.missing == []


def test_the_question_is_kept_and_not_its_words(make_kitchen, heights):
    make_unsure(make_kitchen(), heights).prepared()
    later = make_unsure(make_kitchen(), heights)
    later.world_questions[0].name = "its height"
    step = later.prepared()
    assert times_left(later) == 0, "both the question and what follows are known"
    assert [each.picked.question_name for each in step.looked_up] == ["its height"]
    assert step.decisions["goal"].chosen.name == "ledge" and step.decisions["goal"].is_known
    first, then = sorted(later.coordinator.experience.choices, key=lambda each: len(each.minded))
    assert [type(each) for each in first.to_look_up] == [AskedOfWorld] and first.chosen is None
    assert any(isinstance(each.what, ToldByWorld) for each in then.minded if hasattr(each, "what"))


def test_another_answer_is_no_known_case(make_kitchen, heights):
    make_unsure(make_kitchen(), heights).prepared()
    later = make_unsure(make_kitchen(), heights | {"shelf": 0.4})
    later.prepared()
    assert times_left(later) == 1, "what to look up is known, and what follows from this answer is not"


def test_an_unknown_question_makes_nobody_guess(make_kitchen, heights):
    make_unsure(make_kitchen(), heights).prepared()
    later = make_unsure(make_kitchen(), heights)
    later.world_questions = []
    later.model.left = ("ledge", ("room on the ledge",))
    later.prepared()
    assert times_left(later) == 1


def test_not_known_is_an_answer(make_kitchen, heights):
    unsure = make_unsure(make_kitchen(), heights | {"shelf": NOT_KNOWN})
    unsure.model.left = ("ledge", ("room on the ledge",))
    (found,) = unsure.prepared().looked_up
    assert found.fact.holds is NOT_KNOWN and not found.fact.rules_out
    later = make_unsure(make_kitchen(), heights | {"shelf": NOT_KNOWN})
    later.prepared()
    assert times_left(later) == 0


def test_what_is_picked_has_to_be_possible(unsure):
    unsure.world_questions[0].about = ["ledge"]
    unsure.model.look_up = ((HEIGHT, "shelf"),)
    step = unsure.prepared()
    assert step.looked_up == [] and step.decisions["goal"].chosen is None


def test_only_what_rests_on_it_is_decided_anew(unsure, heights):
    step = unsure.prepared()
    decision = step.decisions["goal"]
    with unsure.coordinator.asking(unsure.model, most=30):
        step.recheck()
        assert step.decisions["goal"] is decision
        heights["shelf"] = 0.8
        step.recheck()
    assert step.decisions["goal"].earlier is decision
    assert step.looked_up[0].fact.words == "the shelf is 0.8 m high"


def test_nothing_is_looked_up_if_nobody_needs_it(kitchen, heights):
    make_unsure(kitchen, heights)
    kitchen.model.look_up = ()
    kitchen.model.left = ("ledge", ("room on the ledge",))
    step = kitchen.prepared()
    assert times_left(kitchen) == 1 and step.looked_up == []


def test_every_option_can_be_asked_about_at_once(unsure):
    unsure.model.look_up = ((HEIGHT, "every option"),)
    step = unsure.prepared()
    assert [each.picked.about for each in step.looked_up] == ["shelf", "ledge"]
    assert step.decisions["goal"].chosen.name == "ledge"
