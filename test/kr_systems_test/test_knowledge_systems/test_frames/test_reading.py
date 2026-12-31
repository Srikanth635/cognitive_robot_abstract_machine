"""Chores that are called by an -ing form, and texts of several sentences."""

import pytest

from kr_systems.knowledge_systems.frames import FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.reading.instructions import read_instruction
from kr_systems.knowledge_systems.frames.reading.phrasing import as_request, infinitive, sentences


def understood(text):
    return FrameGenerator(knowledge=KnowledgeBase(describer=household())).understand(text).representation()


def goals(text):
    return [goal.partition(" ")[0] for goal in understood(text).goals]


@pytest.mark.parametrize(
    "word, verb",
    [
        ("mopping", "mop"),
        ("cleaning", "clean"),
        ("making", "make"),
        ("putting", "put"),
        ("adding", "add"),
        ("filling", "fill"),
        ("storing", "store"),
        ("preparing", "prepare"),
        ("handling", "handle"),
        ("watering", "water"),
        ("repairing", "repair"),
        ("changing", "change"),
        ("hanging", "hang"),
    ],
)
def test_infinitive(word, verb):
    assert infinitive(word) == verb


@pytest.mark.parametrize("word", ["bring", "string", "something", "ceiling", "clean"])
def test_what_is_no_ing_form(word):
    assert infinitive(word) is None


@pytest.mark.parametrize(
    "chore, request_",
    [
        ("mopping floors", "mop floors"),
        ("putting food in the fridge", "put food in the fridge"),
        ("making a drink", "make a drink"),
        ("polishing shoes", "polish shoes"),
        ("picking up the cup", "pick up the cup"),
        ("turning off the lamp", "turn off the lamp"),
        ("doing the dishes", "do the dishes"),
        ("please wiping the table", "please wipe the table"),
        ("taking the cup and washing it", "take the cup and wash it"),
    ],
)
def test_a_chore_is_read_like_the_request(chore, request_):
    chores, requests = read_instruction(chore), read_instruction(request_)
    assert [getattr(part, "action", part) for part in chores] == [getattr(part, "action", part) for part in requests]
    assert [str(getattr(p, "nouns", p)) for p in chores] == [str(getattr(p, "nouns", p)) for p in requests]


def test_what_is_said_of_a_thing_is_no_chore():
    assert as_request("washing machine is broken") == "washing machine is broken"
    assert understood("washing machine is leaking").input == "scenario"
    assert understood("the dining table is dirty").input == "scenario"


def test_sentences():
    assert sentences("Take 1.5 l of milk, eggs etc. from the fridge. Stop! ok") == [
        "Take 1.5 l of milk, eggs etc from the fridge",
        "Stop",
        "ok",
    ]


def test_a_full_stop_separates_like_a_comma():
    text = "Take the apple out of the fridge. Slice the apple with a knife."
    assert goals(text) == goals(text.replace(". ", ", ", 1)) == ["TakingOut", "Slicing"]
    assert goals("Grab the phone. Turn on the computer.") == ["PickingUp", "SwitchingOn"]


def test_a_pronoun_reaches_back_over_a_full_stop():
    frames = understood("Take the cup. Wash it.")
    assert frames.frame("Washing").slot("target").frame == frames.frame("PickingUp").slot("target").frame


def test_a_sentence_that_is_not_understood_is_not_passed_over():
    representation = understood("Wash the cup. Frobnicate the theremin.")
    assert [goal.partition(" ")[0] for goal in representation.goals] == ["Washing"]
    assert any("left out" in remark and "Theremin" in remark for remark in representation.remarks)
