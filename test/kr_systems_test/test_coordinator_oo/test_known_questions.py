"""
What the world says to each of the known questions, in the kitchen of the tests.
"""

import pytest
from kr_systems.knowledge_core import NOT_KNOWN, FactSource, WorldFact
from krrood.entity_query_language.factories import entity, variable

from kr_systems.coordinator_oo import Coordinator, Grade
from kr_systems.coordinator_sdt import PuttingAway
from kr_systems.coordinator_sdt.known_questions import KnownQuestion, known_questions


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    return small_scene.make()


@pytest.fixture(scope="module")
def away(kitchen):
    return PuttingAway(coordinator=Coordinator(experts=[]), context=kitchen.context, graspable=kitchen.milk, arm=kitchen.arm, intention="Put the milk away")


def look(away, question, about):
    (found,) = (each for each in away.step.world_questions if each.name == question)
    assert about in found.about, found.about
    return found.look(about)


def test_every_question_can_be_asked_of_something(away):
    assert len(away.step.world_questions) == len(KnownQuestion.all_kinds()) - 1, "this kitchen has no rooms"
    names = [each.name for each in away.step.world_questions]
    assert len({*names}) == len(names) == len({each.answered_by for each in away.step.world_questions})


def test_every_question_has_an_answer_for_all_that_it_can_be_asked_of(away):
    before = away.world.moment
    for each in away.step.world_questions:
        for name in each.about:
            fact = each.look(name)
            assert name in fact.words and not fact.rules_out
            assert (fact.holds is NOT_KNOWN) == (fact.grade is Grade.NOT_SEEN) == (fact.what is None)
            if fact.what is not None:
                assert "cabinet" not in str(fact.what) and "milk.stl" not in str(fact.what), "no names are kept"
    assert away.world.moment == before, "asking leaves the world alone"


def test_sizes_are_those_of_the_carton(away):
    words = look(away, "how large it is", "graspable").words
    assert "19 cm large" in words, words


def test_behind_a_shut_door_nothing_is_not_an_answer(away):
    inside = look(away, "what stands on it or in it", "Fridge cabinet3")
    assert inside.holds is NOT_KNOWN and "since it is shut" in inside.words
    island = look(away, "what stands on it or in it", "CounterTop island_countertop")
    assert island.holds is True and "milk" in island.words


def test_what_cram_keeps_for_itself_is_no_note(away):
    assert look(away, "what somebody has noted of it", "graspable").words.endswith("noted: fill level 0.5")


def test_a_drawer_is_no_vessel(away):
    (found,) = (each for each in away.step.world_questions if each.name == "how full it is")
    assert found.about == ["graspable"]


def test_doors(away):
    assert "0%" in look(away, "how far its doors stand open", "Fridge cabinet3").words


def test_the_world_agent_was_asked(away):
    look(away, "how high its top is above the floor", "CounterTop island_countertop")
    fact = variable(WorldFact, away.world.facts)
    asked = entity(fact).where(fact.asked_by == "coordinator", fact.source == FactSource.MEASURED).tolist()
    assert "HeightOfTopOf" in {type(each.question).__name__ for each in asked}


def test_the_options_change_nothing(kitchen, away):
    assert known_questions(world=away.world, things={}) == []
