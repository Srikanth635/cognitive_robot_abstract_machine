"""
The order in which a system deals with an action that nobody has described to it, the
same for each that describes actions.
"""

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems import DOES_NOT_APPLY, KnowledgeError, NotDescribed, Step, Trust
from kr_systems.finding_out_actions import SimilarAction, is_said_by
from kr_systems.knowledge_systems.causal.digital_twin import CausalSystem
from kr_systems.knowledge_systems.frames import Frames
from kr_systems.knowledge_systems.image_schemas.digital_twin import ImageSchemas
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from .test_finding_out import CountsQuestions


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture(params=[SensorimotorSystem, CausalSystem, ImageSchemas])
def system(request):
    return request.param()


@pytest.fixture
def system_with_frames(system, frames):
    system.understands_words_by = frames
    return system


# %% Names


@pytest.mark.parametrize(
    "action_name, words, is_meant",
    [
        ("PickingUp", "pick up the mug", True),
        ("PickingUp", "Pick the mug up", True),
        ("PickingUp", "pick a colour", False),
        ("Placing", "place the plate on the table", True),
        ("Pouring", "pouring milk", True),
        ("Placing", "", False),
    ],
)
def test_words_say_an_action_by_its_verb(action_name, words, is_meant):
    assert is_said_by(action_name=action_name, words=words) is is_meant


def test_the_same_can_be_said_of_other_things():
    known = {
        "name": "pour milk from a carton into a mug",
        "participants": ("hand", "carton", "milk", "mug"),
    }
    similar = SimilarAction.from_words(
        words="Pour the apple juice from a bottle into the glass.", **known
    )
    assert similar.counterparts == {
        "milk": "apple juice",
        "carton": "bottle",
        "mug": "glass",
    }
    assert similar.parts_for(things={"glass": 1, "hand": 2}) == {
        "milk": "apple juice",
        "carton": "bottle",
        "mug": 1,
        "hand": 2,
    }
    for other in ("pour milk into a mug", "drink milk from a carton", ""):
        assert SimilarAction.from_words(words=other, **known) is None


# %% The steps


def test_what_is_described_is_recalled(system):
    found = system.find_out(action="PickUpAction", object="mug")
    assert (found.step, found.value.name) == (Step.RECALLED, "PickingUp")
    assert found.trust is found.value.trust and "mug" in {
        *(
            found.value.things
            if isinstance(system, SensorimotorSystem)
            else found.value.participants
        ).values()
    }


def test_an_action_in_words_goes_by_the_general_one_and_that_is_a_guess(system):
    found = system.find_out(action="pick up the mug", object="mug")
    assert (found.step, found.taken_from, found.trust, found.is_hypothesis) == (
        Step.WORKED_OUT,
        "PickingUp",
        Trust.GUESSED,
        True,
    )


def test_the_frames_say_which_action_another_verb_means(system, frames):
    words = {
        "grab the cup": "PickingUp",
        "put the mug on the table": "Placing",
        "bring the mug from the counter to the table": "Transporting",
    }
    assert {each: frames.action_meant_by(words=each) for each in words} == words
    assert not system.find_out(action="grab the cup").is_known
    system.understands_words_by = frames
    assert {each: system.find_out(action=each).taken_from for each in words} == words


def test_several_actions_are_not_taken_for_one(system_with_frames):
    found = system_with_frames.find_out(action="pick up the mug and juggle it")
    assert not found.is_known and found.because


def test_nobody_is_asked_for_what_can_be_worked_out(system):
    model = CountsQuestions()
    with system.asking(model):
        system.find_out(action="pick up the mug")
        system.find_out(action="PickingUp")
        assert model.subjects == []
        found = system.find_out(action="juggle three eggs")
    assert model.subjects and {*model.subjects} == {"juggle three eggs"}
    assert found.step is Step.NOT_KNOWN and "nobody knows" in found.because


def test_asking_directly_still_says_that_there_is_nothing(system):
    with pytest.raises(NotDescribed):
        system._described(action="juggle three eggs", things={})


def test_nobody_else_takes_part_in_what_is_described(system):
    with pytest.raises((KnowledgeError, ValueError)):
        system.find_out(action="PickingUp", audience="everybody")


def test_it_can_be_asked_for_in_a_query(system):
    action = variable(str, ["pick up the mug", "juggle three eggs"])
    found = system.find_out(action=action)
    assert entity(action).where(found.step == Step.NOT_KNOWN).tolist() == [
        "juggle three eggs"
    ]


# %% What only some of them have


def test_similar_events_lend_their_scenes_to_other_things(frames):
    schemas = ImageSchemas()
    schemas.understands_words_by = frames
    found = schemas.find_out(action="put the orange into the bowl", bowl="blue bowl")
    assert found.taken_from == "put an apple into a bowl"
    assert found.value.participants["apple"] == "orange"
    assert found.value.participants["bowl"] == "blue bowl"
    assert schemas.find_out(action="put the mug on the table").taken_from == "Placing"


def test_causes_of_something_similar_in_words():
    found = CausalSystem().find_out(action="warm soup in a pan on the stove")
    assert found.taken_from == "warm milk in a pot on the stove"
    assert found.value.participants["pot"] == "pan"


def test_driving_with_an_empty_hand_has_no_phases_and_nobody_is_asked():
    flanagan, model = SensorimotorSystem(), CountsQuestions()
    with flanagan.asking(model):
        for words in ("NavigateAction", "navigate to the table"):
            found = flanagan.find_out(action=words)
            assert found.is_known and found.value is DOES_NOT_APPLY
    assert model.subjects == []
