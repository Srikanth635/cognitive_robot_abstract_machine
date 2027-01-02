"""
The order in which a system deals with what it does not know, the same for each that has
it.
"""

import copy

import pytest
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems import (
    DOES_NOT_APPLY,
    BasicFact,
    BasicFacts,
    Model,
    NoAnswer,
    Step,
    Trial,
    Trust,
)
from kr_systems.finding_out import describing_words, more_general_names
from kr_systems.knowledge_systems.frames.digital_twin import Frames
from kr_systems.knowledge_systems.properties.digital_twin import Properties
from ..test_knowledge_systems.test_properties.test_learning import WHISK, prepared

# %% What is asked


class CountsQuestions(Model):
    """
    Knows nothing, and notes what it is asked.
    """

    name = "nobody"

    def __init__(self):
        self.subjects = []

    def answer(self, question):
        self.subjects.append(question.subject)
        raise NoAnswer("nobody knows")


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture(params=[Frames, Properties])
def system(request):
    return request.param()


@pytest.fixture
def world():
    world = World.create_with_root_body(root_body_name="root")
    for kind in (twin.Mug, twin.UnknownObject):
        kind.create_with_new_body_in_world(
            name=kind.__name__, world=world, scale=Scale(x=0.09, y=0.08, z=0.1)
        )
    return world


def annotation_of(*, world, kind):
    [found] = world.get_semantic_annotations_by_type(semantic_annotation_type=kind)
    return found


# %% Names


def test_a_name_says_what_something_is_a_sort_of():
    assert (
        more_general_names("stainless coffee mug")
        == ("CoffeeMug", "Mug")
        == more_general_names("StainlessCoffeeMug")
    )
    assert more_general_names("mug") == ()
    assert describing_words("SteelCoffeeMug") == ("steel", "coffee")


# %% The steps


def test_what_is_stored_is_recalled(system):
    found = system.find_out(thing="Mug", property_name="material")
    assert (found.step, found.trust, found.is_hypothesis) == (
        Step.RECALLED,
        Trust.WRITTEN,
        False,
    )


def test_something_unheard_of_goes_by_its_more_general_kind_and_that_is_a_guess(system):
    found, usual = (
        system.find_out(thing=name, property_name="weight")
        for name in ("coffee mug", "Mug")
    )
    assert found.value == usual.value
    assert (found.step, found.trust, found.is_hypothesis) == (
        Step.WORKED_OUT,
        Trust.GUESSED,
        True,
    )


def test_a_material_in_the_name_counts_more_and_then_the_usual_weight_does_not_hold(
    system,
):
    assert system.find_out(thing="steel mug", property_name="material").value == "steel"
    assert not system.find_out(thing="steel mug", property_name="weight").is_known
    assert system.find_out(thing="ceramic mug", property_name="weight").is_known


def test_nobody_is_asked_for_what_can_be_worked_out(system):
    model = CountsQuestions()
    with system.asking(model):
        assert (
            system.find_out(thing="coffee mug", property_name="weight").step
            is Step.WORKED_OUT
        )
        assert model.subjects == []
        assert (
            system.find_out(thing="Samovar", property_name="weight").step
            is Step.NOT_KNOWN
        )
    assert model.subjects


def test_what_was_asked_is_recalled_the_next_time_and_stays_a_hypothesis():
    properties, model = Properties(), prepared(**{"thing Whisk": copy.deepcopy(WHISK)})
    with properties.asking(model):
        asked = properties.find_out(thing="Whisk", property_name="weight")
    again = properties.find_out(thing="whisk", property_name="weight")
    assert (asked.step, again.step) == (Step.ASKED, Step.RECALLED)
    assert (
        asked.value == again.value
        and again.said_by == model.name
        and again.trust is Trust.GUESSED
    )


def test_what_is_not_known_says_what_would_tell_it_and_what_it_matters_for(system):
    found = system.find_out(thing="Samovar", property_name="weight")
    assert not found.is_known and found.value == None  # noqa: E711
    assert found.trial is Trial.LIFTING


def test_only_what_depends_on_it_is_affected(frames):
    assert frames.find_out(
        thing="Samovar", property_name="weight"
    ).affected_actions == ("PickingUp",)
    affected = (
        Properties()
        .find_out(thing="Samovar", property_name="slenderness")
        .affected_actions
    )
    assert "Placing" in affected and "Navigating" not in affected


def test_what_makes_no_sense_is_an_answer():
    found = Properties().find_out(thing="Water", property_name="weight")
    assert found.is_known and found.value is DOES_NOT_APPLY


# %% Learning by acting


def test_what_was_learned_by_acting_counts_also_for_something_unheard_of(system):
    learned = system.learn_by_acting(
        thing="Samovar", property_name="weight", value=3.0, source="simulation"
    )
    assert learned == system.find_out(thing="samovar", property_name="weight")
    assert (float(learned.value), learned.step, learned.trust) == (
        3.0,
        Step.TRIED,
        Trust.SIMULATED,
    )


def test_what_was_learned_of_one_thing_says_nothing_of_another(system, world):
    unknown = annotation_of(world=world, kind=twin.UnknownObject)
    system.learn_by_acting(
        thing=unknown,
        property_name="weight",
        value=0.4,
        source="robot",
        is_simulation=False,
    )
    assert system.find_out(thing=unknown, property_name="weight").trust is Trust.SEEN
    assert (
        system.find_out(
            thing=annotation_of(world=world, kind=twin.Mug), property_name="weight"
        ).step
        is not Step.TRIED
    )


# %% In a world


def test_the_world_counts_first_also_for_something_of_no_kind(system, world):
    for kind in (twin.Mug, twin.UnknownObject):
        found = system.find_out(
            thing=annotation_of(world=world, kind=kind), property_name="height"
        )
        assert found.step is Step.LOOKED and float(found.value) == pytest.approx(100)


def test_it_can_be_asked_for_in_a_query(system, world):
    thing = variable(twin.HasRootBody, world.semantic_annotations)
    found = system.find_out(thing=thing, property_name="material")
    unknown = entity(thing).where(found.step == Step.NOT_KNOWN).tolist()
    assert unknown == [annotation_of(world=world, kind=twin.UnknownObject)]


# %% Together


def test_properties_go_by_the_family_that_the_frames_know(frames):
    kind = "Fridge"
    alone, together = Properties(), Properties()
    BasicFacts(systems=[frames, together]).connect()
    assert not alone.find_out(thing=kind, property_name="hollow").is_known
    assert together.find_out(thing=kind, property_name="hollow").step is Step.WORKED_OUT


def test_properties_go_by_a_kind_that_only_the_frames_know(frames):
    properties = Properties()
    BasicFacts(systems=[frames, properties]).connect()
    found = properties.find_out(thing="TomatoSoup", property_name="weight")
    assert found.step is Step.WORKED_OUT and found.is_hypothesis
    told = properties.told_by_others("Can")[BasicFact.MASS].value
    assert (found.value.low, found.value.high) == (told.low, told.high)
