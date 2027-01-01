"""What slots hold: numbers that know their unit and range, words from a list, and words that stand for a frame."""

import copy
import json
import pickle
import typing

import pytest
from krrood.entity_query_language.factories import entity

from kr_systems.knowledge_systems.frames import Frames, KnowledgeBase, household, learn_library
from kr_systems.knowledge_systems.frames.asking.known import NoSuchName
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Cup, Shelf
from kr_systems.knowledge_systems.frames.frame_classes.frame import Status
from kr_systems.knowledge_systems.frames.frame_classes.materials import MATERIALS
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.values import (
    NOT_KNOWN,
    SORT_OF,
    WORDS,
    Colour,
    Duration,
    Length,
    Mass,
    MaterialWord,
    NotComparable,
    Quantity,
    choices,
    typed,
)


@pytest.fixture(scope="module")
def frames():
    return Frames()


def test_a_quantity_is_a_number_that_knows_its_unit_and_range():
    weight = Cup().weight
    assert type(weight) is Mass and weight == 0.3 and weight.unit == "kg"
    assert (weight.typical, weight.low, weight.high) == (0.3, 0.15, 0.7)
    assert weight < 0.5 and weight < Mass(0.5) and not weight < 0.3 and weight <= 0.3
    assert repr(weight) == "Mass(0.3, low=0.15, high=0.7)" and weight.in_words() == "0.3 kg"


def test_only_what_is_of_the_same_sort_can_be_compared():
    with pytest.raises(NotComparable):
        Mass(1.0) < Length(80.0)  # noqa: B015
    assert Mass(1.0) != Length(1.0) and Quantity(1.0, unit="MPa") == 1.0
    assert Duration(2.0, unit="min") < Duration(1.0, unit="days") and Duration(1.0, unit="min") == Duration(
        60.0, unit="s"
    )
    with pytest.raises(ValueError):
        Mass(1.0, unit="mm")


def test_a_range_that_nobody_gave_is_not_known():
    weight = Mass(0.3)
    assert weight.low is NOT_KNOWN and weight.high is NOT_KNOWN


def test_the_digital_twin_gets_metres_and_kelvin():
    assert Length(80.0).si == pytest.approx(0.08) and typed("temperature", 4.0, "°C").si == pytest.approx(277.15)


def test_every_declared_slot_has_the_type_that_its_unit_and_name_ask_for():
    for kind in (*ENTITIES, *MATERIALS):
        hints = typing.get_type_hints(kind)
        for name, slot in own_slots(kind).items():
            held = next(each for each in typing.get_args(hints[name]) if each is not type(None))
            if slot.unit or name in WORDS:
                assert held is (SORT_OF[slot.unit] if slot.unit else WORDS[name]), (kind, name)


def test_what_is_seen_gets_the_type_of_its_slot():
    cup = Cup()
    cup.observe("weight", 0.25)
    cup.observe("colour", "red")
    cup.believe("location", shelf := Shelf(), Status.STATED)
    assert type(cup.weight) is Mass and cup.colour is Colour.RED and cup.location is shelf


def test_a_colour_that_is_in_no_list_can_still_be_seen():
    cup = Cup()
    cup.observe("colour", "lilac")
    assert cup.colour == "lilac" and "lilac" not in choices("colour")


def test_what_is_saved_are_plain_numbers_and_words():
    slot = Slot(name="colour", typical="white", confidence=0.5, is_text=True, alternatives=(("blue", 0.1),))
    assert type(slot.typical) is Colour and type(slot.alternatives[0][0]) is Colour
    for value in (Mass(0.3, 0.1, 0.7), Colour.RED, MaterialWord("glass")):
        assert type(pack(value)) in (float, str) and json.loads(json.dumps(pack(value))) == value


@pytest.mark.parametrize("value", [Mass(0.3, 0.0, 0.7), Length(3.0), Duration(2.0, unit="min")])
def test_a_copy_is_the_same(value):
    for other in (copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
        assert repr(other) == repr(value) and type(other) is type(value)


def test_ranges_and_words_in_queries(frames):
    thing = frames.things()
    never_heavy = {each.name for each in entity(thing).where(thing.is_a("Vessel"), thing.weight.high != None, thing.weight.high < 1).tolist()}
    assert "Mug" in never_heavy and "Bucket" not in never_heavy
    red = entity(thing).where(thing.colour == "red").tolist()
    assert "Tomato" in red and red == entity(thing).where(thing.colour == Colour.RED).tolist()
    with pytest.raises(NoSuchName, match="no colour 'redd'"):
        entity(thing).where(thing.colour == "redd").tolist()


def test_words_lead_to_frames(frames):
    milk, knife = frames.frame("Milk"), frames.frame("Knife")
    assert milk.kept_in == "Carton" and milk.kept_in == "carton" and milk.kept_in.weight > 0
    assert knife.material == "steel" and knife.material.washing_care == "little"
    assert all(t.material.word == t.material for t in frames.stored if t.sort == "thing" and t.material)


def test_every_default_of_the_library_is_in_the_lists():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    for kind in knowledge.kinds:
        for name, slot in knowledge.slots(kind).items():
            if slot.typical is not None and slot.unit:
                assert isinstance(slot.typical, Quantity), (kind, slot)
            if words := choices(name):
                assert set(slot.usual) <= set(words), (kind, slot)
