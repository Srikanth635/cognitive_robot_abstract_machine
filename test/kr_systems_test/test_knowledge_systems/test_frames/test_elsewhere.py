"""What a thing would do, and what materials are like, is not said by frames.  Only the checks know it, and tell nobody."""

import dataclasses
import json
from pathlib import Path

import pytest
from krrood.entity_query_language.factories import entity

from kr_systems.knowledge_systems import frames
from kr_systems.knowledge_systems.frames import Frames, KnowledgeBase
from kr_systems.knowledge_systems.frames.asking.known import NoSuchName
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import ELSEWHERE, OF_MATERIALS
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES
from kr_systems.knowledge_systems.frames.frame_classes.materials import MATERIALS, Material, PlasticMaterial
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.physics import PHYSICS, physics_of
from kr_systems.knowledge_systems.frames.writing.library import household

LIBRARY = Path(frames.__file__).parent / "writing"


@pytest.fixture(scope="module")
def frames():
    return Frames()


def test_no_frame_says_it(frames):
    said = {(frame.name, slot.name) for frame in frames.stored for slot in getattr(frame, "slots", ()) if slot.name in ELSEWHERE}
    assert {slot for _, slot in said} <= {"hard"}, "only of the places where something can fall"
    assert not said & {(material.__name__, slot) for material in MATERIALS for slot in OF_MATERIALS}
    assert frames.frame("Cup").material == "ceramic" and frames.frame("Cup").material.washing_care == "some"


@pytest.mark.parametrize("file", ["household_things.json", "model_things.json", "example_things.json"])
def test_it_is_not_in_the_library(file):
    def names(data):
        if isinstance(data, dict):
            yield data.get("name")
            data = data.values()
        for each in data if not isinstance(data, str | int | float | None) else ():
            yield from names(each)

    assert not ELSEWHERE & set(names(json.loads((LIBRARY / file).read_text())))


@pytest.mark.parametrize("name", ["fragile", "heat_resistant", "density", "burns", "deformable", "rollable", "sharp"])
def test_whoever_asks_for_it_is_told_and_no_model_is_asked(frames, name):
    thing = frames.things()
    with frames.asking(household()) as asked, pytest.raises(NoSuchName, match="what it is usually made of"):
        entity(thing).where(getattr(thing, name) == True).tolist()  # noqa: E712
    assert not asked.done


def test_the_checks_know_every_material_and_the_closest_one_for_others():
    assert set(PHYSICS) == {material.word() for material in MATERIALS if material is not Material}
    assert all(set(each) <= OF_MATERIALS for each in PHYSICS.values())
    hard_plastic = type("HardPlasticMaterial", (PlasticMaterial,), {})
    assert physics_of(hard_plastic) is PHYSICS["plastic"] and physics_of(Material) == {}


def test_stores_from_before_lose_it_but_keep_what_a_person_added(tmp_path):
    knowledge = KnowledgeBase(describer=household())
    for name in ("Teapot", "Jug"):
        knowledge.kind_or_new(name, knowledge.kind("Item"))
    fragile = Slot(name="fragile", typical=True, confidence=0.9, yes_or_no=True, is_background=True)
    by = {"Teapot": "handwritten", "Cup": "model", "Jug": "model"}
    for name, origin in by.items():
        knowledge.learned_slots.setdefault(name, []).append(_said_by(fragile, origin))
    knowledge.learn_kind(
        Description(name="Heirloom", parent="Item", summary="Old.", origin=Origin.HANDWRITTEN, defaults={})
    )
    knowledge.learned_slots["Heirloom"] = [_said_by(fragile, "handwritten")]
    resin = {"washing_care": Default(value="some", confidence=0.6)}
    knowledge.learn_kind(
        Description(name="ResinMaterial", parent="PlasticMaterial", summary="Resin.", origin=Origin.MODEL, defaults=resin)
    )
    path = tmp_path / "knowledge.json"
    knowledge.save(path)
    again = KnowledgeBase.load(path, describer=household())
    assert not [name for name in by if "fragile" in again.slots(again.kind(name))]
    assert again.slots(again.kind("Heirloom"))["fragile"].typical is True
    assert again.slots(again.kind("ResinMaterial"))["washing_care"].typical == "some"


def _said_by(slot, origin):
    return dataclasses.replace(slot, origin=origin)
