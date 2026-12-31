"""The library has frames for general sorts of things, and none for single products, which lead to them all the same."""

import dataclasses
import json

import pytest

from kr_systems.knowledge_systems.frames import (
    ActionInput,
    Beliefs,
    Filler,
    FrameGenerator,
    Frames,
    KnowledgeBase,
    Look,
    Sighting,
    household,
    learn_library,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.knowledge.base import Origin
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description
from kr_systems.knowledge_systems.frames.knowledge.specific import GENERAL
from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Correspondence


@pytest.fixture
def knowledge():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    return knowledge


@pytest.fixture(scope="module")
def frames():
    return Frames()


def test_no_product_has_a_frame_of_its_own(knowledge):
    names = {kind.__name__ for kind in knowledge.kinds}
    assert not names & GENERAL.keys() and set(GENERAL.values()) <= names


@pytest.mark.parametrize(("product", "general"), GENERAL.items())
def test_a_product_leads_to_the_general_frame(knowledge, frames, product, general):
    assert knowledge.kind_or_new(product, Item).__name__ == general
    assert frames.frame(product) is frames.frame(general)


def test_an_annotation_for_a_product_leads_there_as_well():
    correspondence = Correspondence()
    names = {annotation.__name__: correspondence.frame_name(annotation) for annotation in correspondence.annotations}
    found = {name: names[name] for name in GENERAL if name in names}
    assert found and all(GENERAL[name] == frame for name, frame in found.items())


def test_a_camera_may_call_it_by_its_name():
    things = [Sighting(name="tuna_1", category="TunaCan")]
    beliefs = Beliefs(
        context="kitchen",
        surfaces={"table": "Table", "cupboard": "Cupboard"},
        robot_at="table",
        views={"table": Look(things=things)},
    )
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=household()))
    maker.understand("put the can into the cupboard", beliefs)
    assert "TunaCan" not in maker.knowledge.learned_kinds and "Can" in maker.knowledge.learned_kinds


@pytest.mark.parametrize(
    ("family", "members"),
    [
        ("Fruit", {"Apple", "Banana", "Orange", "Lemon", "Peach"}),
        ("Food", {"Apple", "Fruit"}),
        ("Drink", {"Coffee", "Tea", "Milk", "Water"}),
        ("Table", {"DiningTable"}),
        ("Shaker", {"SaltShaker"}),
        ("CleaningAgent", {"DishSoap", "Detergent"}),
    ],
)
def test_families_have_their_members(frames, family, members):
    assert all(frames.frame(name).is_a(family) for name in members)


def test_nothing_in_the_library_is_against_what_is_always_so(knowledge):
    for kind in knowledge.kinds:
        usual = {name: slot.typical for name, slot in knowledge.slots(kind).items() if slot.typical is not None}
        assert not contradicted(kind, usual), kind


def test_every_usual_value_is_in_its_usual_range(knowledge):
    for kind in knowledge.kinds:
        for name, slot in knowledge.slots(kind).items():
            if slot.span and isinstance(slot.typical, float | int):
                assert slot.span[0] <= slot.typical <= slot.span[1], (kind, name)


def old_file(knowledge, path):
    """As it was when there still was a frame for a can of tuna, and none for drinks."""
    knowledge.save(path)
    data = json.loads(path.read_text())
    kinds = data["learned_kinds"]
    kinds["TunaCan"] = kinds["Can"] | {"name": "TunaCan", "parent": "Can"}
    kinds["JarOfTuna"] = kinds["Can"] | {"name": "JarOfTuna", "parent": "TunaCan", "origin": "model"}
    kinds["SaltPepperShaker"] = kinds["Can"] | {"name": "SaltPepperShaker", "parent": "Vessel"}
    del kinds["Shaker"]
    kinds["Coffee"]["parent"] = "Liquid"
    kinds["Fruit"] = kinds["Can"] | {"name": "Fruit", "parent": "Item"}
    data["learned_slots"]["TunaCan"] = data["learned_slots"].get("Can", [])
    del kinds["Drink"]
    path.write_text(json.dumps(data))


def test_a_file_with_the_former_frames_still_loads(knowledge, tmp_path):
    old_file(knowledge, path := tmp_path / "known.json")
    before = KnowledgeBase.load(path, household())
    assert "TunaCan" not in before.learned_kinds and "Fruit" not in before.learned_kinds
    assert before.learned_kinds["JarOfTuna"].parent == "Can"
    assert [kind.__name__ for kind in before.kind("Coffee").lineage()][:2] == ["Coffee", "Drink"]
    assert before.kind("SaltPepperShaker").__name__ == "Shaker"
    assert before.kind("TunaCan") is before.kind("Can")
    before.save(again := tmp_path / "again.json")
    assert KnowledgeBase.load(again, household()).learned_kinds == before.learned_kinds


def test_what_was_seen_of_a_product_counts_for_the_general_frame(tmp_path):
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=household()))
    knowledge = maker.knowledge
    knowledge.kind_or_new("Can", Item)
    knowledge.learned_kinds["TunaCan"] = Description(
        name="TunaCan", parent="Can", summary="", origin=Origin.HANDWRITTEN
    )
    knowledge.told["Pantry"] = ("TunaCan",)
    knowledge.save(path := tmp_path / "known.json")
    assert KnowledgeBase.load(path, household()).told["Pantry"] == ("Can",)


def test_what_somebody_else_said_of_a_thing_stays_when_the_library_is_corrected(knowledge, tmp_path):
    before = knowledge.learned_kinds["Can"]
    knowledge.learned_kinds["Can"] = dataclasses.replace(
        before,
        defaults=before.defaults | {"weight": Default(value=9.0, confidence=0.5)},
        formerly=("Box",),
        parent="Jar",
    )
    knowledge.save(path := tmp_path / "known.json")
    after = KnowledgeBase.load(path, household()).learned_kinds["Can"]
    assert after.defaults["weight"] == before.defaults["weight"]  # that was the library itself, with a mistake
    assert (after.parent, after.formerly) == ("Jar", ("Box",))  # and that was not


def test_what_the_camera_calls_a_bottle_tells_what_is_in_it():
    things = [Sighting(name="a_1", category="MustardBottle"), Sighting(name="bowl_1", category="Bowl")]
    beliefs = Beliefs(
        context="kitchen", surfaces={"table": "Table"}, robot_at="table", views={"table": Look(things=things)}
    )
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=household()))
    shown = maker.understand(
        ActionInput(action="Pouring", roles={"source": Filler(entity="a_1"), "target": Filler(entity="bowl_1")}),
        beliefs,
    )
    assert next(c for c in shown.representation().choices if c.role == "substance").usual == ("Mustard",)


def test_a_file_from_before_the_families_gets_them(tmp_path):
    """A chair was a thing to be carried, and a wine bottle hung right under Vessel.  What was seen is kept."""
    old = KnowledgeBase(describer=household())
    old.kind_or_new("Mug", Item)
    old.kind_or_new("Toaster", Item)
    old.save(path := tmp_path / "old.json")
    saved = json.loads(path.read_text())
    kinds = saved["learned_kinds"]
    size = {"value": 450.0, "confidence": 0.6, "because": "", "others": []}
    kinds["Chair"] = kinds["Mug"] | {"name": "Chair", "parent": "Item", "defaults": {"width": size}}
    kinds["Toaster"] = kinds["Toaster"] | {"parent": "Item"}
    kinds["PaperCup"] = kinds["Mug"] | {"name": "PaperCup", "parent": "Vessel"}
    del kinds["ElectricDevice"]
    saved["learned_slots"].pop("ElectricDevice", None)
    path.write_text(json.dumps(saved))
    knowledge = KnowledgeBase.load(path, household())
    above = {name: knowledge.kind(name).__base__.__name__ for name in ("Chair", "Toaster", "PaperCup")}
    assert above == {"Chair": "Furniture", "Toaster": "ElectricDevice", "PaperCup": "Cup"}
    assert "width" not in knowledge.slots(knowledge.kind("Chair"))
    assert knowledge.slots(knowledge.kind("Toaster"))["electric"].typical is True
