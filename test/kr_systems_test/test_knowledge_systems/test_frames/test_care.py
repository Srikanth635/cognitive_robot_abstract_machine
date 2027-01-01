"""How careful one is when washing something, and what is not washed at all because it is thrown away."""

import json

import pytest
from krrood.entity_query_language.factories import entity

from kr_systems.knowledge_systems.frames import FrameGenerator, Frames, KnowledgeBase, household, learn_library
from kr_systems.knowledge_systems.frames.asking.known import NoSuchName
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, NOT_KNOWN, Care
from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, Origin

SINGLE_USE = {
    "PaperCup", "Napkin", "PaperTowel", "AluminiumFoil", "TrashBag", "Can", "Carton", "MilkCarton",
    "JuiceCarton", "Disposable", "ToiletPaper",
}  # fmt: skip


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture
def knowledge():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    return knowledge


def names(query):
    return {each.name for each in query.tolist()}


def care(knowledge, name, context=None):
    return knowledge.slots(knowledge.kind(name), context)["washing_care"]


def shown(answer, thing, slot):
    return next((each for each in answer.frame(thing).slots if each.name == slot), None)


def test_care_goes_from_little_to_much():
    assert Care.LITTLE < Care.SOME < Care.MUCH and Care.MUCH >= "some" and not Care.LITTLE > "much"
    assert max(Care) is Care.MUCH


def test_glass_takes_more_care_than_steel(frames):
    glass, mug, spoon = (frames.frame(name).washing_care for name in ("WineGlass", "Mug", "Spoon"))
    assert (glass, mug, spoon) == ("much", "some", "little") and glass > mug > spoon


def test_it_is_as_sure_as_the_material(knowledge):
    slot = care(knowledge, "Glass")
    assert slot.typical is Care.MUCH and slot.confidence == pytest.approx(0.93 * 0.85, abs=0.01)
    assert dict(slot.alternatives) == {Care.LITTLE: pytest.approx(0.05 * 0.6, abs=0.01)}
    assert "its material, glass" in knowledge.reasoned_slots(knowledge.kind("Glass"))["washing_care"].reasons[-1]


def test_a_new_thing_needs_no_entry(knowledge):
    said = {"material": Default(value="glass", confidence=0.9)}
    knowledge.learn_kind(
        Description(name="Decanter", parent="Vessel", summary="For wine.", origin=Origin.HANDWRITTEN, defaults=said)
    )
    assert care(knowledge, "Decanter").typical is Care.MUCH


def test_what_is_said_of_the_thing_itself_counts_more(knowledge):
    assert care(knowledge, "Ladle").typical is Care.LITTLE  # both are made of steel
    assert care(knowledge, "CuttingKnife").typical is Care.MUCH
    assert knowledge.if_made_of(knowledge.kind("CuttingKnife"), "plastic") == {}


def test_what_is_seen_of_the_material_of_one_thing(knowledge):
    answer = FrameGenerator(knowledge=knowledge).understand("wash the plastic bowl").representation()
    slot = shown(answer, "Bowl (plastic)", "washing_care")
    assert (slot.value, slot.status) == ("little", "inferred") and care(knowledge, "Bowl").typical is Care.SOME


def test_the_answer_says_it_for_washing(knowledge):
    answer = FrameGenerator(knowledge=knowledge).understand("wash the wine glass").representation()
    slot = shown(answer, "WineGlass", "washing_care")
    assert slot.value == "much" and slot.status == "default" and "Washing" in slot.use


def test_single_use_things_are_not_meant_to_be_washed(frames):
    thing = frames.things()
    assert names(entity(thing).where(thing.single_use == True)) == SINGLE_USE  # noqa: E712
    assert not SINGLE_USE & names(entity(thing).where(thing.has_slot("washed")))
    cup = frames.frame("PaperCup")
    assert cup.is_a("Vessel") and cup.washing_care is DOES_NOT_APPLY and cup.usual("washed") is DOES_NOT_APPLY
    action = frames.actions()
    assert not names(entity(action).where(action.causes("washed", of="PaperCup")))
    assert "Washing" in names(entity(action).where(action.causes("washed", of="Mug")))


def test_nobody_is_refused_who_washes_a_paper_cup(knowledge):
    answer = FrameGenerator(knowledge=knowledge).understand("wash the paper cup").representation()
    assert answer.problem is None and "PaperCup.washed" in str(answer.frame("Washing").changes)
    slot = shown(answer, "PaperCup", "single_use")
    assert slot.value is True and "Washing" in slot.use and shown(answer, "PaperCup", "washing_care") is None
    assert "HasWashedState" not in knowledge.applicable_states(knowledge.kind("PaperCup"))


def test_queries(frames):
    thing = frames.things()
    found = names(entity(thing).where(thing.is_a("Vessel"), thing.washing_care != None, thing.washing_care > "some"))
    assert {"Glass", "WineGlass", "Vase"} <= found and not {"Mug", "Pot", "PaperCup"} & found
    assert frames.frame("Apple").washing_care is NOT_KNOWN
    with pytest.raises(NoSuchName, match="gentle"):
        entity(thing).where(thing.washing_care == "gentle").tolist()
    with pytest.raises(NoSuchName, match="gentle"):
        entity(thing).where(thing.washing_care != None, thing.washing_care > "gentle").tolist()


@pytest.mark.parametrize("ending", ["json", "db"])
def test_it_is_kept(knowledge, tmp_path, ending):
    knowledge.save(path := tmp_path / f"known.{ending}")
    again = KnowledgeBase.load(path, household())
    for name in ("CuttingKnife", "WineGlass"):
        assert care(again, name) == care(knowledge, name)
    assert "HasWashedState" not in again.applicable_states(again.kind("PaperCup"))


def test_a_file_from_before_is_brought_up_to_date(knowledge, tmp_path):
    knowledge.save(path := tmp_path / "known.json")
    data = json.loads(path.read_text())
    for kind in data["learned_kinds"].values():
        kind["defaults"].pop("washing_care", None)
        kind["traits"] = [trait for trait in kind["traits"] if trait["name"] != "single_use"]
    for name, slots in data["learned_slots"].items():
        data["learned_slots"][name] = [slot for slot in slots if slot["name"] != "single_use"]
    path.write_text(json.dumps(data))
    before = KnowledgeBase.load(path, household())
    for kind in knowledge.kinds:
        assert before.applicable_states(before.kind(kind.__name__)) == knowledge.applicable_states(kind), kind
        assert before.slots(before.kind(kind.__name__)).get("washing_care") == knowledge.slots(kind).get("washing_care")
