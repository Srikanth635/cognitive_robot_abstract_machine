"""What a language model once added to the library: it is marked, it fills gaps only, and it can be taken out again."""

import json

import pytest

from kr_systems.knowledge_systems.frames import InOrder, KnowledgeBase, Library, Lookalike, Origin, Supplement, household
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Substance, Vessel
from kr_systems.knowledge_systems.frames.knowledge.topics import Topic
from kr_systems.knowledge_systems.frames.writing.library import HERE
from kr_systems.knowledge_systems.frames.writing.short_questions import PlacesContract, PlacesQuestion, VesselsContract, VesselsQuestion

CORE = ("DiningTable", "Shelf", "Sink", "CutleryTray", "Nightstand", "RecyclingBin")
WRITTEN = json.loads((HERE / "model_things.json").read_text())


@pytest.fixture
def knowledge() -> KnowledgeBase:
    return KnowledgeBase(describer=household())


def bound(name: str) -> type:
    parents = {kind["name"]: kind["parent"] for kind in WRITTEN["kinds"]}
    while name in parents:
        name = parents[name]
    library = Library()
    while (above := library.parent_of(name)) is not None:
        name = above
    return Substance if name in ("Liquid", "Substance") else Item


@pytest.mark.parametrize("name", [kind["name"] for kind in WRITTEN["kinds"]])
def test_every_kind_is_usable_and_marked_as_the_word_of_a_model(knowledge, name):
    kind = knowledge.kind_or_new(name, bound(name))
    assert knowledge.origin(kind) is Origin.MODEL
    claims = knowledge.claims.get(name, [])
    assert {claim.by for claim in claims} <= {WRITTEN["by"]}
    assert not knowledge.conflicts


def test_it_describes_nothing_that_a_person_described():
    assert not {kind["name"] for kind in WRITTEN["kinds"]} & set(Library().kind_names)


def test_it_fills_a_gap_in_a_frame_that_a_person_wrote(tmp_path):
    said = {"width": {"value": 25.0, "confidence": 0.6}, "material": {"value": "wood", "confidence": 0.9}}
    path = tmp_path / "said.json"
    path.write_text(json.dumps(WRITTEN | {"defaults": {"Cutlery": said}}))
    knowledge = KnowledgeBase(describer=InOrder(describers=(Library(), Supplement(path=path), Lookalike())))
    before = knowledge.slots(knowledge.kind("Cutlery"))
    assert before["width"].typical is None
    assert knowledge.fill("Cutlery", Topic.BUILD)
    after = knowledge.slots(knowledge.kind("Cutlery"))
    assert (after["width"].typical, after["width"].origin) == (25.0, "model")
    assert after["material"].typical == "steel"  # that was said already
    assert all(after[name] == slot for name, slot in before.items() if name != "width")


def test_without_the_file_nothing_of_it_is_left(tmp_path):
    alone = Supplement(path=tmp_path / "missing.json")
    knowledge = KnowledgeBase(describer=InOrder(describers=(Library(), alone, Lookalike())))
    assert not list(alone.kind_names)
    assert not knowledge.fill("Knife", Topic.BUILD)
    assert knowledge.origin(knowledge.kind_or_new("Mustard", Substance)) is not Origin.MODEL


@pytest.mark.parametrize("name", WRITTEN["other_places"])
def test_second_best_places_are_places_and_not_the_usual_ones(knowledge, name):
    places = knowledge.adviser.other_places(knowledge.kind_or_new(name, Item).__name__, ("Shelf",))
    assert "Shelf" not in dict(places) and all(0 < sure <= 1 for _, sure in places)
    assert {place for place, _ in WRITTEN["other_places"][name]} <= {
        *Library().kind_names,
        "Countertop",
        "Table",
        *CORE,
    }


def test_a_model_is_asked_for_second_best_places_with_the_usual_ones_ruled_out(knowledge):
    question = PlacesQuestion(knowledge=knowledge, name="Mug", usual=("Shelf",))
    contract = PlacesContract()
    places = contract.schema(question)["properties"]["places"]["items"]["properties"]["place"]["enum"]
    assert "Shelf" not in places and "Floor" not in places and "Countertop" in places
    assert "if they have no Shelf" in contract.request(question)
    twice = contract.read(question, {"places": [{"place": "Countertop", "confidence": 0.5}] * 2})
    assert contract.check(question, twice) == ["Countertop is named twice."]


def test_every_kind_is_usable_after_all_the_others():
    """What is known already must not change what somebody's description can be used for."""
    knowledge = KnowledgeBase(describer=household())
    for name in reversed([kind["name"] for kind in WRITTEN["kinds"]]):
        knowledge.kind_or_new(name, bound(name))


@pytest.mark.parametrize("name", WRITTEN["other_vessels"])
def test_second_best_vessels_are_vessels_and_not_the_usual_one(knowledge, name):
    substance = knowledge.kind_or_new(name, Substance).__name__
    first, *others = WRITTEN["other_vessels"][name]
    assert dict(knowledge.adviser.other_vessels(substance, (first[0],))) == dict(map(tuple, others))
    for vessel, sure in WRITTEN["other_vessels"][name]:
        assert issubclass(knowledge.kind_or_new(vessel, Vessel), Vessel) and 0 < sure <= 1


def test_a_model_is_asked_for_second_best_vessels_with_the_usual_one_ruled_out(knowledge):
    for name in ("Jug", "Carafe"):
        knowledge.kind_or_new(name, Vessel)
    question = VesselsQuestion(
        knowledge=knowledge, name=knowledge.kind_or_new("Tea", Substance).__name__, usual=("Jug",)
    )
    contract = VesselsContract()
    vessels = contract.schema(question)["properties"]["vessels"]["items"]["properties"]["vessel"]["enum"]
    assert "Jug" not in vessels and "Vessel" not in vessels and "Carafe" in vessels
    assert "if they have no Jug" in contract.request(question)
    five = contract.read(question, {"vessels": [{"vessel": "Carafe", "confidence": 0.5}] * 5})
    assert contract.check(question, five) == ["Carafe is named twice.", "Name at most four vessels."]
