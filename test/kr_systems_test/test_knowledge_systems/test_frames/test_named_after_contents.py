"""
Things that are named after what is in them, as the semantic digital twin does with milk, salt and cereal, and frames that
do not depend on what was met first.  Nothing in here is about milk only: every substance goes the same way.
"""

import json

import pytest
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    CounterTop,
    Cucumber,
    Fridge,
    KitchenIsland,
    Lid,
    Milk,
    Salt,
    Tomato,
    TrashCan,
)
from .small_worlds import world_with

from kr_systems.knowledge_systems.frames import (
    ActionInput,
    Beliefs,
    Description,
    Filler,
    FrameGenerator,
    KnowledgeBase,
    Look,
    Origin,
    Sighting,
    household,
)
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, WorldReader, household_knowledge
from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Correspondence

HOW = {"a fresh one": lambda: KnowledgeBase(describer=AnnotationDescriber(other=household())), "all of it": household_knowledge}
"""Knowledge that takes in what it meets, and that has met all of the library."""


@pytest.fixture(params=HOW)
def knowledge(request) -> KnowledgeBase:
    return HOW[request.param]()


def believed(**things: str) -> Beliefs:
    seen = Look(things=[Sighting(name=name, category=kind) for name, kind in things.items()])
    return Beliefs(context="home", room="Kitchen", surfaces={"c": "Countertop"}, robot_at="c", views={"c": seen})


def grounded(shown) -> dict[str, str]:
    assert not shown.problem
    return {f.grounding.entity: f.kind for f in shown.frames if f.grounding and f.grounding.entity}


@pytest.mark.parametrize(
    "annotation, container, words",
    [(Milk, "MilkCarton", "milk"), (Salt, "SaltShaker", "salt"), (Cereal, "Box", "cereal")],
)
def test_a_body_named_after_a_substance_is_what_that_is_kept_in(knowledge, annotation, container, words):
    size = (0.07, 0.07, 0.2)
    world = world_with(
        (CounterTop, "counter", 0, 0, (1, 1, 0.9)), (annotation, "thing", 0, 0.55, size), (Bowl, "bowl", 0.3, 0.49, (0.15, 0.15, 0.08))
    )  # fmt: skip
    beliefs, generator = WorldReader(world=world, context="home").beliefs(), FrameGenerator(knowledge=knowledge)
    assert grounded(generator.recognise(beliefs).representation())["thing"] == container
    assert grounded(generator.understand(f"pick up the {words}", beliefs).representation())["thing"] == container
    assert "thing" in grounded(generator.understand(f"pour the {words} into the bowl", beliefs).representation())
    for action, role, other in (("PickingUp", "target", {}), ("Pouring", "source", {"target": Filler(entity="bowl")})):
        given = ActionInput(action=action, roles={role: Filler(entity="thing"), **other})
        assert grounded(generator.understand(given, beliefs).representation())["thing"] == container
    assert knowledge.is_kind_of(annotation.__name__, "Substance")


def test_of_two_boxes_the_one_with_the_right_thing_in_it_is_meant(knowledge):
    beliefs = believed(a="Box", b="Sugar", c_="Cereal")
    for words, name in (("cereal", "c_"), ("sugar", "b")):
        shown = FrameGenerator(knowledge=knowledge).understand(f"pick up the {words}", beliefs).representation()
        assert name in grounded(shown) and not {"a", "b", "c_"} - {name} & set(grounded(shown))


def test_what_is_only_supposed_is_said(knowledge):
    shown = FrameGenerator(knowledge=knowledge).recognise(believed(a="Flour")).representation()
    assert "a was named Flour, so I take it for a Bag with that in it." in shown.remarks


def families(knowledge: KnowledgeBase) -> dict[str, list[str]]:
    return {kind.__name__: [general.__name__ for general in kind.lineage()] for kind in knowledge.kinds}


def test_what_was_met_first_makes_no_difference():
    fresh, whole = HOW["a fresh one"](), families(household_knowledge())
    names = ("Milk", "Salt", "Cereal", "Tomato", "Cucumber", "Fridge", "Lid")
    seen = believed(**{name.lower(): name for name in names if name != "Fridge"})
    FrameGenerator(knowledge=fresh).recognise(seen).representation()
    found = families(fresh)
    assert {n: found[n] for n in names if n in found} == {n: whole[n] for n in names if n in found}


@pytest.mark.parametrize("annotation", [CounterTop, Cucumber, Fridge, KitchenIsland, Lid, Tomato, TrashCan])
@pytest.mark.parametrize("is_met_first", [True, False])
def test_the_annotation_says_the_family_before_the_library(annotation, is_met_first):
    knowledge = HOW["a fresh one" if is_met_first else "all of it"]()
    correspondence = Correspondence()
    name = correspondence.frame_name(annotation)
    knowledge.kind_or_new(name, knowledge.kind("Item" if issubclass(annotation, IsGraspable) else "Surface"))
    general = [correspondence.frame_name(each) for each in correspondence.lineage(annotation)[1:]]
    assert general and all(knowledge.is_kind_of(name, each) for each in general if knowledge.knows(each))


def test_another_family_takes_nothing_from_what_the_library_says(knowledge):
    """A cucumber is a fruit for the annotations, and is kept in the fridge as the vegetable that it is for the library."""
    knowledge.kind_or_new("Cucumber", knowledge.kind("Item"))
    knowledge.kind_or_new("Fridge", knowledge.kind("Surface"))
    assert knowledge.slots(knowledge.kind("Cucumber"))["location"].typical == "Fridge"
    for name in ("Cucumber", "Fridge"):
        written = household().on_file(name)
        known = knowledge.slots(knowledge.kind(name))
        assert {slot: known[slot].typical for slot in written.defaults} == {
            slot: default.value for slot, default in written.defaults.items()
        }


def test_reading_it_again_changes_nothing(tmp_path):
    whole = household_knowledge()
    whole.save(tmp_path / "all.json")
    again = household_knowledge(tmp_path / "all.json")
    assert families(again) == families(whole)
    assert {n: k.parts for n, k in again.learned_kinds.items()} == {n: k.parts for n, k in whole.learned_kinds.items()}


@pytest.mark.parametrize("name", ["all.json", "all.db"])
def test_a_guess_that_was_kept_gives_way_to_the_library(tmp_path, name):
    old = HOW["a fresh one"]()
    for guessed in ("Milk", "Gizmo"):
        old.learn_kind(Description(name=guessed, parent="Fruit", summary="Looks like Apple.", origin=Origin.BORROWED))
    old.save(tmp_path / name)
    now = household_knowledge(tmp_path / name)
    assert now.is_kind_of("Milk", "Drink") and "Milk" not in now.trials
    assert now.is_kind_of("Gizmo", "Fruit") and now.is_provisional("Gizmo")  # nobody knows better
    now.save(tmp_path / "once.json")
    household_knowledge(tmp_path / "once.json").save(tmp_path / "twice.json")
    once, twice = (json.loads((tmp_path / f"{n}.json").read_text()) for n in ("once", "twice"))
    assert once["learned_kinds"] == twice["learned_kinds"]
