"""Things that are not known to be of the kind that is asked for, but whose name says so."""

import pytest

from kr_systems.knowledge_systems.frames import Beliefs, ExampleDescriber, FrameGenerator, KnowledgeBase
from kr_systems.knowledge_systems.frames.frame_classes.naming import is_a_sort_of
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Description, Origin


@pytest.mark.parametrize(
    "name, general, is_one",
    [
        ("MilkCarton", "Carton", True),
        ("PlasticMilkCarton", "MilkCarton", True),
        ("CartonOpener", "Carton", False),
        ("Carton", "Carton", False),
        ("Carton", "MilkCarton", False),
        ("Teacup", "Cup", False),  # one word, of which nobody knows the parts
    ],
)
def test_the_last_word_says_what_it_is(name, general, is_one):
    assert is_a_sort_of(name, general) is is_one


def shown(text, things, *kinds):
    """The picture for an instruction, with what is where."""
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    for name, parent in kinds:
        knowledge.learn_kind(Description(name=name, parent=parent, summary="From a model.", origin=Origin.MODEL))
    views = {}
    for name, place in things.items():
        views.setdefault(place, {"things": []})["things"].append({"name": name.lower(), "category": name})
    surfaces = {place: place for place in ("Countertop", "Shelf", "DiningTable")}
    beliefs = {"context": "names", "surfaces": surfaces, "robot_at": "Countertop", "views": views}
    return FrameGenerator(knowledge=knowledge).understand(text, Beliefs.from_data(beliefs)).representation()


@pytest.mark.parametrize("kinds", [(), [("Carton", "Vessel")]])
def test_the_carton_is_the_milk_carton(kinds):
    """A real model said that milk is poured from a carton, and there was a milk carton."""
    picture = shown("pour the milk from the carton into the bowl", {"MilkCarton": "Shelf", "Bowl": "Shelf"}, *kinds)
    source = picture.frame("Pouring").slot("source").frame
    assert picture.frame(source).grounding.entity == "milkcarton"


@pytest.mark.parametrize("kind, word", [("JamJar", "jar"), ("BreadBasket", "basket")])
def test_it_holds_for_other_things(kind, word):
    picture = shown(f"bring the {word} to the table", {kind: "Shelf"})
    assert picture.frame(picture.frame("Placing").slot("target").frame).grounding.entity == kind.lower()


def test_one_that_is_known_to_be_one_comes_first():
    """Even if the other one is in front of the robot."""
    picture = shown("bring the cup to the table", {"PaperCup": "Countertop", "Cup": "Shelf"})
    assert picture.frame(picture.frame("Placing").slot("target").frame).grounding.entity == "cup"


def test_a_name_does_not_join_two_families():
    """If a model calls a crate cutlery, a milk crate is not one of those."""
    picture = shown(
        "bring the crate to the table", {"MilkCrate": "Shelf"}, ("Crate", "Cutlery"), ("MilkCrate", "Vessel")
    )
    assert picture.frame(picture.frame("Placing").slot("target").frame).grounding.entity is None
