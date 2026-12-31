"""Working out what things are, changing one's mind, excuses, stand-ins, and tables nobody described."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import ExampleDescriber, KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Position, SetTable
from kr_systems.knowledge_systems.frames.knowledge.checks import check_scenario
from kr_systems.knowledge_systems.frames.knowledge.matching import Difference, Link
from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher

ROOM = {"Countertop": 10, "DiningTable": 20, "Shelf": 12, "Sink": 5}
CUP = {"width": 82.0, "height": 95.0, "has_handle": True}
JAM_JAR = {"width": 68.0, "height": 90.0, "has_handle": False}


@pytest.fixture
def knowledge():
    return KnowledgeBase(describer=ExampleDescriber())


@pytest.fixture
def matcher(knowledge):
    return FrameMatcher(knowledge=knowledge)


def mind_of(agent):
    return agent.generator._mind


def on_table(world):
    return {t.spot: t.category for t in world.at("DiningTable")}


# Matching ----------------------------------------------------------------------------


def test_what_is_usual_at_a_place_is_tried_first(matcher):
    assert matcher.recognise(CUP, "Countertop", "test").tried[0] in ("Jug", "Apple")
    shelf = matcher.recognise({"width": 245.0, "height": 25.0, "has_handle": False}, "Shelf", "test")
    assert shelf.kind == "Plate" and shelf.tried[0] in ("Bowl", "Plate")


def test_a_difference_leads_to_the_next_frame_and_is_remembered(knowledge, matcher):
    glass = {"width": 70.0, "height": 120.0, "has_handle": False}
    first = matcher.recognise(glass, "Shelf", "test")
    assert first.kind == "Glass" and first.link.instead == "Glass" and first.link.differences
    knowledge.learn_similarity(first.link)
    second = matcher.recognise(glass, "Shelf", "test")
    assert second.tried == (first.tried[0], "Glass") and len(second.tried) <= len(first.tried)


def test_a_single_difference_is_excused(matcher):
    found = matcher.recognise(CUP | {"form": "cylinder", "material": "ceramic", "has_handle": False}, None, "test")
    assert found.kind == "Cup" and found.excuse == "Cup, but without a handle" and not found.is_certain


def test_nothing_is_forced_to_fit(matcher):
    found = matcher.recognise({"width": 400.0, "height": 300.0, "has_handle": False}, "Shelf", "test")
    assert found.kind == "Item" and not found.is_certain and len(found.tried) >= 8


def test_similarities_read_as_minsky_wrote_them():
    link = Link(kind="Chair", differences=(Difference(slot="width", direction="more"),), instead="Bench")
    assert str(link) == "not a Chair but unusually wide: try Bench"


def test_a_shortcut_is_kept_once_and_the_latest_is_first(knowledge):
    def link(to):
        return Link(kind="Cup", differences=(Difference(slot="has_handle", direction="no"),), instead=to)

    assert knowledge.learn_similarity(link("Glass")) and knowledge.learn_similarity(link("JamJar"))
    assert not knowledge.learn_similarity(link("Glass"))
    assert [known.instead for known in knowledge.similarities] == ["Glass", "JamJar"]


# Standing in for each other ----------------------------------------------------------


def breakfast_things(*without, place="Countertop"):
    names = ("Plate", "Knife", "Spoon", "Cup", "MilkCarton", "BreadBasket", "JamJar")
    return {name: place for name in names if name not in without}


def test_substitutes_share_a_purpose(knowledge):
    assert knowledge.substitutes("Cup") == ["Glass"] and knowledge.substitutes("Plate") == ["Bowl"]
    assert knowledge.substitutes("Apple") == []


# Tables nobody wrote a class for -----------------------------------------------------


def test_an_unknown_table_is_refused():
    with pytest.raises(UnknownActionError, match="SetTable for dinner. I know it for: breakfast"):
        KnowledgeBase(describer=Lookalike()).scenario(SetTable, "dinner")


def test_without_an_occasion_the_written_table_is_meant(knowledge):
    knowledge.scenario(SetTable, "dinner")
    assert knowledge.scenario(SetTable, None).__name__ == "BreakfastTable"


@pytest.mark.parametrize(
    "changes, complaint",
    [
        ({"occasion": "lunch"}, "must be dinner"),
        ({"setting": ()}, "between 1 and 10"),
        ({"setting": (Position(where="left", kind="Fork"), Position(where="left", kind="Spoon"))}, "Only one thing"),
        ({"shared": ("Sink",)}, "Sink is nothing"),
        ({"shared": ("bread basket",)}, "not a CamelCase name"),
    ],
)
def test_bad_tables_are_explained(knowledge, changes, complaint):
    dinner = ExampleDescriber()._scenarios["dinner"]
    assert check_scenario(knowledge, dinner, "dinner") == []
    assert complaint in " ".join(check_scenario(knowledge, dataclasses.replace(dinner, **changes), "dinner"))


@pytest.mark.parametrize("kind", ["Cup", "Glass", "Bowl", "Plate", "Jug", "Apple", "Knife", "Spoon"])
def test_what_is_typical_of_a_kind_is_recognised_as_one(knowledge, matcher, kind):
    slots = knowledge.slots(knowledge.kind(kind))
    features = {name: slots[name].typical for name in ("width", "height", "has_handle")}
    found = matcher.recognise(features, None, "test")
    assert found.kind == kind and found.is_certain


def test_a_tables_frame_is_there_after_loading(knowledge, tmp_path):
    knowledge.scenario(SetTable, "dinner")
    knowledge.kind_or_new("Fork", Item)
    knowledge.save(tmp_path / "learned.json")
    loaded = KnowledgeBase.load(tmp_path / "learned.json", Lookalike())
    assert loaded.learned_scenarios == knowledge.learned_scenarios
    assert loaded.scenario(SetTable, "dinner").shared == ("Jug", "BreadBasket")
    assert loaded.substitutes("Fork") == [] and loaded.kind("Fork").serves == ("picking up food",)
