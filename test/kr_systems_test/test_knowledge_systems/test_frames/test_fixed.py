"""What is always true of a thing is kept apart from what is only usual, as in the top levels of Minsky's frames."""

import copy

import pytest
from krrood.entity_query_language.factories import (
    entity,
    not_,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    Default,
    Description,
    FrameGenerator,
    Frames,
    IsFixed,
    KnowledgeBase,
    KnownThing,
    Look,
    NoSuchName,
    Origin,
    Sighting,
    household,
)
from kr_systems.knowledge_systems.frames.asking.library import learn_library
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.fixed import FIXED, contradicted, fixed_facts
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.recognition import Appearance, FrameMatcher


@pytest.fixture(scope="module")
def library():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    return knowledge


@pytest.fixture
def knowledge(library):
    """A copy for each test, since most of them add to it."""
    return copy.deepcopy(library)


@pytest.fixture(scope="module")
def frames():
    return Frames()


def kitchen(sighting, context="kitchen"):
    return Beliefs(
        context=context,
        room="Kitchen",
        surfaces={"counter": "Countertop", "shelf": "Shelf"},
        robot_at="counter",
        views={"counter": Look(things=[sighting])},
    )


def looked_at(sighting, knowledge):
    """What the thing is taken for, and what is said about that."""
    generator = FrameGenerator(knowledge=knowledge)
    answer = generator.recognise(kitchen(sighting))
    mind = generator._mind
    return mind.memory.kind_of(sighting.name), " ".join(mind.report.excuses), mind, answer


# The list -----------------------------------------------------------------------------------------


def test_every_fact_in_the_list_is_about_a_slot_that_there_is(knowledge):
    for name, facts in FIXED.items():
        slots = knowledge.slots(knowledge.kind(name))
        for slot, value in facts.items():
            assert (slots[slot].typical, slots[slot].confidence, slots[slot].alternatives) == (value, 1.0, ()), name


def test_nobody_who_described_a_thing_said_otherwise(knowledge):
    """What the library says of such things and of their special cases agrees with what is always so."""
    for name, described in knowledge.learned_kinds.items():
        said = {slot: default.value for slot, default in described.defaults.items()}
        said |= {trait.name: trait.value for trait in described.traits}
        assert not contradicted(knowledge.kind(name), said), name


def test_what_has_ordinary_exceptions_is_only_usual(frames):
    assert not frames.frame("Glass").is_fixed("material")  # some are of plastic
    assert not frames.frame("Plate").is_fixed("has_handle")
    assert not frames.frame("Fridge").is_fixed("open")


def test_special_cases_inherit_it(knowledge):
    assert fixed_facts(knowledge.kind("DishTowel")) == {"material": "fabric"}
    assert fixed_facts(knowledge.kind("Mug")) == {}


# It is not overridden -------------------------------------------------------------------------------


@pytest.mark.parametrize("source", list(Source))
def test_a_default_gives_way_and_a_fact_does_not(knowledge, source):
    for number in range(20):
        for kind in ("WoodenSpoon", "RollingPin"):
            knowledge.record(
                Evidence(kind=kind, slot="material", value="plastic", source=source, individual=f"{kind}_{number}")
            )
    material = {k: knowledge.slots(knowledge.kind(k), "default")["material"] for k in ("WoodenSpoon", "RollingPin")}
    assert material["RollingPin"].typical == "plastic"
    assert (material["WoodenSpoon"].typical, material["WoodenSpoon"].confidence) == ("wood", 1.0)
    assert not knowledge.sightings("WoodenSpoon", "material")  # they were something else


def test_what_agrees_is_still_noted(knowledge):
    knowledge.record(Evidence(kind="WoodenSpoon", slot="material", value="wood"))
    assert len(knowledge.sightings("WoodenSpoon", "material")) == 1


def test_a_special_case_cannot_say_otherwise(knowledge):
    odd = Description(
        name="SteelTowel",
        parent="Towel",
        summary="A towel of steel.",
        origin=Origin.MODEL,
        defaults={"material": Default(value="steel", confidence=0.6)},
    )
    assert any("material is always fabric for a Towel" in p for p in check_kinds(knowledge, (odd,), "SteelTowel", Item))
    knowledge.learn_kind(odd)
    assert knowledge.slots(knowledge.kind("SteelTowel"))["material"].typical == "fabric"


def test_another_word_is_no_contradiction(knowledge):
    assert not contradicted(knowledge.kind("Towel"), {"material": "cotton"})
    assert not contradicted(knowledge.kind("PaperCup"), {"material": "cardboard"})
    assert contradicted(knowledge.kind("PaperCup"), {"material": "ceramic"}) == {"material": "paper"}


def test_it_is_the_same_after_saving(knowledge, tmp_path):
    knowledge.save(tmp_path / "known.json")
    again = KnowledgeBase.load(tmp_path / "known.json", household())
    assert again.slots(again.kind("PaperCup"))["material"].confidence == 1.0


# If it is seen otherwise, it is something else --------------------------------------------------------


def test_another_frame_is_tried(knowledge):
    features = {"material": "ceramic", "width": 80.0, "height": 95.0, "has_handle": True, "form": "cylinder"}
    kind, said, mind, _ = looked_at(Sighting(name="thing_1", category="PaperCup", features=features), knowledge)
    assert knowledge.is_kind_of(kind, "Cup")
    assert "thing_1 cannot be a PaperCup: its material is ceramic, and that of a PaperCup is always paper." in said
    assert "thing_1" in mind.memory.doubtful


def test_if_nothing_is_known_of_its_size_the_more_general_frame_is_taken(knowledge):
    seen = Sighting(name="thing_1", category="PaperCup", features={"material": "ceramic"})
    assert looked_at(seen, knowledge)[0] == "Cup"


def test_nothing_is_learned_from_it(knowledge):
    seen = Sighting(name="thing_1", category="WoodenSpoon", features={"material": "steel"})
    looked_at(seen, knowledge)
    assert not [e for e in knowledge.evidence if e.individual == "thing_1"]


def test_a_default_that_is_otherwise_is_only_unusual(knowledge):
    seen = Sighting(name="thing_1", category="Glass", features={"material": "plastic"})
    kind, said, *_ = looked_at(seen, knowledge)
    assert kind == "Glass" and "cannot be" not in said


def test_a_glimpse_is_not_enough(knowledge):
    seen = Sighting(
        name="thing_1", category="WoodenSpoon", features={"material": "steel"}, confidence={"material": 0.4}
    )
    kind, said, *_ = looked_at(seen, knowledge)
    assert kind == "WoodenSpoon" and "cannot be" not in said
    assert knowledge.slots(knowledge.kind("WoodenSpoon"), "kitchen")["material"].typical == "wood"


def test_an_uncertain_name_is_given_up_as_well(knowledge):
    seen = Sighting(name="thing_1", category="PaperCup", features={"material": "glass"}, confidence={"category": 0.5})
    assert looked_at(seen, knowledge)[0] == "Cup"


def test_something_without_a_name_is_never_taken_for_it(knowledge):
    """A single other difference could be excused."""
    matcher = FrameMatcher(knowledge=knowledge)
    slots = knowledge.slots(knowledge.kind("Apple"))
    apple = {slot: slots[slot].typical for slot in ("width", "height", "form")}
    as_usual = matcher.fit("Apple", Appearance(features=apple, context=None))
    square = matcher.fit("Apple", Appearance(features=apple | {"form": "box"}, context=None))
    with_handle = matcher.fit("Apple", Appearance(features=apple | {"has_handle": True}, context=None))
    assert [matcher.is_acceptable(fit) for fit in (as_usual, square, with_handle)] == [True, True, False]


# Asking -----------------------------------------------------------------------------------------------


def test_it_can_be_asked_for(frames):
    thing, vessel = variable(KnownThing, frames.stored), variable(Vessel, frames.stored)
    wooden = entity(thing).where(thing.material == "wood", IsFixed(frame=thing, slot="material"))
    assert [found.name for found in wooden.evaluate()] == ["WoodenSpoon"]
    usual = entity(thing).where(thing.material == "wood", not_(IsFixed(frame=thing, slot="material")))
    assert "RollingPin" in [found.name for found in usual.evaluate()]
    assert entity(vessel).where(vessel.is_fixed("material")).tolist() == ["PaperCup"]


def test_the_slots_say_it_themselves(frames):
    thing = variable(KnownThing, frames.stored)
    slot = variable_from(thing.slots)
    found = {(row[thing].name, row[slot].name) for row in set_of(thing, slot).where(slot.is_fixed == True).evaluate()}  # noqa: E712
    assert {("DishTowel", "material"), ("Microwave", "electric"), ("Apple", "has_handle")} <= found
    assert repr(frames.frame("WoodenSpoon").usual("material")) == "WoodenSpoon.material: always wood"


def test_it_can_be_said_in_english(frames):
    thing = variable(KnownThing, frames.stored)
    said = verbalize_expression(entity(thing).where(IsFixed(frame=thing, slot="material")))
    assert said == "Find a KnownThing such that it always has the same 'material'"


def test_a_slip_is_an_error(frames):
    with pytest.raises(NoSuchName):
        frames.frame("Cup").is_fixed("materiel")


def test_in_an_answer_it_is_not_merely_supposed(knowledge):
    answer = FrameGenerator(knowledge=knowledge).understand(
        "pick up the wooden spoon", kitchen(Sighting(name="s", category="WoodenSpoon"))
    )
    shown = Frames(knowledge).in_answer(answer.representation())
    spoon = next(each for each in shown.stored if each.is_a("WoodenSpoon"))
    assert spoon.is_fixed("material") and not spoon.is_supposed("material") and spoon.is_supposed("form")
