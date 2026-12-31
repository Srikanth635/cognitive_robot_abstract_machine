"""States only where they make sense: which apply to a thing, and what happens if nobody expected it."""

import json

import pytest
from krrood.entity_query_language.factories import entity, set_of

from kr_systems.knowledge_systems.frames import FrameGenerator, Frames, KnowledgeBase, household, learn_library
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import (
    APPLICABLE_STATES,
    NEEDED_FOR,
    HasOpenState,
    HasPeeledState,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Apple, Cup
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, NOT_KNOWN, NotKnown
from kr_systems.knowledge_systems.frames.knowledge.store import FORMERLY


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


def test_an_applicable_state_is_a_class_that_is_added_to_a_thing(knowledge):
    assert issubclass(Apple, HasPeeledState) and not issubclass(Cup, HasPeeledState)
    assert issubclass(knowledge.kind("Fridge"), HasOpenState) and issubclass(knowledge.kind("WineBottle"), HasOpenState)
    assert [kind.__name__ for kind in Apple.lineage()] == ["Apple", "Fruit", "Food", "Item", "Entity"]  # it is no family


def test_only_such_things_have_the_state(knowledge):
    mug, apple = (knowledge.slots(knowledge.kind(name)) for name in ("Mug", "Apple"))
    assert "peeled" in apple and not {"peeled", "cooked", "open", "folded", "switched_on"} & set(mug)
    assert {"held", "hot", "wet", "covered", "washed", "empty"} <= set(mug)


def test_most_slots_are_no_longer_empty(frames):
    slots = [slot for each in frames.stored if each.sort == "thing" for slot in each.slots]
    assert len(slots) < 4500 and sum(slot.typical is not None for slot in slots) > 2200


def test_everything_that_an_action_changes_can_happen_to_something(frames):
    for state, name in NEEDED_FOR.items():
        assert any(state in {claim.state.slot for claim in each.results} for each in frames.stored), state
        assert any(each.has_slot(state) for each in frames.stored), name


def test_what_can_be_opened(frames):
    thing, action = frames.things(), frames.actions()
    found = names(entity(thing).where(thing.has_slot("open")))
    assert {"Fridge", "Jar", "WineBottle", "Book"} <= found and not {"Mug", "Plate", "Apple"} & found
    apple = frames.frame("Apple")
    assert apple.has_slot("peeled") and apple.has_slot("cut") and not apple.has_slot("open")
    assert names(entity(action).where(action.causes("peeled", of="Apple"))) == {"Peeling"}
    assert not names(entity(action).where(action.causes("peeled", of="Mug")))
    pairs = set_of(action, thing).where(thing.is_a("Oven"), action.causes("switched_on", of=thing)).tolist()
    assert "SwitchingOnAppliance" in {pair[action].name for pair in pairs}


def test_what_makes_no_sense_is_something_else_than_what_nobody_knows(frames):
    mug, apple = frames.frame("Mug"), frames.frame("Apple")
    assert mug.usual("peeled") is DOES_NOT_APPLY and repr(mug.peeled) == "does not apply"
    assert apple.peeled is NOT_KNOWN and isinstance(DOES_NOT_APPLY, NotKnown) and not mug.peeled == False  # noqa: E712


def test_nobody_is_refused_who_does_it_all_the_same(knowledge):
    answer = FrameGenerator(knowledge=knowledge).understand("cut the cup").representation()
    assert answer.problem is None and "Cup.cut" in str(answer.frame("Cutting").changes)
    assert "HasCutState" not in knowledge.applicable_states(knowledge.kind("Cup"))


def test_what_turns_out_to_be_possible_is_remembered(knowledge, tmp_path):
    knowledge.learn_applicable_state("open", "Basket")
    assert "open" in knowledge.slots(knowledge.kind("Basket")) and "open" not in knowledge.slots(knowledge.kind("Mug"))
    knowledge.learn_applicable_state("open", "Basket")
    assert knowledge.learned_applicable_states == {"Basket": ("HasOpenState",)}
    knowledge.save(tmp_path / "known.json")
    again = KnowledgeBase.load(tmp_path / "known.json", household())
    assert again.applicable_states(again.kind("Basket")) == knowledge.applicable_states(knowledge.kind("Basket"))


def test_a_file_from_before_gets_the_applicable_states_of_the_library(knowledge, tmp_path):
    knowledge.save(path := tmp_path / "known.json")
    data = json.loads(path.read_text())
    data["format"] = 4
    del data["learned_applicable_states"]
    for kind in data["learned_kinds"].values():
        del kind["applicable_states"]
    path.write_text(json.dumps(data))
    before = KnowledgeBase.load(path, household())
    for kind in knowledge.kinds:
        same = before.kind(kind.__name__)
        assert before.applicable_states(same) == knowledge.applicable_states(kind)
        assert before.slots(same).keys() == knowledge.slots(kind).keys()


def test_names_of_applicable_states_are_no_names_of_things(knowledge):
    assert not set(APPLICABLE_STATES) & {kind.__name__ for kind in (*knowledge.kinds, *ENTITIES)}


def test_every_class_is_called_like_its_state():
    for name, applicable in APPLICABLE_STATES.items():
        (state,) = applicable.states
        assert name == f"Has{state.title().replace('_', '')}State"


def test_a_file_with_the_former_names_still_loads(knowledge, tmp_path):
    knowledge.learn_applicable_state("open", "Basket")
    knowledge.save(path := tmp_path / "known.json")
    text = path.read_text()
    for before, now in FORMERLY.items():
        text = text.replace(f'"{now}"', f'"{before}"')
    data = json.loads(
        text.replace('"learned_applicable_states"', '"learned_abilities"').replace('"applicable_states"', '"abilities"')
    )
    assert (
        data["learned_abilities"] == {"Basket": ["Openable"]}
        and data["learned_kinds"]["Can"]["abilities"][0] == "Openable"
    )
    path.write_text(json.dumps(data | {"format": 5}))
    before = KnowledgeBase.load(path, household())
    assert before.learned_kinds == knowledge.learned_kinds
    assert before.learned_applicable_states == {"Basket": ("HasOpenState",)}
    newer = {"HasWornState", "HasLitState", "HasLockedState"}
    assert set(FORMERLY.values()) == set(APPLICABLE_STATES) - newer
