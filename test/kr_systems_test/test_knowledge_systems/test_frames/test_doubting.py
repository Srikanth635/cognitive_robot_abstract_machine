"""What a person should look at: facts that are unlike what is known of similar things."""

import pytest
from krrood.entity_query_language.factories import entity
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.frames import (
    Default,
    Description,
    Frames,
    IsDoubtful,
    KnowledgeBase,
    NoSuchName,
    Origin,
    household,
)
from kr_systems.knowledge_systems.frames.asking.library import learn_library
from kr_systems.knowledge_systems.frames.commandline import doubts_about
from kr_systems.knowledge_systems.frames.frame_classes.entities import Vessel
from kr_systems.knowledge_systems.frames.knowledge.comparing import Peers
from kr_systems.knowledge_systems.frames.knowledge.doubting import Doubts, report
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.queries import find
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust
from kr_systems.knowledge_systems.frames.knowledge.uses import Use


def goblet(**values) -> Description:
    defaults = {name: Default(value=value, confidence=0.9) for name, value in values.items()}
    return Description(name="Goblet", parent="Glass", summary="", origin=Origin.MODEL, defaults=defaults)


def doubted(knowledge, name="Goblet"):
    return {doubt.slot: doubt for doubt in Doubts(knowledge).of(knowledge.kind(name))}


@pytest.fixture
def knowledge():
    known = KnowledgeBase(describer=household())
    known.learn_kind(goblet(weight=9.0, width=75.0, has_handle=True))
    return known


@pytest.fixture(scope="module")
def frames():
    return Frames()


def test_what_is_not_used_and_what_is_only_a_little_odd_are_told_apart(knowledge):
    found = doubted(knowledge)
    assert not found["weight"].is_used and "cannot be 9 kg for something of this size" in found["weight"].why
    assert knowledge.slots(knowledge.kind("Goblet"))["weight"].typical == 0.3
    assert found["has_handle"].is_used and found["has_handle"].is_slight
    assert knowledge.slots(knowledge.kind("Goblet"))["has_handle"].typical is True
    assert knowledge.trust(knowledge.kind("Goblet"), "has_handle") is Trust.PLAUSIBLE
    assert "width" not in found


def test_what_a_person_said_is_not_doubted_any_more(knowledge):
    seen = Evidence(kind="Goblet", slot="has_handle", value=True, source=Source.PERSON, context="kitchen")
    knowledge.record(seen)
    assert "has_handle" not in doubted(knowledge) and "weight" in doubted(knowledge)


def test_one_false_fact_does_not_speak_for_the_next(knowledge):
    says = Peers(knowledge).get("Goblet").says
    assert "weight" not in says and "has_handle" not in says and says["height"].value == 120.0  # as for any glass


def test_the_library_is_compared_with_itself():
    knowledge = KnowledgeBase(describer=household())
    learn_library(knowledge)
    found = Doubts(knowledge).all()
    assert [doubt.rank for doubt in found] == sorted(doubt.rank for doubt in found)
    assert 20 < len(found) < 120
    assert ("Banana", "length") in {(doubt.frame, doubt.slot) for doubt in found}
    assert not any(doubt.frame in ("Item", "Substance") for doubt in found)


def test_an_unusual_use_is_kept_and_listed():
    knowledge = KnowledgeBase(describer=household())
    knowledge.kind_or_new("Mug", Vessel)
    knowledge.action_or_new("Frying")
    knowledge.learn_uses("Mug", [Use(thing="Mug", action="Frying", role="container", confidence=0.4, origin="model-1")])
    doubt = doubted(knowledge, "Mug")["used as the container of Frying"]
    assert doubt.why == "that is usually Pan or Pot" and doubt.by == "model-1"


def test_the_list_puts_together_what_belongs_together(knowledge):
    text = report(Doubts(knowledge).of(knowledge.kind("Goblet")))
    assert text.startswith("Said by a model, but odd and not used:\n  Goblet: weight 9 kg. Weight cannot be 9 kg")
    assert report([]) == "Nothing is doubtful."


def test_the_command_line_shows_the_list_and_learns_nothing_by_it(knowledge):
    before = knowledge.version, len(knowledge.kinds)
    assert "Banana: length 190 mm" in doubts_about(knowledge, None)
    assert "Goblet: weight" in doubts_about(knowledge, "Goblet")
    assert doubts_about(knowledge, "Zork") == "There is no thing Zork."
    assert (knowledge.version, len(knowledge.kinds)) == before
    assert {"Goblet.weight", "Goblet.has_handle"} <= set(find(knowledge, "facts that are doubtful"))


def test_a_query_finds_them_like_every_other_predicate(frames):
    thing = frames.things()
    long, short = IsDoubtful(frame=thing, slot="length"), thing.is_doubtful("length")
    query = entity(thing).where(long)
    found = [str(each) for each in query.tolist()]
    assert "Banana" in found and "Mug" not in found
    assert found == [str(each) for each in entity(thing).where(short).tolist()]
    assert "doubtful 'length'" in verbalize_expression(query)
    length = next(slot for slot in frames.frame("Banana").slots if slot.name == "length")
    assert "relatives" in length.doubt
    assert next(slot for slot in frames.frame("Banana").slots if slot.name == "weight").doubt is None
    with pytest.raises(NoSuchName):
        frames.frame("Banana").is_doubtful("lenght")


def test_what_was_corrected_goes_together(frames):
    """Things that were on the list with a form or a place that was wrong."""
    for name in ("Broom", "Mop", "Potato", "BreadRoll", "Teapot"):
        assert not frames.frame(name).is_doubtful("form"), name
    assert [str(frames.frame(name).form) for name in ("Avocado", "Potato", "BreadRoll", "Teapot")] == ["oval"] * 4
    assert frames.frame("Broom").length == 1300 and frames.frame("Broom").height == 50
    assert str(frames.frame("BakingTray").location) == "Cupboard" and frames.frame("BakingTray").could_go_in("Oven")
