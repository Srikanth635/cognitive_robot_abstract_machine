"""Frames in KRROOD's entity query language, alone and together with the semantic digital twin."""

import pytest
from krrood.entity_query_language.factories import (
    contains,
    entity,
    not_,
    set_of,
    variable,
    variable_from,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Mug,
    Table,
)
from .small_worlds import world_with

from kr_systems.knowledge_systems.frames import (
    FrameGenerator,
    FrameNode,
    KnowledgeBase,
    LanguageModel,
    ModelDescriber,
    household,
)
from kr_systems.knowledge_systems.frames.digital_twin import (
    AnnotationDescriber,
    KnownFrame,
    KnownSlot,
    Match,
    WorldReader,
    known_frames,
    known_slots,
    learn_library,
    matches,
    typical_of,
)


@pytest.fixture(scope="module")
def knowledge():
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household()))
    learn_library(knowledge)
    return knowledge


@pytest.fixture(scope="module")
def reader():
    return WorldReader(
        world=world_with(
            (Table, "table_1", 0.0, 0.70, (1.2, 0.8, 0.04)),
            (Table, "table_2", 4.0, 0.70, (1.2, 0.8, 0.04)),
            (Mug, "mug_1", 0.0, 0.77, (0.09, 0.09, 0.1)),
            (Mug, "mug_2", 4.0, 0.77, (0.09, 0.09, 0.1)),
            (Bowl, "bowl_1", 4.3, 0.75, (0.16, 0.16, 0.06)),
        ),
        context="flat",
    )


@pytest.fixture(scope="module")
def answer(knowledge, reader):
    text = "put the mug from table 2 next to the bowl"
    return FrameGenerator(knowledge=knowledge).understand(text, reader.beliefs()).representation()


# One answer ------------------------------------------------------------------------------


def test_what_an_answer_only_supposes(answer):
    frame = variable(FrameNode, answer.frames)
    slot = variable_from(frame.slots)
    found = set_of(frame, slot).where(frame.id == "Mug", slot.status == "default", slot.confidence < 0.6)
    assert "weight" in {row[slot].name for row in found.evaluate()}


def test_what_does_not_hold_yet_and_what_brings_it_about(answer):
    frame = variable(FrameNode, answer.frames)
    expected = variable_from(frame.expectations)
    found = entity(expected.repair).where(frame.kind == "PlacingBeside", expected.verdict == "violated")
    assert "PickingUp" in set(found.evaluate())


# An answer and the world -------------------------------------------------------------------


def test_from_a_frame_to_the_annotation_that_it_is_about(answer, reader):
    match = variable(Match, matches(answer, reader))
    (mug,) = entity(match.annotation).where(match.frame.kind == "Mug").evaluate()
    assert isinstance(mug, Mug) and mug.name.name == "mug_2"


def test_what_a_frame_supposes_of_one_thing_in_the_world(answer, reader):
    match = variable(Match, matches(answer, reader))
    slot = variable_from(match.frame.slots)
    found = set_of(match, slot).where(match.annotation.name.name == "mug_2", slot.name == "weight")
    (row,) = found.evaluate()
    assert row[slot].value and row[slot].status == "default"


def test_which_things_in_the_world_are_usually_ceramic(knowledge, reader):
    match = variable(Match, typical_of(reader, knowledge))
    slot = variable_from(match.frame.slots)
    found = entity(match.annotation).where(slot.name == "material", slot.typical == "ceramic")
    assert {thing.name.name for thing in found.evaluate()} == {"mug_1", "mug_2", "bowl_1"}


# What is stored ----------------------------------------------------------------------------


def test_every_sort_of_frame_can_be_asked_for(knowledge):
    frame = variable(KnownFrame, known_frames(knowledge))
    assert {f.sort for f in entity(frame).evaluate()} == {
        "thing", "action", "event", "room", "situation", "story", "end state", "movement",
    }  # fmt: skip


def test_light_things_that_are_vessels(knowledge):
    slot = variable(KnownSlot, known_slots(knowledge))
    found = entity(slot.frame.name).where(
        slot.name == "weight",
        slot.typical != None,
        slot.typical < 0.4,
        contains(slot.frame.lineage, "Vessel"),  # noqa: E711
    )
    names = set(found.evaluate())
    assert "PaperCup" in names and not names & {"Pot", "Spoon"}


def test_which_actions_usually_take_a_certain_tool(knowledge):
    slot = variable(KnownSlot, known_slots(knowledge))
    found = set(entity(slot.frame.name).where(slot.name == "tool", slot.typical == "Sponge").evaluate())
    assert {"Wiping", "Washing"} <= found


def test_what_the_world_has_and_no_frame_was_made_for(knowledge, reader):
    known = {frame.name for frame in known_frames(knowledge)}
    annotation = variable_from(reader.things())
    names = {thing: reader.kind_of_thing(thing) for thing in entity(annotation).evaluate()}
    assert set(names.values()) <= known


class Nobody(LanguageModel):
    name = "nobody"

    def answer(self, prompt, schema):
        raise AssertionError("nobody should be asked")


def test_the_library_is_taken_in_without_asking_a_model():
    describer = household(ModelDescriber(model=Nobody()))
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=describer))
    learn_library(knowledge)
    names = {frame.name for frame in known_frames(knowledge)}
    assert {*describer.kind_names, *describer.written_actions} <= names
    frame = variable(KnownFrame, known_frames(knowledge))
    assert not list(entity(frame).where(not_(contains(frame.lineage, frame.name))).evaluate())


def test_a_banana_can_be_peeled_although_its_annotation_says_that_it_has_a_peel(knowledge):
    assert knowledge.knows_action("Peeling") and "has_peel" in knowledge.slots(knowledge.kind("Banana"))
