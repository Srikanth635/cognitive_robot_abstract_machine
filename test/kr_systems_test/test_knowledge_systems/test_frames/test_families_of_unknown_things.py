"""The family of a thing that has no frame: its annotation says it, and what it looks like is no more than a guess."""

import pytest
from krrood.entity_query_language.factories import an, entity
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Armchair,
    Baseball,
    CounterTop,
    Mug,
    Screwdriver,
)

from kr_systems import Trust
from kr_systems.knowledge_systems.frames import FrameGenerator, KnowledgeBase
from kr_systems.knowledge_systems.frames.digital_twin import Frames, WorldReader, household_knowledge

from .small_worlds import world_with

COUNTER = (CounterTop, "counter", 0.0, 0.9, (0.6, 2.0, 0.04))
SIZES = {Armchair: (0.8, 0.8, 0.9), Baseball: (0.07, 0.07, 0.07), Mug: (0.08, 0.08, 0.1), Screwdriver: (0.03, 0.03, 0.22)}


# %% what was seen


@pytest.fixture(scope="module")
def knowledge() -> KnowledgeBase:
    """All of the library, and what becomes of one thing of each sort that was looked at."""
    knowledge = household_knowledge()
    for kind, size in SIZES.items():
        world = world_with(COUNTER, (kind, "thing", 0.2, 0.92 + size[2] / 2, size))
        FrameGenerator(knowledge=knowledge).recognise(WorldReader(world=world, context="kitchen").beliefs()).representation()
    return knowledge


@pytest.fixture(scope="module")
def frames(knowledge) -> Frames:
    return Frames(knowledge=knowledge)


# %% the annotation before the shape


@pytest.mark.parametrize("kind, family", [(Screwdriver, "Tool"), (Armchair, "Chair"), (Mug, "Cup")])
def test_the_annotation_says_the_family(frames, kind, family):
    found = frames.frame(kind)
    assert found.above == family
    assert not found.has_guessed_family


def test_nothing_is_borrowed_from_another_family(frames):
    """It is as large as a carton, and holds nothing all the same."""
    assert not frames.frame(Screwdriver).is_a("Vessel")
    assert not frames.frame(Screwdriver).has_slot("capacity")


# %% a guess is called a guess


def test_a_family_from_the_shape_is_a_guess(frames):
    ball = frames.frame(Baseball)
    assert ball.has_guessed_family
    thing = frames.things()
    certain = an(entity(thing).where(thing.is_a(ball.above), thing.has_guessed_family == False))  # noqa: E712
    assert ball not in list(certain.evaluate())


def test_what_comes_with_it_is_a_guess_as_well(frames):
    weights = {name: frames.frame(name).usual("weight") for name in ("Baseball", "Mug")}
    assert weights["Baseball"].is_hypothesis and weights["Baseball"].trust is Trust.GUESSED
    assert not weights["Mug"].is_hypothesis and weights["Mug"].trust is Trust.WRITTEN


def test_what_was_seen_is_no_guess(frames):
    assert frames.frame(Baseball).usual("width").trust is not Trust.GUESSED
