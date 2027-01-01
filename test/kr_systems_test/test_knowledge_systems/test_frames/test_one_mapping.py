"""An annotation goes by the same frame whether it is asked about in a query or the generator meets it."""

import pytest
from krrood.entity_query_language.factories import an, entity, variable
from semantic_digital_twin.semantic_annotations.mixins import HasSupportingSurface, IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cereal,
    CounterTop,
    Milk,
    Mug,
    Pencil,
    Salt,
    Screwdriver,
    Tool,
)
from semantic_digital_twin.world import World

from kr_systems.knowledge_systems.frames import BelongsIn, IsA, KnowledgeBase
from kr_systems.knowledge_systems.frames.digital_twin import Frames, WorldReader, household_knowledge

from .small_worlds import world_with


# %% a desk


@pytest.fixture(scope="module")
def desk() -> World:
    return world_with(
        (CounterTop, "desk", 0.0, 0.9, (0.6, 2.0, 0.04)),
        (Pencil, "pencil", -0.5, 0.925, (0.01, 0.18, 0.01)),
        (Screwdriver, "screwdriver", 0.0, 0.935, (0.03, 0.22, 0.03)),
        (Mug, "mug", 0.5, 0.97, (0.08, 0.08, 0.1)),
    )


@pytest.fixture(scope="module")
def knowledge() -> KnowledgeBase:
    return household_knowledge()


@pytest.fixture(scope="module")
def frames(knowledge) -> Frames:
    return Frames(knowledge=knowledge)


def the(world: World, kind: type):
    return next(each for each in world.semantic_annotations if isinstance(each, kind))


# %% queries


def test_something_without_a_frame_goes_by_the_closest_one(frames, desk):
    pencil = frames.frame(the(desk, Pencil))
    assert pencil.known == "Pen" and pencil.is_a("PersonalItem")
    assert frames.frame(the(desk, Mug)).known == "Mug"


def test_nothing_in_a_world_is_left_out(frames, desk):
    reader = WorldReader(world=desk, context="office")
    named = {each.name for each in an(entity(frames.in_world(reader))).evaluate()}
    assert named == {"desk", "pencil", "screwdriver", "mug"}


def test_a_class_without_a_frame_is_no_error(frames, desk):
    with frames.in_use.only(frames):
        thing = variable(Mug, desk.semantic_annotations)
        assert list(an(entity(thing).where(IsA(frame=thing, kind=Tool))).evaluate()) == []
        thing = variable(Screwdriver, desk.semantic_annotations)
        assert list(an(entity(thing).where(IsA(frame=thing, kind=Tool))).evaluate()) == [the(desk, Screwdriver)]


def test_a_query_finds_the_same_after_the_generator_was_there(frames, desk):
    """What the generator learned in the meantime is for the next frames, and these still know what they knew."""
    before = frames.frame(the(desk, Screwdriver)).known
    frames.of_world(WorldReader(world=desk, context="office"))
    assert frames.frame(the(desk, Screwdriver)).known == before


# %% what was named after its contents


@pytest.mark.parametrize(
    "kind, container, family, place",
    [
        (Milk, "MilkCarton", "Drink", "Fridge"),
        (Salt, "SaltShaker", "Seasoning", "DiningTable"),
        (Cereal, "Box", "DryFood", "Pantry"),
    ],
)
def test_a_substance_is_its_container_with_that_in_it(frames, kind, container, family, place):
    """It is found as what can be taken hold of and as what is in it, and kept where the generator puts it."""
    shelf = world_with(
        (CounterTop, "counter", 0.0, 0.9, (0.6, 2.0, 0.04)), (kind, "thing", 0.0, 1.02, (0.07, 0.07, 0.2))
    )
    seen = variable(kind, shelf.semantic_annotations)
    with frames.in_use.only(frames):
        for family_or_kind in (container, "Item", "Vessel", family, kind):
            assert list(an(entity(seen).where(IsA(frame=seen, kind=family_or_kind))).evaluate()) == [the(shelf, kind)]
        assert list(an(entity(seen).where(BelongsIn(thing=seen, place=place))).evaluate()) == [the(shelf, kind)]
        assert list(an(entity(seen).where(BelongsIn(thing=seen, place="Oven"))).evaluate()) == []
    found = frames.frame(the(shelf, kind))
    assert found.known == container and found.contents == kind.__name__


def test_everything_else_has_no_contents(frames, desk):
    mug = frames.frame(the(desk, Mug))
    assert mug.contents is None and not mug.is_a("Drink")


# %% the generator


def test_the_generator_goes_by_the_same_frame():
    """Nothing is learned from a query, and what the generator then learns is put under the frame that the query found."""
    knowledge = household_knowledge()
    describer, met = knowledge.describer, 0
    for annotation in describer.correspondence.annotations:
        name, known = describer.correspondence.frame_name(annotation), {each.__name__ for each in knowledge.kinds}
        if name in known or not issubclass(annotation, IsGraspable | HasSupportingSurface):
            continue
        found = describer.closest_frame(knowledge=knowledge, annotation=annotation)
        assert {each.__name__ for each in knowledge.kinds} == known
        root = "Item" if issubclass(annotation, IsGraspable) else "Surface"
        made = knowledge.kind_or_new(name, knowledge.kind(root))
        assert found == next(each.__name__ for each in made.lineage() if each.__name__ in known), name
        met += 1
    assert met
