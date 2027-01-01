"""
A kitchen that says of no body what it is, as it comes out of its file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from krrood.entity_query_language.factories import entity, variable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Drawer,
    Floor,
    Fridge,
    Table,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

from kr_systems import FactSource
from kr_systems.world.world_agent import (
    AnnotationsOf,
    BodiesWithoutMeaning,
    CanBeTaken,
    DoorsOf,
    IsOpen,
    IsRecognised,
    WhenToRecognise,
    WorldAgent,
)

KITCHEN = (
    Path(__file__).parents[4] / "coraplex" / "resources" / "worlds" / "kitchen.urdf"
)
DRAWER = "oven_area_area_left_drawer_main"
"""
The body of one of its drawers.
"""


@pytest.fixture
def kitchen() -> World:
    """
    The kitchen of the lab.
    """
    return WorldSpecification.from_urdf(file_path=str(KITCHEN)).create_world()


def of_kind(*, world: World, kind: type) -> list:
    """
    :return: What the world has of a kind.
    """
    return world.get_semantic_annotations_by_type(semantic_annotation_type=kind)


def test_drawers_and_doors_that_nobody_has_named_can_be_asked_about(kitchen):
    world = WorldAgent(world=kitchen)
    assert world.ask(BodiesWithoutMeaning(world=kitchen)).holds
    world.prepare()
    drawers = of_kind(world=kitchen, kind=Drawer)
    drawer = variable(Drawer, domain=drawers)
    assert drawers and not world.ask(entity(drawer).where(IsOpen(part=drawer))).holds
    fridges = of_kind(world=kitchen, kind=Fridge)
    assert any(world.ask(DoorsOf(furniture=each)).holds for each in fridges)
    assert world.ask(BodiesWithoutMeaning(world=kitchen)).holds == []


def test_what_was_recognised_is_told_from_what_somebody_has_said(kitchen):
    WorldAgent(world=kitchen).prepare()
    (drawer, *_) = of_kind(world=kitchen, kind=Drawer)
    # an agent that came later knows it too
    world = WorldAgent(world=kitchen)
    assert world.ask(IsRecognised(thing=drawer)).holds
    assert world.ask(CanBeTaken(thing=drawer)).source is FactSource.INFERRED


@pytest.mark.parametrize(
    "recognises, are_others_named",
    [
        (WhenToRecognise.NEVER, False),
        (WhenToRecognise.IF_NOBODY_HAS_SAID, False),
        (WhenToRecognise.ALWAYS, True),
    ],
)
def test_what_somebody_has_said_stays(kitchen, recognises, are_others_named):
    drawer_body = kitchen.get_body_by_name(name=DRAWER)
    with kitchen.modify_world():
        said = Table(root=drawer_body)
        kitchen.add_semantic_annotation(semantic_annotation=said)
    WorldAgent(world=kitchen, recognises=recognises).prepare()
    named = [each for each in AnnotationsOf(thing=drawer_body)() if each is not said]
    assert named == [] and not IsRecognised(thing=said).said
    assert bool(of_kind(world=kitchen, kind=Drawer)) is are_others_named


def test_nothing_new_is_looked_for_while_no_body_is_added(kitchen):
    world = WorldAgent(world=kitchen)
    world.prepare()
    before = world.moment
    world.prepare()
    assert world.moment == before


def test_a_world_with_regions_is_left_as_it_is(kitchen):
    surface = Floor(root=kitchen.get_body_by_name(name="sink_area_surface"))
    with kitchen.modify_world():
        kitchen.add_semantic_annotation(semantic_annotation=surface)
        surface.calculate_supporting_surface()
    assert kitchen.regions
    WorldAgent(world=kitchen).prepare()
    assert of_kind(world=kitchen, kind=Drawer) == []
