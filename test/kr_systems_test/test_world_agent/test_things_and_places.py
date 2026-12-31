"""What can be asked of single things and of where they are, for the systems other than the coordinator."""

import numpy as np
import pytest
from kr_systems.knowledge_core import DOES_NOT_APPLY, NOT_KNOWN, FactSource
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.world_description.geometry import Color

from .kitchen import Note, lift, turn
from kr_systems.world_agent import (
    BoxAround,
    CarrierOf,
    DistanceBeside,
    FillLevelOf,
    GapBelow,
    HangsFrom,
    HeightOfTopOf,
    IsShutAway,
    IsStraightAbove,
    MovesWith,
    NamesNotedOf,
    NotedOf,
    PartsOf,
    RoomInside,
    RoomOf,
    ShownColor,
    StandsOn,
    StandsOpen,
    WholesOf,
)


def annotate(kitchen, annotation):
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(semantic_annotation=annotation)
    return annotation


def test_sizes_are_in_metres_and_in_the_frame_of_the_thing(kitchen):
    assert BoxAround(thing=kitchen.fallen)().size == pytest.approx([0.2, 0.08, 0.08])
    assert BoxAround(thing=kitchen.fallen.root)().size == pytest.approx([0.2, 0.08, 0.08])
    assert HeightOfTopOf(thing=kitchen.table)() == pytest.approx(0.72)
    assert BoxAround(thing=kitchen.world.root)() is NOT_KNOWN


def test_what_is_noted_of_a_thing_is_not_what_is_said_of_its_contents(kitchen):
    annotate(kitchen, Note(root=kitchen.mug.root, fill_level=0.4))
    milk = annotate(kitchen, Milk(name=PrefixedName(name="milk"), root=kitchen.mug.root))
    milk.fill_level = 0.9
    assert NotedOf(thing=kitchen.mug, name="fill_level")() == 0.4
    assert "fill_level" in NamesNotedOf(thing=kitchen.mug)()
    annotate(kitchen, Note(root=kitchen.mug.root, fill_level=0.6))
    question = NotedOf(thing=kitchen.mug, name="fill_level")
    assert question() == 0.6 and question.source is FactSource.NOTED, "the later note counts"
    assert NotedOf(thing=kitchen.vase, name="fill_level")() is NOT_KNOWN


def test_a_level_is_also_measured_if_another_annotation_has_it(kitchen):
    kitchen.mug.initialize_fill_level(initial_fill=0.3)
    note = annotate(kitchen, Note(root=kitchen.mug.root, fill_level=0.9))
    assert FillLevelOf(thing=note)() == pytest.approx(0.3) and FillLevelOf(thing=note).source is FactSource.MEASURED
    assert RoomInside(thing=kitchen.mug)() is NOT_KNOWN
    assert RoomInside(thing=kitchen.mug, from_outside=True)() == pytest.approx(0.07 * 0.07 * 0.1)
    kitchen.mug.measured_capacity = 0.0003
    assert RoomInside(thing=kitchen.mug)() == 0.0003


def test_a_white_that_nobody_chose_is_no_colour(kitchen):
    assert ShownColor(thing=kitchen.mug)() is NOT_KNOWN
    kitchen.mug.root.visual.shapes[0].color = Color.from_red_green_blue(red=0.8, green=0.1, blue=0.1)
    assert ShownColor(thing=kitchen.mug)() == kitchen.mug.root.visual.shapes[0].color


def test_parts_and_wholes(kitchen):
    assert {*PartsOf(whole=kitchen.cupboard)()} == {kitchen.left_door, kitchen.right_door, kitchen.shelf}, "the shelf is only mounted"
    assert WholesOf(part=kitchen.left_door)() == [kitchen.cupboard] and WholesOf(part=kitchen.shelf)() == []
    assert HangsFrom(thing=kitchen.shelf)() == [kitchen.cupboard]
    assert MovesWith(thing=kitchen.shelf, carrier=kitchen.cupboard)() and not MovesWith(thing=kitchen.mug, carrier=kitchen.cupboard)()


def test_what_carries_it_among_some_surfaces(kitchen):
    assert CarrierOf(thing=kitchen.mug, among=[kitchen.shelf, kitchen.table])() is kitchen.table
    assert CarrierOf(thing=kitchen.shelf, among=[kitchen.table, kitchen.cupboard])() is kitchen.cupboard, "it hangs from it"
    assert CarrierOf(thing=kitchen.mug, among=[kitchen.shelf])() is None


def test_what_lies_in_a_part_is_on_the_whole(kitchen):
    assert StandsOn(thing=kitchen.mug.root, furniture=kitchen.table.root)()
    lift(kitchen.world, kitchen.mug, 0.3)
    assert not StandsOn(thing=kitchen.mug, furniture=kitchen.table)()


def test_above_is_not_on(kitchen):
    lift(kitchen.world, kitchen.mug, -0.0015)  # it was a millimetre above the table
    assert not IsStraightAbove(upper=kitchen.mug, lower=kitchen.table)()
    lift(kitchen.world, kitchen.mug, 0.3)
    assert IsStraightAbove(upper=kitchen.mug, lower=kitchen.table)()
    assert not IsStraightAbove(upper=kitchen.mug, lower=kitchen.cupboard)()
    assert not IsStraightAbove(upper=kitchen.table, lower=kitchen.mug)()


def test_how_far_beside_and_above(kitchen):
    beside, over, below = np.array([1.4, 0, 0.7]), np.array([0.1, 0, 1.0]), np.array([0, 0, 0.1])
    assert DistanceBeside(point=beside, thing=kitchen.table)() == pytest.approx(1.0)
    assert DistanceBeside(point=over, thing=kitchen.table)() == 0
    assert GapBelow(point=over, thing=kitchen.table)() == pytest.approx(0.28)
    assert GapBelow(point=below, thing=kitchen.table)() is DOES_NOT_APPLY
    assert GapBelow(point=beside, thing=kitchen.table)() is DOES_NOT_APPLY
    assert RoomOf(thing=kitchen.mug)() is NOT_KNOWN


def test_what_is_shut_away(kitchen):
    assert StandsOpen(furniture=kitchen.cupboard).said is False and StandsOpen(furniture=kitchen.table).said is DOES_NOT_APPLY
    assert IsShutAway(furniture=kitchen.shelf)() and IsShutAway(furniture=kitchen.drawer)() and not IsShutAway(furniture=kitchen.table)()
    turn(kitchen.left_door, 0.5)
    turn(kitchen.drawer, 1.0)
    assert not IsShutAway(furniture=kitchen.shelf)() and not IsShutAway(furniture=kitchen.drawer)()
