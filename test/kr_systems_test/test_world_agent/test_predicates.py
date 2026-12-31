"""What the predicates say that CRAM does not have, in EQL as in CRAM."""

import numpy as np
import pytest
from kr_systems.knowledge_core import DOES_NOT_APPLY, NOT_KNOWN, FactSource
from krrood.entity_query_language.factories import entity, not_, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from semantic_digital_twin.reasoning.predicates import RightOf
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door

from .kitchen import Note, lift, turn
from kr_systems.world_agent import (
    DoorsOf,
    FillLevelGainSince,
    FillLevelOf,
    FreePlacesOn,
    HasMovedSince,
    HasRoomFor,
    HasWholeFootOn,
    IsHousingOf,
    IsOpen,
    IsUpright,
    NotThereBefore,
    OpeningOf,
    RiseSince,
    ShelvesOf,
    ShutDoorBefore,
    StandsOn,
    TiltOf,
)


@pytest.mark.parametrize("share, is_open", [(0.0, False), (0.49, False), (0.51, True), (1.0, True)])
@pytest.mark.parametrize("name", ["left_door", "right_door", "drawer"])
def test_open_begins_at_half_whichever_way_it_turns(kitchen, name, share, is_open):
    part = vars(kitchen)[name]
    turn(part, share)
    assert OpeningOf(part=part)() == pytest.approx(share)
    assert IsOpen(part=part)() is is_open


def test_who_asks_can_say_what_counts_as_open(kitchen):
    turn(kitchen.left_door, 0.6)
    assert IsOpen(part=kitchen.left_door)() and not IsOpen(part=kitchen.left_door, at_least=0.9)()


def test_open_and_shut_doors_are_found_by_a_query(kitchen):
    turn(kitchen.left_door, 0.8)
    door = variable(Door, kitchen.world.semantic_annotations)
    assert entity(door).where(IsOpen(part=door)).tolist() == [kitchen.left_door]
    assert entity(door).where(not_(IsOpen(part=door))).tolist() == [kitchen.right_door]
    assert entity(door).where(OpeningOf(part=door) > 0.5).tolist() == [kitchen.left_door]
    assert "is open" in verbalize_expression(entity(door).where(IsOpen(part=door)))


def test_what_cannot_move_is_neither_open_nor_shut(kitchen):
    door = Door(root=kitchen.vase.root)
    assert OpeningOf(part=door)() is DOES_NOT_APPLY
    assert not IsOpen(part=door) and not (IsOpen(part=door) == False)  # noqa: E712


def test_a_level_is_measured_or_noted_or_not_known(kitchen):
    level = FillLevelOf(thing=kitchen.mug)
    assert level() is NOT_KNOWN and level.source is FactSource.NOT_SEEN
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(semantic_annotation=Note(root=kitchen.mug.root, fill_level=0.5))
    assert level() == 0.5 and level.source is FactSource.NOTED
    kitchen.mug.initialize_fill_level(initial_fill=0.8)
    assert level() == pytest.approx(0.8) and level.source is FactSource.MEASURED


def test_upright(kitchen):
    assert IsUpright(thing=kitchen.vase)() and not IsUpright(thing=kitchen.fallen)()
    assert TiltOf(thing=kitchen.fallen)() == pytest.approx(np.pi / 2)


def test_what_stands_on_furniture(kitchen):
    thing = variable(HasRootBody, [kitchen.mug, kitchen.vase, kitchen.shelf])
    assert entity(thing).where(StandsOn(thing=thing, furniture=kitchen.table)).tolist() == [kitchen.mug, kitchen.vase]
    lift(kitchen.world, kitchen.mug, 0.2)
    assert not StandsOn(thing=kitchen.mug, furniture=kitchen.table)()


def test_shelves_and_doors(kitchen):
    assert ShelvesOf(furniture=kitchen.cupboard)() == [kitchen.shelf]
    both = [kitchen.left_door, kitchen.right_door]
    assert DoorsOf(furniture=kitchen.cupboard)() == both == DoorsOf(furniture=kitchen.shelf)()
    assert not IsHousingOf(outer=kitchen.cupboard, inner=kitchen.table)()


def test_free_places_keep_away_from_what_stands_there(world, kitchen):
    places = [each.to_np()[:3] for each in FreePlacesOn(furniture=kitchen.table, thing=kitchen.mug)()]
    assert places and all(np.linalg.norm(each[:2] - (0, 0.35)) > 0.04 for each in places)
    assert all(each[2] == pytest.approx(0.77, abs=0.01) for each in places)


def test_a_free_place_has_room_for_the_whole_foot(world, kitchen):
    at = kitchen.mug.root.global_transform.to_np()
    asked = {"thing": kitchen.mug, "furniture": kitchen.table}
    assert HasWholeFootOn(**asked)()
    at[0, 3] = 0.4 - 0.01  # the middle is on the table, a part of the mug is not
    assert not HasWholeFootOn(**asked, at=at)()
    at[0, 3] = 0.4 - 0.036
    assert HasWholeFootOn(**asked, at=at)()
    at[2, 3] += 0.1  # the hand goes down from there
    assert HasWholeFootOn(**asked, at=at)()
    lift(kitchen.world, kitchen.mug, 0.1)  # now it hangs in the air
    assert not HasWholeFootOn(**asked)()
    places = FreePlacesOn(**asked, amount=300)()
    assert len(places) > 200
    assert all(abs(each.to_np()[0]) <= 0.4 - 0.034 for each in places)
    assert all(abs(each.to_np()[1]) <= 0.6 - 0.034 for each in places)


def test_things_go_onto_the_shelves_of_furniture_with_doors(world, kitchen):
    places = FreePlacesOn(furniture=kitchen.cupboard, thing=kitchen.mug)()
    assert places and all(each.to_np()[2] == pytest.approx(1.06, abs=0.01) for each in places)


def test_places_on_one_side_are_a_query_with_the_predicate_of_cram(world, kitchen):
    seen_from = kitchen.world.root.global_transform
    around = FreePlacesOn(furniture=kitchen.table, thing=kitchen.mug, amount=200, around=kitchen.vase)()
    place = variable(type(around[0]), around)
    side = RightOf(point=place, other=kitchen.vase.root.global_transform.position, point_of_view=seen_from)
    right = entity(place).where(side).tolist()
    assert right and all(each.to_np()[1] < 0.35 for each in right)
    assert FreePlacesOn(furniture=kitchen.shelf, thing=kitchen.mug, around=kitchen.vase)() == []


def test_the_lent_things_are_given_back(world, kitchen):
    before = kitchen.table.objects
    FreePlacesOn(furniture=kitchen.table, thing=kitchen.mug)()
    assert kitchen.table.objects is before


def test_nobody_has_looked_into_a_shut_drawer(world, kitchen):
    room = HasRoomFor(furniture=kitchen.drawer, thing=kitchen.mug)
    assert room.said is NOT_KNOWN and room.source is FactSource.NOT_SEEN
    turn(kitchen.drawer, 1.0)
    assert room.said is True and room.source is FactSource.MEASURED


def test_a_shut_door_counts_only_if_all_places_are_behind_shut_doors(world, kitchen):
    before = ShutDoorBefore(furniture=kitchen.cupboard, thing=kitchen.mug)
    assert before() in (kitchen.left_door, kitchen.right_door)
    turn(kitchen.left_door, 1.0)
    assert before() is None
    turn(kitchen.right_door, 1.0)
    assert before() is None
    assert ShutDoorBefore(furniture=kitchen.table, thing=kitchen.mug)() is None


def test_a_shut_door_can_be_asked_for_before_some_places(world, kitchen):
    turn(kitchen.left_door, 1.0)
    room = {"furniture": kitchen.cupboard, "thing": kitchen.mug}
    places = world.ask(FreePlacesOn(**room)).holds
    behind_right = [each for each in places if each.to_np()[1] < -0.05]
    assert behind_right and len(behind_right) < len(places)
    assert world.ask(ShutDoorBefore(**room, places=behind_right)).holds is kitchen.right_door
    assert world.ask(ShutDoorBefore(**room)).holds is None


def test_what_has_changed(world, kitchen):
    kitchen.mug.initialize_fill_level(initial_fill=0.8)
    before = world.prepare()
    assert not HasMovedSince(thing=kitchen.mug, before=before)()
    lift(kitchen.world, kitchen.mug, 0.2)
    kitchen.mug.fill_connection.fill_level = 0.3
    thing = variable(HasRootBody, [kitchen.mug, kitchen.vase])
    assert entity(thing).where(HasMovedSince(thing=thing, before=before)).tolist() == [kitchen.mug]
    assert RiseSince(thing=kitchen.mug, before=before)() == pytest.approx(0.2)
    assert FillLevelGainSince(thing=kitchen.mug, before=before)() == pytest.approx(-0.5)
    assert FillLevelGainSince(thing=kitchen.vase, before=before)() is NOT_KNOWN


def test_nothing_is_said_of_what_was_not_there(world, kitchen):
    before = world.prepare()
    door = Door(root=kitchen.world.root)
    with pytest.raises(NotThereBefore, match="was not there"):
        HasMovedSince(thing=door, before=before)()
