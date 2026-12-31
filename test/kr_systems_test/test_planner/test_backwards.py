"""
The search on its own, without a table that is to be set.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from krrood.entity_query_language.factories import entity, variable
from krrood.planning.state import State
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Fridge,
    MilkCarton,
    ShelfLayer,
)
from kr_systems.world.world_agent import IsShutAway

from kr_systems.planner.plans.backwards import BackwardSearch, FoundStep, Way
from kr_systems.planner.goals.needs import HandIsFree, IsOn, PartIsOpen
from kr_systems.planner.goals.needs_from_frames import NeedsFromFrames
from kr_systems.planner.plans.repertoire import Repertoire
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.plans.surroundings import Surroundings

from .carriers import put_in_hand, set_open


@pytest.fixture
def fridge(scene) -> Fridge:
    """
    A shut fridge beside the table.
    """
    return scene.add_fridge()


@pytest.fixture
def shelf(scene, fridge) -> ShelfLayer:
    """
    Its shelf.
    """
    (shelf,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=ShelfLayer
    )
    return shelf


@pytest.fixture
def milk(scene, fridge) -> MilkCarton:
    """
    Milk on the shelf.
    """
    return scene.put_into(fridge=fridge, name="milk", annotation_type=MilkCarton)


@pytest.fixture
def cup(scene, dining_table) -> Cup:
    """
    A cup on the table.
    """
    return scene.add_thing(name="cup", annotation_type=Cup, x=0.0, y=0.0, bottom=0.7)


@pytest.fixture
def repertoire(pr2, scene, settings, dining_table) -> Callable[..., Repertoire]:
    """
    Makes what the robot can do with some of its hands.
    """

    def make(hands: int = 2, **more) -> Repertoire:
        room = Surroundings(
            world=scene.world,
            frames=settings.frames,
            before=PartsBefore(world=scene.world),
        )
        room.hands = room.hands[:hands]
        return Repertoire(
            room=room,
            from_frames=NeedsFromFrames(frames=settings.frames),
            asides=(dining_table,),
            **more,
        )

    return make


@pytest.fixture
def find(repertoire) -> Callable[..., Way | None]:
    """
    Looks for the way that brings a thing to a shelf or a table.
    """

    def look(thing, to, hands: int = 2) -> tuple[BackwardSearch, Way | None]:
        search = BackwardSearch(repertoire=repertoire(hands))
        need = IsOn(thing=thing, carrier=to)
        return search, search.way_to(needs=(need,), state=State())

    return look


def in_words(way: Way) -> list[str]:
    """
    :return: The steps of a way.
    """
    return [str(step.action) for step in way.steps]


# %% the five starts of the plan


def test_door_is_opened_first(find, milk, dining_table):
    _, way = find(milk, dining_table)
    assert in_words(way) == [
        "open fridge_door",
        "take milk",
        "put milk on dining table",
    ]


def test_open_door_is_left_alone(find, fridge, milk, dining_table):
    set_open(part=fridge.doors[0], is_open=True)
    _, way = find(milk, dining_table)
    assert in_words(way) == ["take milk", "put milk on dining table"]


@pytest.mark.parametrize("hands", [1, 2])
def test_door_before_the_goal_is_opened(find, cup, shelf, hands):
    _, way = find(cup, shelf, hands)
    assert in_words(way) == [
        "open fridge_door",
        "take cup",
        "put cup on fridge_shelf",
    ]


def test_only_hand_is_freed_to_open_the_door(find, pr2, cup, shelf):
    put_in_hand(thing=cup, arm=pr2.all_arms[0])
    _, way = find(cup, shelf, 1)
    assert in_words(way) == [
        "put cup on dining table",
        "open fridge_door",
        "take cup",
        "put cup on fridge_shelf",
    ]


def test_other_hand_opens_the_door(find, pr2, cup, shelf):
    held_by, free = pr2.all_arms
    put_in_hand(thing=cup, arm=held_by)
    _, way = find(cup, shelf)
    assert in_words(way) == ["open fridge_door", "put cup on fridge_shelf"]
    assert way.steps[0].action.hand is free.end_effector


# %% why, and why not


def test_each_step_says_what_it_is_for(find, milk, dining_table):
    _, way = find(milk, dining_table)
    step = variable(FoundStep, domain=way.steps)
    query = entity(step)
    assert [(str(each.provides), str(each.needed_by)) for each in query.tolist()] == [
        ("fridge_door is open", "take milk"),
        ("milk is in PR2LeftGripper", "put milk on dining table"),
        ("milk is on dining table", "None"),
    ]


def test_what_nobody_can_bring_about_is_named(repertoire, milk, dining_table):
    opens_nothing = repertoire(1, is_ruled_out=lambda each: each.opened is not None)
    search = BackwardSearch(repertoire=opens_nothing)
    need = IsOn(thing=milk, carrier=dining_table)
    assert search.way_to(needs=(need,), state=State()) is None
    assert "fridge_door is open" in map(str, search.cannot_be_met)


# %% what KRROOD makes of the actions


def test_searching_changes_nothing(find, scene, milk, dining_table):
    before = milk.root.global_transform.to_np().tolist()
    find(milk, dining_table)
    assert milk.root.global_transform.to_np().tolist() == before


def test_needs_follow_what_a_state_expects(pr2, repertoire, fridge, milk):
    door, hand = fridge.doors[0], pr2.all_arms[0].end_effector
    opening, *_ = repertoire(1).bringing_about(
        need=PartIsOpen(part=door), state=State()
    )
    opened = State().apply_action(action=opening)
    assert PartIsOpen(part=door).is_met(state=opened)
    assert not PartIsOpen(part=door).is_met(state=State())
    assert HandIsFree(hand=hand, things=(milk,)).is_met(state=opened)
    assert IsShutAway(furniture=fridge).said


def test_shut_doors_only_before_what_is_behind_them(scene, fridge, milk, cup):
    parts = PartsBefore(world=scene.world)
    assert parts.of(thing=milk) == tuple(fridge.doors)
    assert parts.of(thing=cup) == ()
