from __future__ import annotations

import numpy as np
import pytest
from krrood.entity_query_language.factories import a, entity, set_of, variable
from kr_systems.knowledge_systems.frames.digital_twin import Glass
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    CoffeeTable,
    Cup,
    DrinkingContainer,
    Knife,
    Plate,
    SideTable,
    Spoon,
    Table,
)

from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.exceptions import PositionNotKnown, TableDoesNotSuit
from kr_systems.planner.table_setting.goals import BreakfastTable, NotKnownHere, SetTable, Wanted
from kr_systems.planner.table_setting.possible_tables import PossibleTables
from kr_systems.planner.table_setting.settings import Position, SettingItem, TableSetting


def kinds(wants: list[Wanted]) -> list[tuple[int | None, str]]:
    """
    :return: The seat and the kind of everything that is wanted.
    """
    return [(want.seat, want.frame_name) for want in wants]


# %% what the frames say


def test_breakfast_setting(settings):
    setting = settings.setting_for_meal(meal="breakfast")
    assert [(item.frame_name, item.position) for item in setting.at_each_seat] == [
        ("Plate", Position.MIDDLE),
        ("Knife", Position.RIGHT),
        ("Spoon", Position.FAR_RIGHT),
        ("Cup", Position.BACK_RIGHT),
    ]
    assert [item.frame_name for item in setting.shared] == [
        "MilkCarton",
        "BreadBasket",
        "JamJar",
    ]


def test_dinner_setting(settings):
    setting = settings.setting_for_meal(meal="dinner")
    assert [(item.frame_name, item.position) for item in setting.at_each_seat] == [
        ("Plate", Position.MIDDLE),
        ("Fork", Position.LEFT),
        ("Knife", Position.RIGHT),
        ("Glass", Position.BACK_RIGHT),
    ]
    assert [item.frame_name for item in setting.shared] == ["Jug", "BreadBasket"]


def test_sizes_are_in_metres(settings):
    knife = settings.setting_for_meal(meal="breakfast").at_each_seat[1]
    assert (knife.width, knife.length) == pytest.approx((0.015, 0.2))


def test_any_drinking_vessel_will_do(settings):
    items = settings.setting_for_meal(meal="breakfast").at_each_seat
    assert [item.accepted_type for item in items] == [
        Plate,
        Knife,
        Spoon,
        DrinkingContainer,
    ]


def test_position_that_has_no_area():
    with pytest.raises(PositionNotKnown) as error:
        Position.from_words(words="under the chair")
    assert error.value.words == "under the chair"
    assert "far left" in error.value.known_words


# %% leaving the table open


def test_open_table_is_the_large_one(scene, settings, dining_table):
    possible = PossibleTables(world=scene.world, settings=settings)
    goal = a(BreakfastTable)(people=2, table=...).from_(domain=possible.goals).first()
    assert goal.table is dining_table
    assert goal.meal == "breakfast"


def test_open_number_of_people(scene, settings, dining_table):
    possible = PossibleTables(world=scene.world, settings=settings)
    goals = (
        a(BreakfastTable)(people=..., table=dining_table)
        .from_(domain=possible.goals)
        .tolist()
    )
    assert [goal.people for goal in goals] == [1, 2, 3, 4]


def test_no_table_for_too_many_people(scene, settings):
    possible = PossibleTables(world=scene.world, settings=settings)
    query = a(BreakfastTable)(people=6, table=...).from_(domain=possible.goals)
    assert query.tolist() == []


def test_dining_table_before_other_tables(settings, scene, dining_table):
    plain = scene.add_table(name="plain", annotation_type=Table, size=(0.8, 1.6), x=-3)
    coffee = scene.add_table(
        name="coffee", annotation_type=CoffeeTable, size=(0.8, 1.6), x=6
    )
    possible = PossibleTables(world=scene.world, settings=settings)
    goals = a(SetTable)(people=2, meal="dinner", table=...).from_(domain=possible.goals)
    assert [goal.table for goal in goals.tolist()] == [dining_table, plain, coffee]


def test_named_table_that_is_too_small(scene, settings):
    (nightstand,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=SideTable
    )
    goal = BreakfastTable(people=2, table=nightstand)
    comparison = Comparison(goal=goal, settings=settings)
    with pytest.raises(TableDoesNotSuit) as error:
        comparison.missing()
    assert error.value.goal is goal


# %% comparing with the world


@pytest.mark.parametrize("people, amount", [(1, 7), (2, 11), (4, 19)])
def test_everything_is_missing_on_empty_table(breakfast, people, amount):
    comparison = breakfast(people)
    assert len(comparison.wanted) == amount
    # The order is another one: what is further in on the table comes first.
    assert set(comparison.missing()) == set(comparison.wanted)
    assert tuple(comparison.missing()) == comparison.aims
    assert comparison.fulfilled() == []


@pytest.mark.parametrize("people", [1, 2, 4])
def test_nothing_is_missing_on_set_table(scene, breakfast, people):
    for want in breakfast(people).wanted[:-3]:
        scene.put_at(want=want)
    missing = breakfast(people).missing()
    assert kinds(missing) == [
        (None, "MilkCarton"),
        (None, "BreadBasket"),
        (None, "JamJar"),
    ]


def test_half_set_table(scene, breakfast):
    for want in breakfast(2).wanted[:5]:
        scene.put_at(want=want)
    assert kinds(breakfast(2).missing())[3:] == [
        (2, "Cup"),
        (2, "Knife"),
        (2, "Spoon"),
    ]


@pytest.mark.parametrize("away, aside", [(0.025, 0.0), (0.0, 0.025), (-0.02, -0.02)])
def test_a_little_off_is_still_in_place(scene, breakfast, away, aside):
    wanted = breakfast(1).wanted[:4]
    for want in wanted:
        scene.put_at(want=want, away=away, aside=aside)
    assert kinds(breakfast(1).fulfilled()) == kinds(wanted)


def test_swapped_cutlery_and_no_cup(scene, breakfast):
    plate, knife, spoon, _ = breakfast(1).wanted[:4]
    scene.put_at(want=plate)
    scene.put_at(want=knife, annotation_type=Spoon)
    scene.put_at(want=spoon, annotation_type=Knife)
    assert kinds(breakfast(1).missing())[3:] == [
        (1, "Cup"),
        (1, "Knife"),
        (1, "Spoon"),
    ]


def test_glass_in_place_of_cup(scene, breakfast):
    cup = breakfast(1).wanted[3]
    scene.put_at(want=cup, annotation_type=Glass)
    assert kinds(breakfast(1).fulfilled()) == [(1, "Cup")]


def test_thing_that_floats_above_its_place_is_missing(scene, breakfast):
    comparison = breakfast(1)
    plate = scene.put_at(want=comparison.wanted[0])
    scene.move(thing=plate, x=0.0, y=0.0, z=0.05)
    assert breakfast(1).fulfilled() == []


def test_shared_things_stand_anywhere_in_the_middle(scene, breakfast):
    milk = breakfast(2).wanted[-3]
    scene.put_at(want=milk, away=0.05, aside=0.6)
    assert kinds(breakfast(2).fulfilled()) == [(None, "MilkCarton")]


def test_shared_thing_at_a_seat_is_missing(scene, breakfast):
    plate, *_ = breakfast(2).wanted
    scene.put_at(want=plate, annotation_type=breakfast(2).wanted[-3].usual_type)
    assert breakfast(2).fulfilled() == []


def test_areas_move_with_the_table(scene, breakfast, dining_table):
    plate_wanted = breakfast(1).wanted[0]
    plate = scene.put_at(want=plate_wanted)
    scene.move(thing=dining_table, x=1.0, y=0.5)
    assert breakfast(1).fulfilled() == []
    scene.move(thing=plate, x=1.0, y=0.5)
    assert kinds(breakfast(1).fulfilled()) == [(1, "Plate")]


def test_areas_are_made_once(scene, breakfast):
    assert breakfast(2).layout.spots == breakfast(2).layout.spots


def test_things_and_places_in_one_query(scene, breakfast):
    comparison = breakfast(1)
    plate = scene.put_at(want=comparison.wanted[0])
    want = variable(Wanted, domain=comparison.wanted)
    thing = variable(IsGraspable, domain=scene.world.semantic_annotations)
    found = set_of(want, thing).where(comparison.is_there(want=want, thing=thing))
    (answer,) = found.tolist()
    assert (answer[want], answer[thing]) == (comparison.wanted[0], plate)


def test_seat_can_be_asked_for(breakfast):
    want = variable(Wanted, domain=breakfast(2).wanted)
    query = entity(want).where(want.seat == 2, want.usual_type == Cup)
    assert [str(each) for each in query.tolist()] == ["Cup at seat 2, back right"]


def test_thing_without_class_is_reported(breakfast):
    comparison = breakfast(2)
    egg_cup = SettingItem(
        frame_name="EggCup",
        annotation_type=None,
        width=0.05,
        length=0.05,
        position=Position.BACK_LEFT,
    )
    candle = SettingItem(
        frame_name="Candle", annotation_type=None, width=0.05, length=0.05
    )
    comparison.setting = TableSetting(at_each_seat=(egg_cup,), shared=(candle,))
    assert comparison.wanted == ()
    assert comparison.not_known_here == (
        NotKnownHere(frame_name="EggCup", seat=1),
        NotKnownHere(frame_name="EggCup", seat=2),
        NotKnownHere(frame_name="Candle"),
    )


def test_table_that_is_wide_instead_of_long(scene, settings):
    wide = scene.add_table(name="wide", annotation_type=Table, size=(1.6, 0.8), x=-3)
    goal = BreakfastTable(people=2, table=wide)
    layout = Comparison(goal=goal, settings=settings).layout
    first, second = (layout.seat_pose(seat=seat).to_np() for seat in (1, 2))
    np.testing.assert_allclose(first[:2, 3], [0.0, -0.38], atol=1e-6)
    np.testing.assert_allclose(second[:2, 3], [0.0, 0.38], atol=1e-6)
    np.testing.assert_allclose(first[:2, 0], [0.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(second[:2, 0], [0.0, -1.0], atol=1e-9)
