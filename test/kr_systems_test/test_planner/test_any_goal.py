"""
Goals that are any condition in EQL, with things that no line of the planner names.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from krrood.entity_query_language.factories import (
    and_,
    exists,
    for_all,
    literal,
    not_,
    variable,
)
from krrood.entity_query_language.predicate import HasType
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Bread,
    Cereal,
    Cloth,
    Cup,
    Knife,
    MilkCarton,
    ShelfLayer,
    SideTable,
    Spoon,
)
from kr_systems.world.world_agent import IsOpen

from kr_systems.planner.execution.carrying_out import CoraplexCarrier
from kr_systems.planner.goals.aims import ConditionInWorld
from kr_systems.planner.goals.needs import IsNoted
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.plans.planning import Plan, Planner

from .carriers import set_open


@pytest.fixture(autouse=True)
def hands(pr2) -> None:
    """
    A robot, since nobody else could do anything.
    """


@pytest.fixture
def plan_for(scene, settings) -> Callable[..., Plan]:
    """
    Plans for a condition.
    """

    def plan(condition) -> Plan:
        goal = ConditionInWorld(
            condition=condition, world=scene.world, known=settings.frames
        )
        return Planner(comparison=goal).plan()

    return plan


@pytest.fixture
def nightstand(scene) -> SideTable:
    """
    The small table.
    """
    (table,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=SideTable
    )
    return table


@pytest.fixture
def cup(scene) -> Cup:
    """
    A cup on the dining table.
    """
    return scene.add_thing(name="cup", annotation_type=Cup, x=0, y=0, bottom=0.7)


@pytest.fixture
def fridge(scene):
    """
    A shut fridge.
    """
    return scene.add_fridge()


@pytest.fixture
def milk(scene, fridge) -> MilkCarton:
    """
    Milk in the fridge.
    """
    return scene.put_into(fridge=fridge, name="milk", annotation_type=MilkCarton)


def in_words(plan: Plan) -> list[str]:
    """
    :return: The steps of a plan.
    """
    return [str(step) for step in plan.steps]


def on(thing, carrier):
    """
    :return: The condition that something carries a thing.
    """
    return SupportedBy(supported=literal(thing).root, supporting=literal(carrier).root)


# %% what the twin can check


def test_thing_on_another_table(plan_for, cup, nightstand):
    plan = plan_for(on(cup, nightstand))
    assert in_words(plan) == ["bring cup to nightstand"]
    assert plan.reaches_goal


def test_what_is_so_needs_nothing(plan_for, cup, dining_table):
    assert plan_for(on(cup, dining_table)).steps == ()


def test_open_door_is_a_goal(plan_for, fridge):
    plan = plan_for(IsOpen(part=literal(fridge.doors[0])))
    assert in_words(plan) == ["open fridge_door"]


def test_shut_door_is_a_goal(plan_for, fridge):
    set_open(part=fridge.doors[0], is_open=True)
    plan = plan_for(not_(IsOpen(part=literal(fridge.doors[0]))))
    assert in_words(plan) == ["close fridge_door"]


def test_two_conditions_that_undo_each_other(
    scene, plan_for, fridge, milk, cup, dining_table
):
    (shelf,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=ShelfLayer
    )
    plan = plan_for(
        and_(
            not_(IsOpen(part=literal(fridge.doors[0]))),
            on(milk, dining_table),
            on(cup, shelf),
        )
    )
    assert plan.reaches_goal
    assert in_words(plan)[0] == "open fridge_door, to take milk"
    assert in_words(plan)[-1].startswith("close fridge_door")
    assert len(plan.steps) == 4


def test_any_thing_of_a_kind(scene, plan_for, milk, nightstand):
    scene.add_thing(name="other milk", annotation_type=MilkCarton, x=0, y=0, bottom=0.7)
    thing = variable(IsGraspable, domain=scene.world.semantic_annotations)
    some_milk = exists(
        thing,
        and_(
            HasType(variable=thing, types_=MilkCarton),
            SupportedBy(supported=thing.root, supporting=literal(nightstand).root),
        ),
    )
    assert in_words(plan_for(some_milk)) == ["bring other milk to nightstand"]


def test_all_things_of_a_kind(scene, plan_for, nightstand):
    for number in range(3):
        scene.add_thing(
            name=f"spoon {number}",
            annotation_type=Spoon,
            x=0,
            y=0.2 * number,
            bottom=0.7,
        )
    spoon = variable(Spoon, domain=scene.world.semantic_annotations)
    condition = for_all(
        spoon, SupportedBy(supported=spoon.root, supporting=literal(nightstand).root)
    )
    plan = plan_for(condition)
    assert in_words(plan) == [f"bring spoon {each} to nightstand" for each in range(3)]


def test_empty_table(scene, plan_for, cup, dining_table):
    thing = variable(IsGraspable, domain=scene.world.semantic_annotations)
    condition = not_(
        exists(
            thing,
            SupportedBy(supported=thing.root, supporting=literal(dining_table).root),
        )
    )
    plan = plan_for(condition)
    assert plan.reaches_goal
    assert len(plan.steps) == 1


# %% what the twin cannot check


def test_what_is_missing_for_a_state_is_named(plan_for, cup):
    plan = plan_for(IsNoted(thing=literal(cup), name="washed"))
    assert plan.steps == ()
    assert "there is a tool for Washing, such as Sponge" in map(str, plan.not_met)


def test_state_that_only_the_frames_know(scene, plan_for, cup):
    scene.add_thing(name="cloth", annotation_type=Cloth, x=0, y=0.4, bottom=0.7)
    plan = plan_for(IsNoted(thing=literal(cup), name="washed"))
    assert plan.reaches_goal
    assert in_words(plan) == [
        "take cloth, to wiping clean cup with cloth",
        "wiping clean cup with cloth",
    ]


def test_unknown_state_is_not_planned(plan_for, cup):
    plan = plan_for(IsNoted(thing=literal(cup), name="enchanted"))
    assert plan.steps == ()
    assert list(map(str, plan.not_met)) == ["cup is enchanted"]


# %% what the test on unknown things has shown


def test_drawer_is_opened_before_something_is_put_in_it(scene, plan_for, cup):
    drawer = scene.add_drawer(name="drawer")
    plan = plan_for(and_(on(cup, drawer), not_(IsOpen(part=literal(drawer)))))
    assert in_words(plan) == [
        "open drawer, to put cup on drawer",
        "bring cup to drawer",
        "close drawer",
    ]


def test_door_in_front_of_a_drawer_is_opened_first_and_shut_last(
    scene, plan_for, cup
):
    drawer = scene.add_drawer(name="drawer")
    door = scene.add_door(name="door", x=-0.36, y=-3.0)
    aside = scene.add_door(name="other_door", x=-0.36, y=-3.7)
    is_shut = [not_(IsOpen(part=literal(each))) for each in (drawer, door)]
    plan = plan_for(and_(on(cup, drawer), *is_shut))
    assert in_words(plan) == [
        "open door, to open drawer",
        "open drawer, to put cup on drawer",
        "bring cup to drawer",
        "close drawer",
        "close door",
    ]
    before = PartsBefore(world=scene.world)
    assert before.that_cover(part=drawer) == (door,)
    assert before.covered_by(part=door) == (drawer,)
    assert before.that_cover(part=door) == before.that_cover(part=aside) == ()


def test_what_is_called_by_its_contents_can_be_taken(scene, plan_for, nightstand):
    box = scene.add_thing(
        name="cereal", annotation_type=Cereal, x=0, y=0, bottom=0.7
    )
    assert in_words(plan_for(on(box, nightstand))) == ["bring cereal to nightstand"]


def test_vessel_stands_for_what_is_in_it(scene, plan_for):
    bowl = scene.add_thing(name="bowl", annotation_type=Bowl, x=0, y=0, bottom=0.7)
    scene.add_thing(name="spoon", annotation_type=Spoon, x=0, y=0.4, bottom=0.7)
    plan = plan_for(IsNoted(thing=literal(bowl), name="stirred"))
    assert in_words(plan)[-1] == "stirring bowl with spoon"


def test_what_is_only_usual_is_done_without(scene, settings, pr2):
    bread = scene.add_thing(name="bread", annotation_type=Bread, x=0, y=0, bottom=0.7)
    scene.add_thing(name="knife", annotation_type=Knife, x=0, y=0.4, bottom=0.7)
    goal = ConditionInWorld(
        condition=IsNoted(thing=literal(bread), name="cut"),
        world=scene.world,
        known=settings.frames,
    )
    assert Planner(comparison=goal).plan().steps == ()
    knows = CoraplexCarrier(robot=pr2).goes_without
    plan = Planner(comparison=goal, goes_without=knows).plan()
    assert in_words(plan)[-1] == "cutting bread with knife"
