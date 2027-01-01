from __future__ import annotations

import numpy as np
import pytest
import trimesh
from krrood.entity_query_language.factories import entity, variable
from krrood.entity_query_language.predicate import HasType
from kr_systems.knowledge_systems.frames.digital_twin import (
    BreadBasket,
    Glass,
    JamJar,
    Jug,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Fork,
    Fridge,
    Knife,
    MilkCarton,
    Plate,
    Spoon,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world_description.geometry import Scale
from kr_systems.world.world_agent import IsOpen

from kr_systems.planner.execution.carrying_out import TableSetter
from kr_systems.planner.table_setting.goals import BreakfastTable, SetTable
from kr_systems.planner.goals.needs import PartIsOpen
from kr_systems.planner.execution.places import PlacesInSpot
from kr_systems.planner.plans.planning import Attempt, Plan, PlannedStep, Planner

from .carriers import InstantCarrier, set_open
from .scene import Scene


@pytest.fixture(autouse=True)
def hands(pr2) -> None:
    """
    A robot, since nobody else could bring anything.
    """


def add_things(scene: Scene, people: int, *kinds: type) -> None:
    """
    Put one thing of each kind for each person beside the table, and name them after
    their kind and number.
    """
    for column, kind in enumerate(kinds):
        for number in range(1, people + 1):
            scene.add_thing(
                name=f"{kind.__name__} {number}",
                annotation_type=kind,
                x=1.5 + 0.3 * number,
                y=0.3 * column,
            )


@pytest.fixture
def breakfast_things(scene) -> None:
    """
    Everything for a breakfast for two, beside the table.
    """
    add_things(scene, 2, Plate, Knife, Spoon, Cup)
    add_things(scene, 1, MilkCarton, BreadBasket, JamJar)


def in_words(plan: Plan) -> list[str]:
    """
    :return: The steps of a plan.
    """
    return [str(step) for step in plan.steps]


# %% planning


def test_empty_table(breakfast, breakfast_things):
    plan = Planner(comparison=breakfast(2)).plan()
    assert in_words(plan) == [
        # What is further in on the table comes first.
        "bring MilkCarton 1 to middle of the table",
        "bring BreadBasket 1 to middle of the table",
        "bring JamJar 1 to middle of the table",
        "bring Cup 1 to seat 1, back right",
        "bring Cup 2 to seat 2, back right",
        "bring Plate 1 to seat 1, middle",
        "bring Knife 1 to seat 1, right",
        "bring Spoon 1 to seat 1, far right",
        "bring Plate 2 to seat 2, middle",
        "bring Knife 2 to seat 2, right",
        "bring Spoon 2 to seat 2, far right",
    ]
    assert plan.reaches_goal


def test_planning_moves_nothing(scene, breakfast, breakfast_things):
    before = {
        body: body.global_transform.to_np().tolist()
        for body in scene.world.bodies_with_collision
    }
    Planner(comparison=breakfast(2)).plan()
    after = {
        body: body.global_transform.to_np().tolist()
        for body in scene.world.bodies_with_collision
    }
    assert before == after


def test_half_set_table(scene, breakfast, breakfast_things):
    for want in breakfast(2).wanted[:5]:
        scene.put_at(want=want)
    plan = Planner(comparison=breakfast(2)).plan()
    assert in_words(plan)[3:] == [
        "bring Cup 1 to seat 2, back right",
        "bring Knife 1 to seat 2, right",
        "bring Spoon 1 to seat 2, far right",
    ]
    assert len(plan.steps) == 6


def test_swapped_cutlery_is_sorted_out(scene, breakfast):
    plate, knife, spoon, cup = breakfast(1).wanted[:4]
    scene.put_at(want=plate)
    scene.put_at(want=knife, annotation_type=Spoon, name="the spoon")
    scene.put_at(want=spoon, annotation_type=Knife, name="the knife")
    scene.put_at(want=cup)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == [
        "bring the spoon to middle of the table, to make room for "
        "Knife at seat 1, right",
        "bring the knife to seat 1, right",
        "bring the spoon to seat 1, far right",
    ]


def test_something_else_in_the_way(scene, breakfast):
    plate = breakfast(1).wanted[0]
    scene.put_at(want=plate, annotation_type=Jug, name="the jug", aside=0.11)
    add_things(scene, 1, Plate)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == [
        "bring the jug to middle of the table, to make room for "
        "Plate at seat 1, middle",
        "bring Plate 1 to seat 1, middle",
    ]


def test_missing_things_are_named(scene, breakfast):
    add_things(scene, 1, Plate, Knife)
    plan = Planner(comparison=breakfast(1)).plan()
    assert len(plan.steps) == 2
    assert not plan.reaches_goal
    assert [str(want) for want in plan.not_available] == [
        "MilkCarton at middle of the table",
        "BreadBasket at middle of the table",
        "JamJar at middle of the table",
        "Cup at seat 1, back right",
        "Spoon at seat 1, far right",
    ]


def test_cup_before_glass_and_glass_before_nothing(scene, breakfast):
    add_things(scene, 1, Glass, Cup)
    plan = Planner(comparison=breakfast(2)).plan()
    assert in_words(plan) == [
        "bring Cup 1 to seat 1, back right",
        "bring Glass 1 to seat 2, back right",
    ]


def test_things_on_the_table_first(scene, breakfast):
    add_things(scene, 1, Spoon)
    milk_wanted = breakfast(1).wanted[-3]
    scene.put_at(want=milk_wanted, annotation_type=Spoon, name="near spoon", aside=0.7)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == ["bring near spoon to seat 1, far right"]


def test_what_was_tried_is_not_planned_again(scene, breakfast):
    add_things(scene, 2, Plate)
    comparison = breakfast(1)
    first = comparison.graspable_things[0]
    tried = [Attempt(thing=first, spot=comparison.wanted[0].spot)]
    plan = Planner(comparison=comparison, tried=tried).plan()
    assert in_words(plan) == ["bring Plate 2 to seat 1, middle"]


def test_steps_can_be_asked_for(breakfast, breakfast_things):
    plan = Planner(comparison=breakfast(2)).plan()
    step = variable(PlannedStep, domain=plan.steps)
    query = entity(step).where(step.fulfils.seat == 1, step.fulfils.usual_type == Cup)
    assert [str(each) for each in query.tolist()] == [
        "bring Cup 1 to seat 1, back right"
    ]


# %% where things are put down


def test_cutlery_points_to_the_middle(scene, breakfast):
    knife = scene.add_thing(name="knife", annotation_type=Knife, x=2.0, y=0.0)
    comparison = breakfast(1)
    (step,) = Planner(comparison=comparison).plan().steps
    action = step.action
    (place,) = PlacesInSpot(comparison=comparison).places(
        thing=action.thing, spot=action.spot
    )
    (pose,) = place.poses
    assert pose.reference_frame is comparison.wanted[1].spot.root
    np.testing.assert_allclose(
        pose.to_np(),
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.007], [0, 0, 0, 1]],
        atol=1e-9,
    )
    assert action.thing is knife


def test_plate_may_be_turned(scene, breakfast):
    plate = scene.add_thing(name="plate", annotation_type=Plate, x=2.0, y=0.0)
    comparison = breakfast(1)
    spot = comparison.wanted[0].spot
    (place,) = PlacesInSpot(comparison=comparison).places(thing=plate, spot=spot)
    assert len(place.poses) == 24


def test_lengthwise_modelled_cutlery_is_turned(scene, breakfast):
    fork = SemanticAnnotationWithRootSpecification(
        name="fork",
        semantic_annotation_type=Fork,
        root_specification=BodySpecification.box(
            name="fork", scale=Scale(x=0.02, y=0.2, z=0.01)
        ),
    ).spawn(world=scene.world)
    comparison = breakfast(1)
    spot = comparison.wanted[1].spot
    (place,) = PlacesInSpot(comparison=comparison).places(thing=fork, spot=spot)
    np.testing.assert_allclose(
        place.poses[0].to_np()[:3, 0], [0.0, 1.0, 0.0], atol=1e-9
    )


def test_a_thing_keeps_away_from_what_reaches_into_its_spot(scene, breakfast):
    cup_wanted = breakfast(1).wanted[3]
    cup = scene.add_thing(name="cup", annotation_type=Cup, x=2.0, y=0.0)

    def offset() -> tuple[float, float]:
        comparison = breakfast(1)
        (place,) = PlacesInSpot(comparison=comparison).places(
            thing=cup, spot=comparison.wanted[3].spot
        )
        return tuple(place.first_pose.to_np()[:2, 3])

    # It leaves some room for the cutlery that is still to come in front of it.
    assert offset() == pytest.approx((0.01, 0), abs=1e-9)
    in_the_way = {"annotation_type": Knife, "name": "knife", "away": -0.1}
    knife = scene.put_at(want=cup_wanted, **in_the_way)
    x, y = offset()
    there = scene.put_at(want=cup_wanted, name="cup in place", away=x, aside=y)
    one, other = (
        trimesh.transform_points(
            each.root.combined_mesh.bounds, each.root.global_transform.to_np()
        )[:, :2]
        for each in (there, knife)
    )
    apart = np.maximum(
        one.min(axis=0) - other.max(axis=0), other.min(axis=0) - one.max(axis=0)
    )
    # In the middle they would touch, and the spot has no more room than this.
    assert np.hypot(*np.maximum(apart, 0)) == pytest.approx(0.015, abs=0.002)
    comparison = breakfast(1)
    assert comparison.is_in_spot(thing=there, spot=comparison.wanted[3].spot)


def test_shared_things_keep_away_from_the_seats(scene, breakfast):
    basket = scene.add_thing(name="basket", annotation_type=BreadBasket, x=2.0, y=0.0)
    comparison = breakfast(2)
    in_spots = PlacesInSpot(comparison=comparison)
    half_size = basket.root.combined_mesh.extents[:2].max() / 2
    table = comparison.goal.table.root
    spots = [
        spot.root.area.bounding_box_collection_in_frame(
            reference_frame=table
        ).bounding_box()
        for spot in comparison.layout.spots_at_seats.values()
    ]
    for _ in range(5):
        for place in in_spots.places(thing=basket, spot=comparison.layout.shared_spot):
            x, y = place.first_pose.to_np()[:2, 3]
            for box in spots:
                beside = (
                    max(box.min_x - x, x - box.max_x) - half_size,
                    max(box.min_y - y, y - box.max_y) - half_size,
                )
                assert max(beside) >= in_spots.least_gap - 1e-6


def test_no_place_on_a_full_table(scene, breakfast):
    milk_wanted = breakfast(1).wanted[-3]
    milk = scene.add_thing(name="milk", annotation_type=MilkCarton, x=2.0, y=0.0)
    for away in np.arange(-0.4, 0.41, 0.1):
        for aside in np.arange(-0.8, 0.81, 0.1):
            scene.put_at(
                want=milk_wanted,
                annotation_type=Fork,
                name=f"fork {away:.1f} {aside:.1f}",
                away=away,
                aside=aside,
            )
    comparison = breakfast(1)
    places = PlacesInSpot(comparison=comparison).places(
        thing=milk, spot=comparison.layout.shared_spot
    )
    assert places == []


# %% carrying plans out


@pytest.mark.parametrize(
    "goal_type, at_seats, shared",
    [
        (BreakfastTable, (Plate, Knife, Spoon, Cup), (MilkCarton, BreadBasket, JamJar)),
        (SetTable, (Plate, Fork, Knife, Glass), (Jug, BreadBasket)),
    ],
)
@pytest.mark.parametrize("people", [1, 2, 4])
def test_goal_is_reached(
    scene, settings, dining_table, goal_type, at_seats, shared, people
):
    add_things(scene, people, *at_seats)
    add_things(scene, 1, *shared)
    goal = goal_type(people=people, table=dining_table)
    report = TableSetter(settings=settings, carrier=InstantCarrier()).reach(goal=goal)
    assert report.reached_goal
    assert len(report.done) == len(at_seats) * people + len(shared)
    assert all(each.succeeded for each in report.done)


def test_set_table_needs_nothing(scene, settings, dining_table, breakfast_things):
    goal = BreakfastTable(people=2, table=dining_table)
    setter = TableSetter(settings=settings, carrier=InstantCarrier())
    setter.reach(goal=goal)
    assert setter.reach(goal=goal).done == ()


def test_another_thing_after_a_failure(scene, settings, dining_table):
    add_things(scene, 2, Plate)
    heavy = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Plate
    )[0]
    carrier = InstantCarrier(too_heavy=[heavy])
    goal = BreakfastTable(people=1, table=dining_table)
    report = TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    assert carrier.asked == [
        "bring Plate 1 to seat 1, middle",
        "bring Plate 2 to seat 1, middle",
    ]
    assert [each.succeeded for each in report.done] == [False, True]
    assert not report.reached_goal


def test_nothing_is_tried_twice(scene, settings, dining_table):
    plate = scene.add_thing(name="plate", annotation_type=Plate, x=2.0, y=0.0)
    carrier = InstantCarrier(too_heavy=[plate])
    goal = BreakfastTable(people=2, table=dining_table)
    TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    assert carrier.asked == [
        "bring plate to seat 1, middle",
        "bring plate to seat 2, middle",
    ]


# %% things behind a shut door


@pytest.fixture
def fridge(scene) -> Fridge:
    """
    A shut fridge beside the table.
    """
    return scene.add_fridge()


@pytest.fixture
def milk(scene, fridge) -> MilkCarton:
    """
    Milk on its shelf.
    """
    return scene.put_into(fridge=fridge, name="milk", annotation_type=MilkCarton)


def test_fridge_is_opened_for_the_milk_and_shut_again(breakfast, milk):
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == [
        "open fridge_door, to take milk",
        "bring milk to middle of the table",
        "close fridge_door",
    ]


def test_fridge_is_opened_once_for_two_things(scene, breakfast, fridge, milk):
    jam = scene.put_into(fridge=fridge, name="jam", annotation_type=JamJar)
    scene.move(thing=jam, x=0.0, y=0.15)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == [
        "open fridge_door, to take milk",
        "bring milk to middle of the table",
        "bring jam to middle of the table",
        "close fridge_door",
    ]


def test_fridge_that_stands_open_is_left_open(breakfast, fridge, milk):
    set_open(part=fridge.doors[0], is_open=True)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == ["bring milk to middle of the table"]


def test_what_stands_in_the_open_is_taken_first(scene, breakfast, milk):
    scene.add_thing(name="other milk", annotation_type=MilkCarton, x=2.0, y=0.0)
    plan = Planner(comparison=breakfast(1)).plan()
    assert in_words(plan) == ["bring other milk to middle of the table"]


def test_steps_say_why_they_are_needed(breakfast, milk):
    plan = Planner(comparison=breakfast(1)).plan()
    step = variable(PlannedStep, domain=plan.steps)
    query = entity(step).where(HasType(variable=step.provides, types_=PartIsOpen))
    (opening,) = query.tolist()
    assert str(opening.provides) == "fridge_door is open"
    assert str(opening.needed_by) == "take milk"
    assert opening.provides.found_in == "TakingOut"
    assert opening.provides.brought_about_by == "OpeningFurniture"
    assert not opening.provides.is_hypothesis


def test_fridge_is_opened_and_shut_when_carried_out(
    scene, settings, dining_table, fridge, milk
):
    carrier = InstantCarrier()
    goal = BreakfastTable(people=1, table=dining_table)
    report = TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    assert carrier.asked == [
        "open fridge_door",
        "bring milk to middle of the table",
        "close fridge_door",
    ]
    assert all(each.succeeded for each in report.done)
    assert not IsOpen(part=fridge.doors[0])()


def test_door_that_is_stuck_is_tried_once(settings, dining_table, fridge, milk):
    carrier = InstantCarrier(stuck=[fridge.doors[0]])
    goal = BreakfastTable(people=1, table=dining_table)
    report = TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    assert carrier.asked == ["open fridge_door"]
    assert "MilkCarton at middle of the table" in map(str, report.still_missing)
    assert [str(each) for each in report.not_met] == ["fridge_door is open"]


def test_fridge_is_shut_even_if_the_milk_was_too_heavy(
    settings, dining_table, fridge, milk
):
    carrier = InstantCarrier(too_heavy=[milk])
    goal = BreakfastTable(people=1, table=dining_table)
    TableSetter(settings=settings, carrier=carrier).reach(goal=goal)
    assert carrier.asked == [
        "open fridge_door",
        "bring milk to middle of the table",
        "close fridge_door",
    ]
