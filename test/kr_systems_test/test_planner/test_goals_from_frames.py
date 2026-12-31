"""
Goals that the frames describe, written by a person or by a language model.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from coraplex.querying.predicates import GripperHolds
from kr_systems.models import Prepared, Recorded
from krrood.entity_query_language.core.variable import InstantiatedVariable
from krrood.entity_query_language.evaluation import ConditionEvaluation
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.digital_twin import Frames
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Bread,
    Cabinet,
    CounterTop,
    Cup,
    DiningTable,
    Knife,
    MilkCarton,
    Plate,
    SideTable,
    Sink,
    Spoon,
    Table,
)

from kr_systems.planner.execution.carrying_out import CoraplexCarrier, Reacher
from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.table_setting.goals import NotKnownHere, SetTable
from kr_systems.planner.goals.goals_from_frames import RoomStateInWorld
from kr_systems.planner.plans.planning import Planner
from kr_systems.planner.table_setting.settings import Position, SettingsFromFrames

from .test_reaching_any_goal import LinkingCarrier


def only(world, kind):
    """
    :return: The one thing of a kind.
    """
    (found,) = world.get_semantic_annotations_by_type(semantic_annotation_type=kind)
    return found


@pytest.fixture(autouse=True)
def hands(pr2) -> None:
    """
    A robot, since nobody else could do anything.
    """


@pytest.fixture
def goal_for(scene, settings):
    """
    Holds a word for the state of a room against the scene.
    """

    def goal(word: str, **fillers) -> RoomStateInWorld:
        return RoomStateInWorld.from_word(
            word=word, world=scene.world, known=settings.frames, fillers=fillers
        )

    return goal


@pytest.fixture
def after_breakfast(scene):
    """
    A cup, bread and milk on the dining table, with a sink, a countertop and a fridge.
    """
    scene.add_table(name="sink", annotation_type=Sink, size=(0.5, 0.5), x=-3)
    scene.add_table(name="counter", annotation_type=CounterTop, size=(0.6, 1), x=-5)
    scene.add_fridge()
    for name, kind, y in (("cup", Cup, 0), ("bread", Bread, 0.4)):
        scene.add_thing(name=name, annotation_type=kind, x=0, y=y, bottom=0.7)
    scene.add_thing(name="milk", annotation_type=MilkCarton, x=0, y=-0.4, bottom=0.7)
    only(scene.world, Cup).used = True
    return scene


def words(goal) -> list[str]:
    """
    :return: What the goal asks for and is not so.
    """
    return [str(each) for each in goal.missing()]


# %% what a rule asks for here


def test_each_thing_goes_where_its_kind_is_kept(after_breakfast, goal_for):
    assert words(goal_for("cleared")) == [
        "it is not so that cup is in a hand and cup is on sink",
        "it is not so that bread is in a hand and bread is on counter",
        "it is not so that milk is in a hand and milk is on fridge_shelf",
    ]


def test_goal_is_a_condition_over_the_digital_twin(after_breakfast, goal_for):
    cup, *_ = goal_for("cleared").missing()
    is_so = ConditionEvaluation.from_condition(condition=cup.expression, state=State())
    assert not is_so.is_satisfied
    used = {
        each._type_
        for each in cup.expression._descendants_
        if isinstance(each, InstantiatedVariable)
    }
    assert used == {GripperHolds, SupportedBy}


def test_what_nobody_noted_is_named_and_not_done(after_breakfast, goal_for):
    said = [str(each) for each in goal_for("cleared").not_known_here]
    assert "nobody can tell of cup whether target.broken == False" in said
    assert "nobody can tell of dining table whether target.clean == True" in said


def test_table_that_was_seen_dirty_has_to_become_clean(after_breakfast, goal_for):
    only(after_breakfast.world, DiningTable).clean = False
    assert "dining table is clean" in words(goal_for("cleared"))


def test_only_the_surface_that_was_meant_is_cleared(after_breakfast, goal_for):
    small = only(after_breakfast.world, SideTable)
    assert words(goal_for("cleared", place=small)) == []


def test_tidy_is_about_the_whole_room(after_breakfast, goal_for):
    after_breakfast.add_thing(name="loaf", annotation_type=Bread, x=3, y=0, bottom=0.7)
    assert "it is not so that loaf is in a hand and loaf is on counter" in words(
        goal_for("tidy")
    )


def test_shelf_in_a_fridge_is_no_home_for_dishes(after_breakfast, goal_for):
    after_breakfast.add_thing(
        name="plate", annotation_type=Plate, x=0.2, y=0, bottom=0.7
    )
    goal = goal_for("cleared")
    assert not any("plate is on" in each for each in words(goal))
    assert "nobody can tell of plate whether target.location == home" in [
        str(each) for each in goal.not_known_here
    ]


def test_state_that_nobody_knows_is_an_error_without_a_model(scene, goal_for):
    with pytest.raises(UnknownActionError):
        goal_for("festive")


# %% a plan for it


def test_plan_clears_the_table(after_breakfast, goal_for):
    plan = Planner(comparison=goal_for("cleared")).plan()
    assert [str(each.action) for each in plan.steps] == [
        "bring cup to sink",
        "bring bread to counter",
        "open fridge_door",
        "bring milk to fridge_shelf",
        "close fridge_door",
    ]


# %% goals that a language model described


RECORDED = Path(__file__).parent / "recorded_goals" / "haiku.json"


@pytest.fixture
def unlearned() -> Frames:
    """
    Frames of their own, so that no other test finds what is learned here.
    """
    return Frames()


def test_meal_that_no_frame_is_about_is_described_and_planned(
    scene, unlearned, dining_table
):
    settings = SettingsFromFrames(frames=unlearned, model=Recorded(path=RECORDED))
    scene.add_table(name="shelf", annotation_type=Table, size=(0.8, 0.5), x=-3)
    for name, kind, y in (("bowl", Bowl, 0.15), ("spoon", Spoon, -0.15)):
        scene.add_thing(name=name, annotation_type=kind, x=-3, y=y, bottom=0.7)
    goal = SetTable(people=1, table=dining_table, meal="soup")
    comparison = Comparison(goal=goal, settings=settings)
    plan = Planner(comparison=comparison).plan()
    assert [str(each.action) for each in plan.steps] == [
        "bring bowl to seat 1, middle",
        "bring spoon to seat 1, right",
    ]


def test_state_that_no_frame_is_about_is_described_and_planned(scene, unlearned):
    scene.add_table(name="cabinet", annotation_type=Cabinet, size=(0.8, 0.5), x=-3)
    knife = scene.add_thing(name="knife", annotation_type=Knife, x=0, y=0, bottom=0.7)
    spoon = scene.add_thing(name="spoon", annotation_type=Spoon, x=0, y=1, bottom=0.7)
    knife.within_reach, spoon.within_reach = True, False
    goal = RoomStateInWorld.from_word(
        word="childproof",
        world=scene.world,
        known=unlearned,
        model=Recorded(path=RECORDED),
    )
    plan = Planner(comparison=goal).plan()
    assert [str(each.action) for each in plan.steps] == ["bring knife to cabinet"]


def test_what_a_new_meal_leaves_unclear_is_named(unlearned, dining_table):
    feast = {
        "occasion": "feast",
        "summary": "A feast.",
        "setting": [
            {"where": "center", "kind": "Plate"},
            {"where": "back middle", "kind": "Cup"},
            {"where": "on the lap", "kind": "Napkin"},
            {"where": "right", "kind": "Goblet"},
        ],
        "shared": [],
        "traits": [],
    }
    model = Prepared(answers={"TableContract: a table for feast": feast})
    settings = SettingsFromFrames(frames=unlearned, model=model)
    goal = SetTable(people=1, table=dining_table, meal="feast")
    comparison = Comparison(goal=goal, settings=settings)
    assert [str(each) for each in comparison.wanted] == [
        "Plate at seat 1, middle",
        "Cup at seat 1, back middle",
    ]
    assert comparison.not_known_here == (
        NotKnownHere(frame_name="Goblet", seat=1),
        NotKnownHere(frame_name="Napkin", seat=1, position="on the lap"),
    )
    spots = comparison.layout.seat_areas.areas
    assert spots[Position.BACK_MIDDLE].min_x >= spots[Position.MIDDLE].max_x


# %% carrying it out


def test_table_is_cleared(after_breakfast, unlearned, pr2):
    carrier = LinkingCarrier()
    carrier.robot = CoraplexCarrier(robot=pr2)
    reacher = Reacher.from_known(frames=unlearned, carrier=carrier)
    report = reacher.reach_state(word="cleared", world=after_breakfast.world)
    assert report.reached_goal
    assert carrier.asked == [
        "bring cup to sink",
        "bring bread to counter",
        "open fridge_door",
        "bring milk to fridge_shelf",
        "close fridge_door",
    ]
    assert report.not_known_here
