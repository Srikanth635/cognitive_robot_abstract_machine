"""
What the frames say that an action needs, and what becomes of what a model said.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from kr_systems import Prepared, Recorded, Standing
from krrood.entity_query_language.factories import entity, variable
from krrood.planning.state import State
from kr_systems.knowledge_systems.frames.digital_twin import Frames
from semantic_digital_twin.semantic_annotations.semantic_annotations import MilkCarton
from typing_extensions import Any

from kr_systems.planner.plans.backwards import BackwardSearch, Way
from kr_systems.planner.execution.carrying_out import TableSetter
from kr_systems.planner.table_setting.goals import BreakfastTable
from kr_systems.planner.goals.needs import IsHeld, Need
from kr_systems.planner.goals.needs_from_frames import NeedsFromFrames
from kr_systems.planner.plans.repertoire import Repertoire
from kr_systems.planner.plans.shut_away import PartsBefore
from kr_systems.planner.plans.surroundings import Surroundings

from .carriers import InstantCarrier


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


@pytest.fixture
def way_with(pr2, scene, dining_table, milk) -> Callable[[NeedsFromFrames], Any]:
    """
    Looks for the way to the milk in the hand, with what some frames say.
    """

    def look(needs: NeedsFromFrames) -> tuple[BackwardSearch, Way | None]:
        before = PartsBefore(world=scene.world)
        room = Surroundings(world=scene.world, frames=needs.frames, before=before)
        search = BackwardSearch(
            repertoire=Repertoire(room=room, from_frames=needs, asides=(dining_table,))
        )
        held = IsHeld(thing=milk, hand=room.hands[0])
        return search, search.way_to(needs=(held,), state=State())

    return look


def test_frames_say_that_the_door_has_to_be_open(way_with):
    _, way = way_with(NeedsFromFrames(frames=Frames()))
    opening, taking = way.steps
    assert [str(opening.action), str(taking.action)] == [
        "open fridge_door",
        "take milk",
    ]
    assert opening.provides.found_in == "TakingOut"
    assert opening.provides.brought_about_by == "OpeningFurniture"
    assert opening.action.frame.name == "OpeningFurniture"
    assert not opening.provides.is_hypothesis


def test_the_door_can_be_asked_for_in_eql(way_with):
    _, way = way_with(NeedsFromFrames(frames=Frames()))
    need = variable(Need, domain=way.steps[-1].action.needs())
    query = entity(need).where(need.brought_about_by == "OpeningFurniture")
    assert [str(each) for each in query.tolist()] == ["fridge_door is open"]


def test_what_the_twin_cannot_check_is_named(scene, way_with, milk):
    scene.move(thing=milk, x=0, y=-4, z=0.5)
    _, way = way_with(NeedsFromFrames(frames=Frames()))
    (taking,) = way.steps
    assert taking.action.frame.name == "PickingUp"
    assert [each.words for each in taking.action.not_checked] == [
        "the robot can lift the target"
    ]


# %% something that the frames know no action for


RECORDED = Path(__file__).parent / "recorded_needs" / "holding.json"
"""
What Claude Haiku 5.5 said of how a thing gets into the hand, when the frames knew no
action for that.
"""


@pytest.fixture
def frames_without_taking() -> Frames:
    """
    The frames of a household, where nobody has written down how to take anything.
    """
    knowledge = Frames().knowledge
    for name in ("TakingOut", "PickingUp"):
        del knowledge._classes._actions[name]
        knowledge.learned_actions.pop(name, None)
    return Frames(knowledge=knowledge)


def haiku() -> Recorded:
    """
    :return: The answers of the model.
    """
    recorded = Recorded(path=RECORDED)
    recorded.name = "claude-haiku-5-5"
    return recorded


def saying(*conditions: str) -> Prepared:
    """
    :param conditions: What a model says that taking something needs, instead of what
        Haiku said.
    """
    (each,) = json.loads(RECORDED.read_text()).values()
    answer = json.loads(json.dumps(each["answer"]))
    action = answer["actions"][-1]
    action["expectations"] = [
        {"condition": each, "sentence": each, "otherwise": None} for each in conditions
    ]
    named = {each.partition(" ")[0] for each in conditions}
    for moment in ("before", "after"):
        action[moment] = [each for each in action[moment] if each["slot"] not in named]
    return Prepared(answers={each["subject"]: answer})


def test_nobody_is_asked_without_a_model(way_with, frames_without_taking):
    search, way = way_with(NeedsFromFrames(frames=frames_without_taking))
    assert way is None
    assert "milk is in PR2LeftGripper" in map(str, search.cannot_be_met)


def test_model_says_how_a_thing_is_taken(way_with, frames_without_taking):
    _, way = way_with(NeedsFromFrames(frames=frames_without_taking, model=haiku()))
    opening, taking = way.steps
    assert [str(opening.action), str(taking.action)] == [
        "open fridge_door",
        "take milk",
    ]
    assert taking.action.said_by == "claude-haiku-5-5"
    assert opening.action.said_by is None
    assert not opening.provides.is_hypothesis
    assert any(each.is_hypothesis for each in taking.action.needs())


def test_wrong_word_of_a_model_does_not_stop_the_robot(
    pr2, settings, dining_table, frames_without_taking, fridge, milk
):
    settings = replace(settings, frames=frames_without_taking)
    carrier = InstantCarrier()
    place = place_role(name="open")
    setter = TableSetter(
        settings=settings, carrier=carrier, model=saying(f"{place} == False")
    )
    report = setter.reach(goal=BreakfastTable(people=1, table=dining_table))
    assert carrier.asked == [
        "open fridge_door",
        "bring milk to middle of the table",
        "close fridge_door",
    ]
    (bringing,) = [each.step for each in report.done if each.step.went_without]
    (wrong,) = bringing.went_without
    assert str(wrong) == "fridge_door is shut"
    assert wrong.is_hypothesis
    assert wrong.standing is Standing.DISAGREED
    take = bringing.action.take
    assert "fridge_door is shut" not in map(
        str, setter.from_frames.needs_of(action=take)
    )


def place_role(*, name: str) -> str:
    """
    :return: The slot with a name of the place that Haiku said a thing is taken from.
    """
    (each,) = json.loads(RECORDED.read_text()).values()
    roles = each["answer"]["actions"][-1]["roles"]
    return next(f"{role['name']}.{name}" for role in roles if role["kind"] == "Surface")


def test_what_a_model_says_and_the_twin_cannot_check_is_only_named(
    way_with, frames_without_taking
):
    needs = NeedsFromFrames(
        frames=frames_without_taking, model=saying("target.broken == False")
    )
    _, way = way_with(needs)
    assert "target.broken == False" in [
        each.words for each in way.steps[-1].action.not_checked
    ]
