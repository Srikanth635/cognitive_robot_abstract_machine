"""
There is one way of filling, whatever the action is: also for one that the backend could
not fill before, and for one that did not exist when it was written.
"""

import ast
import inspect
from dataclasses import dataclass
from pathlib import Path

from kr_systems.coordinator import cram
from kr_systems import language_model_backend
import pytest
from .. import trial_kitchen
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import PropertiesExpert, WayName
from coraplex.robot_plans.actions.base import Action, SequentialAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.tool_based import WipingAction
from coraplex.robot_plans.actions.composite.transporting import MoveAndOpenAction
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.navigation import (
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.mixins import HasArmParameter, HasToolParameter
from kr_systems import Happening
from krrood.entity_query_language.factories import a
from kr_systems.language_model_backend import LanguageModelBackend
from kr_systems.language_model_backend.filling import Filling
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.world_description.world_entity import Body
from ..test_coordinator import small_scene
from kr_systems.careful_execution.what_happens import BOOK, HappeningsBook, fields_with_things, steps_in


@pytest.fixture(scope="module")
def kitchen():
    made = trial_kitchen.make("milk", "full_mug", "sponge", "plate")
    small_scene.pull_arms_in(robot=made.robot)
    return made


@pytest.fixture
def backend(kitchen):
    return LanguageModelBackend(
        robot=kitchen.robot, coordinator=Coordinator(experts=[PropertiesExpert()])
    )


@dataclass(eq=False, repr=False, kw_only=True)
class GoAndRub(SequentialAction):
    """
    Goes to something and rubs it.
    """

    go: NavigateAction
    turn: FaceAndLookAtAction
    rub: WipingAction

    def create_steps(self):
        return [self.go, self.turn, self.rub]


@dataclass(eq=False, repr=False, kw_only=True)
class DoAndRest(SequentialAction):
    """
    Does anything at all.
    """

    do: Action

    def create_steps(self):
        return [self.do]


@dataclass(eq=False, repr=False, kw_only=True)
class TapAction(SequentialAction, HasArmParameter, HasToolParameter):
    """
    Taps on something with something else. CRAM has no such action.
    """

    tapped: Body

    def create_steps(self):
        return []


def test_a_door_is_opened_by_its_handle(kitchen, backend):
    handle = kitchen.fridge.doors[0].handle
    grasp = a(GraspCandidate)(graspable=handle, grasp_pose=...)
    statement = a(MoveAndOpenAction)(open_container=a(OpenAction)(grasp_candidate=grasp))
    offered = [*backend.evaluate(expression=statement.limit(n=3))]
    assert offered and all(
        each.open_container.grasp_candidate.graspable is handle
        and isinstance(each.navigate, PathPlanningNavigateAction)
        for each in offered
    )
    (thought,) = backend.shared.thoughts
    names = {each.name for each in thought.one.step.ways}
    assert WayName.KEEP_AWAY_FROM_OTHERS in names
    assert WayName.KEEP_UPRIGHT not in names, "it stays where it is attached"


def test_going_there_is_filled_in_any_action_that_consists_of_others(kitchen, backend):
    rubbing = a(WipingAction)(
        tool=kitchen.made["sponge"], surface=kitchen.made["plate"].root
    )
    statement = a(GoAndRub)(rub=rubbing).limit(n=2)
    offered = [*backend.evaluate(expression=statement)]
    assert offered, backend.memory.stops
    plate = kitchen.made["plate"].root
    for each in offered:
        assert isinstance(each.go, PathPlanningNavigateAction)
        assert each.turn.look_at.look_target.reference_frame is plate


def test_going_there_is_filled_too_if_what_is_done_can_be_any_action(kitchen, backend):
    handle = kitchen.fridge.doors[0].handle
    grasp = a(GraspCandidate)(graspable=handle, grasp_pose=...)
    opening = a(MoveAndOpenAction)(open_container=a(OpenAction)(grasp_candidate=grasp))
    statement = a(DoAndRest)(do=opening).limit(n=2)
    (first, *_) = backend.evaluate(expression=statement)
    assert isinstance(first.do.navigate, PathPlanningNavigateAction)


def test_an_action_that_nobody_knew(kitchen, backend):
    milk, plate = kitchen.made["milk"], kitchen.made["plate"]
    statement = a(TapAction)(tool=milk, tapped=plate.root)
    filling = Filling.from_statement(statement=statement, robot=kitchen.robot)
    assert filling.thing is milk and Happening.HELD in filling.happens
    (offered, *_) = backend.evaluate(expression=statement.limit(n=1))
    assert offered.tool is milk and offered.tapped is plate.root
    (thought,) = backend.shared.thoughts
    minded = {each.words for each in thought.one.step.readings} | {
        each.words
        for each in thought.coordinator.experts[0].answer(
            topic="what to mind", step=thought.one.step
        )
    }
    assert any("spilled" in each for each in minded), "it is held, so it can spill"


def test_what_the_other_hand_holds_is_minded_too(kitchen, backend):
    world, mug = kitchen.world, kitchen.made["full_mug"].root
    parent, hand = mug.parent_connection.parent, kitchen.robot.right_arm
    with world.modify_world():
        world.move_branch(branch_root=mug, new_parent=hand.end_effector.tool_frame)
    try:
        grasp = a(GraspCandidate)(
            graspable=kitchen.fridge.doors[0].handle, grasp_pose=...
        )
        statement = a(OpenAction)(grasp_candidate=grasp, arm=kitchen.robot.left_arm)
        filling = Filling.from_statement(statement=statement, robot=kitchen.robot)
        one = filling.one_action(coordinator=backend.shared.coordinator)
        said = one.coordinator.experts[0].answer(topic="what to mind", step=one.step)
        assert any("mug" in each.words and "upright" in each.words for each in said)
    finally:
        with world.modify_world():
            world.move_branch(branch_root=mug, new_parent=parent)


# %% what happens in an action


def test_every_action_of_cram_is_in_the_book():
    known = {
        each
        for each in _all_below(Action)
        if each.__module__.startswith("coraplex.")
        and not inspect.isabstract(each)
        and fields_with_things(each)
        and not steps_in(each)
    }
    without = {each.__name__ for each in known if not BOOK.said_by(each).startswith("claude")}
    assert not without


def test_a_special_kind_of_an_action_counts_as_the_action():
    special = type("PutDownSomewhere", (PlaceAction,), {})
    assert BOOK.of(special) == BOOK.of(PlaceAction)


def test_without_a_model_the_types_of_the_fields_still_tell_something():
    empty = HappeningsBook(path=None)
    assert empty.to(OpenAction, "grasp_candidate") == {Happening.TAKEN}
    assert empty.to(PlaceAction, "graspable") == {Happening.HELD}


def _all_below(kind):
    for each in kind.__subclasses__():
        yield each
        yield from _all_below(each)


# %% nothing is named


SIMPLE = {
    each.__name__
    for each in _all_below(Action)
    if each.__module__.startswith("coraplex.") and fields_with_things(each)
}


@pytest.mark.parametrize(
    "file",
    [
        *Path(language_model_backend.__file__).parent.glob("*.py"),
        *(
            Path(cram.__file__).parent / name
            for name in (
                "systems/physics.py",
                "reaching/keeping_away.py",
                "systems/given.py",
                "systems/experts.py",
            )
        ),
    ],
    ids=lambda file: file.name,
)
def test_no_action_with_things_is_named(file):
    names = {
        each.id if isinstance(each, ast.Name) else each.attr
        for each in ast.walk(ast.parse(file.read_text()))
        if isinstance(each, ast.Name | ast.Attribute)
    }
    assert not names & SIMPLE
