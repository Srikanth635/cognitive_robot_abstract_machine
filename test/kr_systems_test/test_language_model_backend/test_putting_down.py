"""
Putting something down with an open place: the backend decides as the coordinator does,
and offers it as the other backends of KRROOD do.
"""

import itertools
import shutil

from kr_systems import coordinator_sdt
import pytest
from kr_systems.coordinator_oo import Coordinator
from coraplex.robot_plans.actions.core.placing import PlaceAction
from kr_systems.knowledge_core import Prepared
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.language_model_backend import Basis, LanguageModelBackend, StopReason

from ..test_coordinator_oo import small_scene
from ..test_coordinator_oo.test_with_the_kitchen import RECORDED

FRIDGE = "Fridge cabinet3"


@pytest.fixture(scope="module")
def kitchen():
    return small_scene.make()


@pytest.fixture
def coordinator(kitchen, tmp_path):
    shutil.copytree(RECORDED, tmp_path, dirs_exist_ok=True)
    return Coordinator(
        experts=coordinator_sdt.all_five(kitchen.world, "kitchen", keep=tmp_path),
        memory=tmp_path / "coordinator.json",
    )


@pytest.fixture
def backend(kitchen, coordinator):
    return LanguageModelBackend(
        robot=kitchen.robot, coordinator=coordinator, model=Prepared(answers={})
    )


def first(backend, statement, amount=3):
    return [*itertools.islice(backend.evaluate(expression=statement), amount)]


def test_it_decides_as_the_coordinator_does(kitchen, coordinator, backend):
    alone = coordinator_sdt.PuttingAway(
        coordinator=coordinator,
        context=kitchen.context,
        graspable=kitchen.milk,
        arm=kitchen.arm,
        intention="Put the milk away",
    )
    with coordinator.asking(Prepared(answers={})):
        alone.step.prepare()
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    (offered, *_) = first(backend, statement)
    (thought,) = backend.shared.thoughts
    assert thought.ranked[0].value == alone.step.decisions["goal_pose"].value == FRIDGE
    speed = alone.step.decisions["placing_cruise_linear_velocity"].number
    assert offered.placing_cruise_linear_velocity == speed
    assert offered.graspable is kitchen.milk and offered.arm is kitchen.arm


def test_what_is_behind_a_shut_door_is_passed_over(kitchen, backend):
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    offered = first(backend, statement)
    (thought,) = backend.shared.thoughts
    values = backend.memory.values_of(action=offered[-1])
    assert values["goal_pose"].decision.chosen.name.startswith("CounterTop")
    assert FRIDGE in thought.one.places.skipped


def test_every_value_says_what_it_rests_on(kitchen, backend):
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    (offered,) = first(backend, statement, amount=1)
    values = backend.memory.values_of(action=offered)
    assert values["graspable"].basis is values["arm"].basis is Basis.GIVEN
    assert values["placing_cruise_linear_velocity"].basis in (
        Basis.OPEN_HYPOTHESIS,
        Basis.SUPPORTED_HYPOTHESIS,
    )
    assert values["goal_pose"].because


def test_only_what_the_plan_lists_is_offered(kitchen, backend):
    here = kitchen.milk.root.global_transform.to_np()[:3, 3]
    poses = [
        Pose3Dimensional.from_xyz_rpy(
            x=here[0], y=here[1] + dy, z=here[2], reference_frame=kitchen.world.root
        )
        for dy in (0.0, 0.2)
    ]
    statement = a(PlaceAction)(
        graspable=kitchen.milk,
        arm=kitchen.arm,
        goal_pose=variable(Pose3Dimensional, domain=poses),
    )
    offered = [*backend.evaluate(expression=statement)]
    assert [each.goal_pose for each in offered] == poses
    goal = backend.memory.values_of(action=offered[0])["goal_pose"]
    assert goal.decision.chosen.name == "CounterTop island_countertop"


def test_a_condition_of_the_plan_holds(kitchen, backend):
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    least = 2.0
    offered = statement.where(statement._variable_.goal_pose.x > least)
    found = first(backend, offered)
    assert found and all(each.goal_pose.x > least for each in found)


def test_a_limit_is_shared_by_the_options(kitchen, backend):
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    offered = [*backend.evaluate(expression=statement.limit(n=6))]
    assert 0 < len(offered) <= 6
    chosen = {
        backend.shared.thoughts[0].one.places.option_behind(pose=each.goal_pose).name
        for each in offered
    }
    assert len(chosen) > 1
    assert backend.memory.stops[-1].reason is StopReason.ALL_TRIED


def test_without_a_model_or_a_memory_it_stops_and_says_so(kitchen):
    backend = LanguageModelBackend(
        robot=kitchen.robot, coordinator=Coordinator(experts=[])
    )
    statement = a(PlaceAction)(graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...)
    assert not [*backend.evaluate(expression=statement)]
    assert backend.memory.stops[-1].reason is StopReason.NOBODY_CAN_FILL
