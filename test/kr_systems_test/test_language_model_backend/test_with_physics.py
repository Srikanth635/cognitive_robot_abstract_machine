"""
What the physics system works out reaches the action that is offered, and says what it
rests on.
"""

import copy
import json
import shutil

from kr_systems import coordinator_sdt
import pytest
from kr_systems.coordinator_oo import Coordinator, IfSystemBreaks
from kr_systems.coordinator_sdt import (
    CausesExpert,
    PhysicsGuard,
    PhysicsTopic,
    PropertiesExpert,
    SpeedField,
    WayName,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from cramph.composites import Sequence
from kr_systems.knowledge_core import Learned, Prepared
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.language_model_backend import Basis, LanguageModelBackend, StopReason
from kr_systems.language_model_backend.filling import Filling
from kr_systems.physics_oo.system import KeptSort, KnowledgeFile
from kr_systems.physics_oo.things import TraitName

from .. import trial_kitchen
from ..test_coordinator_oo import small_scene
from ..test_coordinator_oo.test_with_the_kitchen import RECORDED


@pytest.fixture(scope="module")
def kitchen():
    return small_scene.make()


@pytest.fixture
def guard(tmp_path):
    """
    Knows from a model that such a carton bears hardly any landing.
    """
    shutil.copytree(RECORDED, tmp_path, dirs_exist_ok=True)
    library = json.loads(KnowledgeFile.LIBRARY.value.read_text())
    answer = copy.deepcopy(library[KeptSort.ESTIMATES]["milk carton"]["answer"])
    answer[TraitName.BEARABLE_LANDING_SPEED] |= {"low": 0.045, "high": 0.09}
    kept = Learned(tmp_path / "physics.json", sorts=tuple(KeptSort))
    kept.note(KeptSort.ESTIMATES, "MilkCarton", answer, "a model")
    guard = PhysicsGuard.keeping_in(folder=tmp_path, switched_on=PhysicsTopic)
    guard.slowest = 0.01  # the recorded answer of the model is 0.05 already
    return guard


@pytest.fixture
def lowering(kitchen, guard, tmp_path):
    """
    :return: Has the milk put down, and gives what is behind the values of that.
    """

    def offered():
        coordinator = Coordinator(
            experts=coordinator_sdt.all_five(kitchen.world, "kitchen", keep=tmp_path),
            guards=[guard],
            memory=tmp_path / "coordinator.json",
        )
        backend = LanguageModelBackend(
            robot=kitchen.robot, coordinator=coordinator, model=Prepared(answers={})
        )
        statement = a(PlaceAction)(
            graspable=kitchen.milk, arm=kitchen.arm, goal_pose=...
        )
        action = next(iter(backend.evaluate(expression=statement)))
        return action, backend.memory.values_of(action=action)

    return offered


def test_the_bound_stands_in_the_action_and_is_a_hypothesis(lowering):
    action, values = lowering()
    assert action.placing_cruise_linear_velocity == pytest.approx(0.03)
    speed = values[SpeedField.LOWER]
    assert speed.basis is Basis.OPEN_HYPOTHESIS and "physics" in speed.because


def test_what_was_measured_is_no_hypothesis(kitchen, guard, lowering):
    guard.system.observe(
        thing=kitchen.milk,
        trait_name=TraitName.BEARABLE_LANDING_SPEED,
        observed=0.045,
        source="a drop test",
    )
    _, values = lowering()
    speed = values[SpeedField.LOWER]
    assert speed.basis is Basis.KNOWN


def test_the_way_that_it_needs_is_added(lowering):
    _, values = lowering()
    assert values[WayName.LET_GO_ONLY_ON_CONTACT].value is True


def test_what_stands_beside_the_listed_places_is_found():
    kitchen = small_scene.make(with_vase=True)
    beside, far_away = (
        Pose3Dimensional.from_xyz_rpy(
            x=2.45, y=y, z=1.0, reference_frame=kitchen.world.root
        )
        for y in (2.2, 8.0)
    )

    def found(pose):
        listed = variable(Pose3Dimensional, domain=[pose])
        statement = a(PlaceAction)(
            graspable=kitchen.milk, arm=kitchen.arm, goal_pose=listed
        )
        filling = Filling.from_statement(statement=statement, robot=kitchen.robot)
        return filling.beside_the_places()

    assert found(beside) == [kitchen.vase] and found(far_away) == []


# %% if a system breaks


def breaking(monkeypatch, owner, name):
    """
    Has something break whenever it is used.
    """

    def broken(*_, **__):
        raise RuntimeError("the file is gone")

    monkeypatch.setattr(owner, name, broken)


def test_without_physics_it_is_lowered_no_faster_and_the_risk_is_not_known(
    guard, lowering, monkeypatch
):
    breaking(monkeypatch, guard.system, "forecast")
    action, values = lowering()
    assert action.placing_cruise_linear_velocity <= 0.03
    speed = values[SpeedField.LOWER]
    assert speed.basis is Basis.PRECAUTION and not speed.is_risk_known


def test_without_any_warning_system_it_is_still_kept_away_from_others(
    guard, lowering, monkeypatch
):
    breaking(monkeypatch, guard.system, "forecast")
    for expert in (PropertiesExpert, CausesExpert):
        breaking(monkeypatch, expert, "answer")
    action, values = lowering()
    assert action.placing_cruise_linear_velocity <= 0.03
    assert action.transport_cruise_linear_velocity <= 0.05
    for name in (WayName.KEEP_AWAY_FROM_OTHERS, WayName.LET_GO_ONLY_ON_CONTACT):
        assert values[name].value is True and not values[name].is_risk_known


def test_the_backend_stops_if_the_coordinator_is_to_hold_still(
    kitchen, guard, monkeypatch
):
    breaking(monkeypatch, guard.system, "forecast")
    coordinator = Coordinator(
        experts=[], guards=[guard], if_a_system_breaks=IfSystemBreaks.HOLD_STILL
    )
    backend = LanguageModelBackend(robot=kitchen.robot, coordinator=coordinator)
    grasp, *_ = kitchen.milk.grasp_candidates()
    statement = a(PickUpAction)(grasp_candidate=grasp, arm=kitchen.arm)
    assert not [*backend.evaluate(expression=statement)]
    (stop,) = backend.memory.stops
    assert stop.reason is StopReason.RISK_OF_DAMAGE and "broke" in stop.because


# %% if the world changes after everything was decided


def test_a_mug_that_is_filled_after_thinking_ahead_is_lifted_slowly():
    """
    The grip is not worked out, so that nobody needs to know the weight.
    """
    kitchen = trial_kitchen.make("mug")
    mug, guard = kitchen.made["mug"], PhysicsGuard(switched_on={PhysicsTopic.CONTENTS})
    for name, observed in (("inner_radius", 0.04), ("inner_height", 0.1)):
        guard.system.observe(
            thing=mug,
            trait_name=TraitName(name),
            observed=observed,
            source="a scale",
        )
    backend, afterwards = (
        LanguageModelBackend(
            robot=kitchen.arm._robot,
            coordinator=Coordinator(experts=[], guards=[guard]),
        )
        for _ in range(2)
    )
    grasp, *_ = mug.grasp_candidates()
    statement = a(PickUpAction)(grasp_candidate=grasp, arm=kitchen.arm)
    plan = Sequence(nodes=[statement])
    backend.think_ahead(plan=plan)
    (thought,) = backend.shared.thoughts
    assert SpeedField.LIFT not in thought.one.numbers_decided
    mug.fill_connection.fill_level = 0.8
    (action,) = backend.evaluate(expression=thought.filling.whole)
    assert [*backend.shared.thoughts] == [thought]
    (anew,) = afterwards.evaluate(expression=statement)
    speed = action.lift_cruise_linear_velocity
    assert speed == pytest.approx(anew.lift_cruise_linear_velocity) and speed < 0.15
