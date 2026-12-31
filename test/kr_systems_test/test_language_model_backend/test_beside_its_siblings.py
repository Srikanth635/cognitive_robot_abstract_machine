"""
The same plan with another backend, and only its name is another: what holds for the
others of KRROOD holds for this one.
"""

import pytest
import coraplex.orm.ormatic_interface  # noqa: F401  the probabilistic backend reads features with it
from kr_systems.coordinator_oo import Coordinator
from kr_systems.coordinator_sdt import PropertiesExpert
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from cramph.composites import Parallel
from krrood.entity_query_language.backends import EntityQueryLanguageGenerativeBackend
from krrood.entity_query_language.factories import a, variable, variable_from
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from kr_systems.language_model_backend import LanguageModelBackend, StopReason
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug

from ..test_coordinator_oo.test_holding import ABOVE, SIDE, on_a_floor, room, vessel
from .test_carried_out import PrefersPlaces, carry_out, pick_up


@pytest.fixture
def scene():
    return on_a_floor(room(Mug, vessel(height=0.18)))


def ours(scene):
    return LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=PrefersPlaces(SIDE, ABOVE),
    )


def deterministic(scene):
    return EntityQueryLanguageGenerativeBackend()


def probabilistic(scene):
    return ProbabilisticBackend()


ALL = pytest.mark.parametrize("make", [deterministic, probabilistic, ours])


def listed(scene, **more):
    grasps = scene.thing.grasp_candidates()
    return a(PickUpAction)(
        arm=variable(Arm, domain=scene.robot.all_arms),
        grasp_candidate=variable_from(grasps),
        **more,
    )


@ALL
def test_only_listed_values_are_offered(scene, make):
    statement = listed(scene)
    allowed = {
        (arm.name, id(grasp))
        for arm in scene.robot.all_arms
        for grasp in statement._kwargs_["grasp_candidate"].tolist()
    }
    offered = [*make(scene).evaluate(expression=statement.limit(n=6))]
    assert offered and all(isinstance(each, PickUpAction) for each in offered)
    assert {
        (each.arm.name, id(each.grasp_candidate)) for each in offered
    } <= allowed


@pytest.mark.parametrize("make", [deterministic, ours])
def test_a_condition_holds_for_everything_offered(scene, make):
    """
    The probabilistic backend takes conditions on numbers, but none on an arm.
    """
    left = scene.robot.left_arm
    statement = listed(scene)
    statement = statement.where(statement._variable_.arm == left)
    offered = [*make(scene).evaluate(expression=statement.limit(n=6))]
    assert offered and all(each.arm is left for each in offered)


@ALL
def test_what_is_stated_stays_as_it_is(scene, make):
    (grasp, *_) = scene.thing.grasp_candidates()
    right = scene.robot.right_arm
    statement = a(PickUpAction)(
        arm=right, grasp_candidate=grasp, lift_cruise_linear_velocity=0.07
    )
    (offered, *_) = make(scene).evaluate(expression=statement.limit(n=1))
    assert (offered.arm, offered.grasp_candidate) == (right, grasp)
    assert offered.lift_cruise_linear_velocity == 0.07


def test_two_statements_in_parallel_are_answered_together(scene):
    backend = ours(scene)
    torso = a(MoveTorsoAction)(
        torso_state=variable(TorsoState, domain=[TorsoState.HIGH])
    )
    outcome = carry_out(
        scene, backend, Parallel(nodes=[pick_up(scene.thing), torso])
    )
    assert outcome.succeeded, outcome
    assert not [
        each for each in backend.memory.stops if each.reason is not StopReason.ALL_TRIED
    ]
    thing = scene.thing.root
    assert thing.parent_kinematic_structure_entity is not scene.world.root
    (thought,) = backend.shared.thoughts
    assert thought.is_over and thought.one.step.ending is not None
