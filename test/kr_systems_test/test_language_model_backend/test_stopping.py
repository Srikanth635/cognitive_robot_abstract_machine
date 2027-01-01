"""
When the backend offers nothing, or nothing more, and when it lets another one answer.
"""

import itertools

import pytest
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import PhysicsGuard, PhysicsTopic, PropertiesExpert
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood.entity_query_language.factories import a, entity, variable
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional as Pose,
)
from kr_systems.language_model_backend import (
    Basis,
    LanguageModelBackend,
    Stop,
    StopReason,
)
from kr_systems.language_model_backend import backend as module
from kr_systems.language_model_backend.damage import WorldBeforeTheAttempt
from kr_systems.language_model_backend.thinking import Thought
from kr_systems.knowledge_systems.physics.things import TraitName
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from semantic_digital_twin.world_description.connections import FixedConnection

from ..test_coordinator.test_holding import ABOVE, SIDE, Prefers, room, vessel


@pytest.fixture
def scene():
    return room(Mug, vessel(height=0.11))


@pytest.fixture
def backend(scene):
    return LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=OnlyTheseTwo(SIDE, ABOVE),
    )


class OnlyTheseTwo(Prefers):
    """
    Has no answer once both are used up.
    """

    def _left(self, text):
        left = text.split("options_left")[1].split("statements_and_facts")[0]
        if any(f"- {each}:" in left for each in self.order):
            return super()._left(text)
        self.left = "none of them", ()
        return super(Prefers, self)._left(text)


def taking(scene):
    return a(PickUpAction)(
        grasp_candidate=a(GraspCandidate)(graspable=scene.thing, grasp_pose=...),
        arm=scene.robot.left_arm,
    )


def offered_after_failures(backend, statement, monkeypatch, between=None):
    """
    :param between: Done after the first attempt, which fails as all others do.
    """
    monkeypatch.setattr(module, "_has_failed", lambda candidate: True)
    monkeypatch.setattr(Thought, "follow_anew", lambda self: None)
    found = iter(backend.evaluate(expression=statement))
    first = next(found)
    if between is not None:
        between()
    return [first, *found]


def move(scene, pose):
    world, thing = scene.world, scene.thing.root
    with world.modify_world():
        world.remove_connection(connection=thing.parent_connection)
        world.add_connection(
            connection=FixedConnection(
                parent=world.root, child=thing, parent_T_connection_expression=pose
            )
        )


def test_the_next_one_comes_after_a_harmless_failure(scene, backend, monkeypatch):
    offered = offered_after_failures(backend, taking(scene).limit(n=6), monkeypatch)
    held = [
        backend.memory.values_of(action=each)["grasp_candidate"].decision.value
        for each in offered
    ]
    assert held == [SIDE] * 2 + [ABOVE] * 2 + ["at the rim"] * 2
    assert backend.memory.stops[-1].reason is StopReason.ALL_TRIED


def test_nothing_more_comes_once_something_has_fallen(scene, backend, monkeypatch):
    offered = offered_after_failures(
        backend,
        taking(scene),
        monkeypatch,
        between=lambda: move(scene, Pose.from_xyz_rpy(x=1.8, z=0.1)),
    )
    assert len(offered) == 1
    (stop,) = backend.memory.stops
    assert stop.reason is StopReason.DAMAGE_HAPPENED and "has fallen" in stop.because


def test_what_was_moved_is_not_damaged(scene):
    before = WorldBeforeTheAttempt.from_robot(robot=scene.robot, pours=False)
    here = scene.thing.root.global_transform.to_np()[:3, 3]
    move(scene, Pose.from_xyz_rpy(x=here[0], y=here[1] + 0.1, z=here[2]))
    assert not before.damaged()
    move(scene, Pose.from_xyz_rpy(x=here[0], y=here[1], z=here[2], roll=1.5))
    assert [each.thing for each in before.damaged()] == [scene.thing]


def test_a_risk_that_nobody_can_settle_stops_the_step(scene, backend, monkeypatch):
    warning = "the mug would break for good"
    monkeypatch.setattr(Thought, "unsettled_dangers", lambda self: [warning])
    assert not [*backend.evaluate(expression=taking(scene))]
    stop = variable(Stop, domain=backend.memory.stops)
    risky = entity(stop).where(stop.reason == StopReason.RISK_OF_DAMAGE).tolist()
    assert [each.because for each in risky] == [warning]


def test_an_unknown_risk_does_not_stop_it_and_is_marked(scene):
    backend = LanguageModelBackend(
        robot=scene.robot, coordinator=Coordinator(experts=[PropertiesExpert()])
    )
    (grasp, *_) = scene.thing.grasp_candidates()
    statement = a(PickUpAction)(grasp_candidate=grasp, arm=scene.robot.left_arm)
    (offered,) = backend.evaluate(expression=statement)
    values = backend.memory.values_of(action=offered)
    assert offered.grasp_candidate is grasp
    unknown = [each for each in values.values() if not each.is_risk_known]
    assert unknown and {each.basis for each in unknown} == {Basis.DEFAULT}


def test_what_is_harmless_is_passed_on(scene, backend):
    statement = a(MoveTorsoAction)(torso_state=...)
    offered = [*backend.evaluate(expression=statement)]
    assert {each.torso_state for each in offered} == {*TorsoState}
    values = backend.memory.values_of(action=offered[0])
    assert values["torso_state"].basis is Basis.PASSED_ON
    assert values["torso_state"].chosen_by == "EntityQueryLanguageGenerativeBackend"


def test_an_untrained_model_is_not_asked(scene):
    backend = LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[]),
        others=[ProbabilisticBackend()],
    )
    statement = a(NavigateAction)(planar_goal_pose=...)
    assert not [*itertools.islice(backend.evaluate(expression=statement), 1)]
    assert backend.memory.stops[-1].reason is StopReason.NOBODY_CAN_FILL


def test_cram_tries_the_grasps_if_nobody_can_say_which_is_best(scene):
    backend = LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=OnlyTheseTwo("none that there is"),
    )
    (offered, *_) = backend.evaluate(expression=taking(scene).limit(n=2))
    grasp = backend.memory.values_of(action=offered)["grasp_candidate"]
    assert grasp.basis is Basis.PASSED_ON and not grasp.is_risk_known
    assert grasp.chosen_by == "CRAM"


def test_what_no_grip_can_hold_safely_is_not_touched(scene):
    guard = PhysicsGuard(switched_on=frozenset({PhysicsTopic.GRIP}))
    heavy_and_brittle = {
        TraitName.MEASURED_MASS: 3.0,
        TraitName.FRICTION_IN_HAND: 0.3,
        TraitName.BEARABLE_PRESS: 5.0,
    }
    for name, observed in heavy_and_brittle.items():
        guard.system.observe(
            thing=scene.thing, trait_name=name, observed=observed, source="a scale"
        )
    backend = LanguageModelBackend(
        robot=scene.robot, coordinator=Coordinator(experts=[], guards=[guard])
    )
    assert not [*backend.evaluate(expression=taking(scene))]
    (stop,) = backend.memory.stops
    assert stop.reason is StopReason.RISK_OF_DAMAGE and "breaks above" in stop.because
