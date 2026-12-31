"""
What did not work in a try is decided anew, and holds for the candidates that are still to
come.
"""

import pytest
from kr_systems.coordinator_oo import By, Cause, Coordinator, Rather, Trouble
from kr_systems.coordinator_oo.structure import WentWrong
from kr_systems.coordinator_sdt import PropertiesExpert
from kr_systems.coordinator_sdt.why_it_failed import simulation_with_forces
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from krrood.entity_query_language.factories import a
from kr_systems.language_model_backend import LanguageModelBackend
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug

from ..test_coordinator_oo.test_holding import ABOVE, SIDE, Prefers, room, vessel

SPEED = "lift_cruise_linear_velocity"


@pytest.fixture
def picking_up():
    """
    :return: The backend, its thought and the candidates of picking up a mug, of which
        the first was offered with a very low speed of lifting.
    """
    scene = room(Mug, vessel(height=0.18))
    backend = LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=Prefers(SIDE, ABOVE, "at the rim"),
    )
    statement = a(PickUpAction)(
        grasp_candidate=a(GraspCandidate)(graspable=scene.thing, grasp_pose=...),
        arm=scene.robot.left_arm,
    )
    candidates = iter(backend.evaluate(expression=statement))
    first = next(candidates)
    thought = backend.shared.thoughts[-1]
    decision = thought.one.step.decisions[SPEED]
    decision.number, decision.settled_by = 0.02, By.REASONING
    setattr(first, SPEED, 0.02)
    return backend, thought, first


def test_the_failed_number_is_replaced_in_the_next_candidates(picking_up):
    backend, thought, action = picking_up
    slow = thought.one.step.decisions[SPEED]
    cause = Cause(
        decision=slow,
        went_wrong=WentWrong(trouble=Trouble.NOT_CARRIED_OUT, movement="Lift"),
        rather=Rather.HIGHER,
        because="it did not begin",
    )
    (failed,) = backend.learn_from_try(
        thought=thought, worked=False, source=simulation_with_forces(), causes=[cause]
    )
    now = thought.one.step.decisions[SPEED]
    assert failed.number == 0.02 and now.number != 0.02
    thought.write_new_numbers(action=action)
    assert getattr(action, SPEED) == thought.one.numbers_decided.get(SPEED)
    assert getattr(action, SPEED) != 0.02
