"""
The PR2 drives to a stance and picks something up in kinematic simulation, what it picks
up, the grasp and the arm left open in the plan and given by the orchestrator.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from coraplex.plans.executors import PlanOutcome
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2, PR2LeftArm, PR2RightArm
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.plans.pick_up_from_stance import PickUpFromStance
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from ..orchestrator_mimics import OrchestratorAnsweringAsScripted
from ..resolver_queries import slot_path


# %% the plan run once
@dataclass(kw_only=True)
class FinishedPickUp:
    """
    The belief state after the pick-up ran, what the orchestrator was asked and how the
    plan ended.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the plan ran in.
    """

    orchestrator: OrchestratorAnsweringAsScripted
    """
    The orchestrator the plan's open step was asked of.
    """

    outcome: PlanOutcome
    """
    How the plan ended.
    """


def pick_up_proposing(
    *arm_types: type[Arm], milk_given: bool = False
) -> FinishedPickUp:
    """
    :return: The pick-up run once, from the stance the PR2 reached the milk from in
        Isaac Sim, the thing picked up left open unless the milk is given, the
        orchestrator proposing the milk's first grasp with each of those arms, in order.
    """
    world = Pr2InApartmentWithBowlAndCup().create_world()
    belief_state = BeliefState(world=world)
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    (milk,) = world.get_semantic_annotations_by_type(Milk)
    orchestrator = OrchestratorAnsweringAsScripted(
        assignments=[
            {
                slot_path(PickUpAction, "grasp_candidate"): (
                    belief_state.grasps.grasps_of(graspable=milk)[0]
                ),
                slot_path(PickUpAction, "arm"): arm,
            }
            for arm_type in arm_types
            for arm in world.get_semantic_annotations_by_type(arm_type)
        ]
    )
    outcome = PickUpFromStance(
        belief_state=belief_state,
        robot=robot,
        orchestrator=orchestrator,
        stance=Pose2D.from_xy_yaw(x=1.75, y=2.0, yaw=0.0, reference_frame=world.root),
        graspable=milk if milk_given else None,
    ).run()
    return FinishedPickUp(
        belief_state=belief_state, orchestrator=orchestrator, outcome=outcome
    )


@pytest.fixture(scope="module")
def finished_pick_up() -> FinishedPickUp:
    """
    :return: The pick-up run once with the right arm proposed alone.
    """
    return pick_up_proposing(PR2RightArm)


@pytest.fixture(scope="module")
def pick_up_after_a_failed_proposal() -> FinishedPickUp:
    """
    :return: The pick-up run once with the left arm proposed first, which does not
        reach the milk's grasp from the stance, and the right arm second.
    """
    return pick_up_proposing(PR2LeftArm, PR2RightArm)


@pytest.fixture(scope="module")
def pick_up_of_the_milk() -> FinishedPickUp:
    """
    :return: The pick-up run once with the milk given and the right arm proposed.
    """
    return pick_up_proposing(PR2RightArm, milk_given=True)


# %% what the orchestrator is asked
def test_the_orchestrator_is_asked_for_the_arm_and_the_grasp_once(
    finished_pick_up: FinishedPickUp,
) -> None:
    assert [
        [slot.path for slot in slots if slot.is_open]
        for slots in finished_pick_up.orchestrator.slots_asked_about
    ] == [
        [
            slot_path(PickUpAction, "grasp_candidate"),
            slot_path(PickUpAction, "arm"),
        ]
    ]


def test_the_grasps_offered_are_every_grasp_the_belief_state_keeps(
    finished_pick_up: FinishedPickUp,
) -> None:
    (slots,) = finished_pick_up.orchestrator.slots_asked_about
    (grasp_slot,) = [
        slot
        for slot in slots
        if slot.path == slot_path(PickUpAction, "grasp_candidate")
    ]
    kept_grasps = [
        referent
        for referent in finished_pick_up.belief_state.referents()
        if isinstance(referent, GraspCandidate)
    ]
    assert [id(grasp) for grasp in grasp_slot.candidates] == [
        id(grasp) for grasp in kept_grasps
    ]


def test_a_given_things_grasps_are_the_only_grasps_offered(
    pick_up_of_the_milk: FinishedPickUp,
) -> None:
    (slots,) = pick_up_of_the_milk.orchestrator.slots_asked_about
    (grasp_slot,) = [
        slot
        for slot in slots
        if slot.path == slot_path(PickUpAction, "grasp_candidate")
    ]
    belief_state = pick_up_of_the_milk.belief_state
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    assert [id(grasp) for grasp in grasp_slot.candidates] == [
        id(grasp) for grasp in belief_state.grasps.grasps_of(graspable=milk)
    ]


# %% how the plan ends
def test_the_plan_succeeds(finished_pick_up: FinishedPickUp) -> None:
    assert finished_pick_up.outcome.failure is None


def test_the_milk_ends_in_the_gripper_of_the_arm_the_orchestrator_gave(
    finished_pick_up: FinishedPickUp,
) -> None:
    world = finished_pick_up.belief_state.world
    (right_arm,) = world.get_semantic_annotations_by_type(PR2RightArm)
    (milk,) = world.get_semantic_annotations_by_type(Milk)
    assert (
        milk.root.parent_kinematic_structure_entity is right_arm.end_effector.tool_frame
    )


def test_a_proposal_that_fails_is_followed_by_the_next(
    pick_up_after_a_failed_proposal: FinishedPickUp,
) -> None:
    world = pick_up_after_a_failed_proposal.belief_state.world
    (right_arm,) = world.get_semantic_annotations_by_type(PR2RightArm)
    (milk,) = world.get_semantic_annotations_by_type(Milk)
    assert (
        pick_up_after_a_failed_proposal.outcome.failure,
        milk.root.parent_kinematic_structure_entity,
    ) == (None, right_arm.end_effector.tool_frame)
