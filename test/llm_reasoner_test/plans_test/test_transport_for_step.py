"""
The PR2 carries out the first step of setting a table for two in kinematic simulation:
it fetches a plate and delivers it to the first seat, what the two stages leave open
given by a scripted orchestrator.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate
from typing_extensions import Any

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.resting_spots import NoSpotReason
from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import DraftPlan
from llm_reasoner.planner.goal_check import GoalChecker, SlotState
from llm_reasoner.plans.exceptions import SlotNotBroughtByStep
from llm_reasoner.plans.stage_actions import CarryAndPlaceAction, StandAndPickUpAction
from llm_reasoner.plans.transport_for_step import (
    TransportForStep,
    TransportOutcome,
    TransportStage,
)
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)

from ..orchestrator_mimics import OrchestratorAnsweringFromTheSlots
from ..planner_test.table_for_two import NeededThing, instructions, steps_statement
from ..planner_test.written_activity import table_for_two_in_home, writer_stating
from ..resolver_queries import slot_path
from ..scripted_client import ScriptedToolClient


# %% the slots the two stages leave open
def fetch_path(*attribute_names: str) -> str:
    """
    :return: The access path of a field of the fetch, as a slot names it.
    """
    return slot_path(StandAndPickUpAction, *attribute_names)


def deliver_path(*attribute_names: str) -> str:
    """
    :return: The access path of a field of the delivery, as a slot names it.
    """
    return slot_path(CarryAndPlaceAction, *attribute_names)


# %% the transport run once
@dataclass(kw_only=True)
class FinishedTransport:
    """
    The belief state after the transport ran, the plate it was scripted to fetch, what
    the orchestrator was asked and how the transport ended.
    """

    belief_state: BeliefState
    """
    The robot's belief over the world the transport ran in.
    """

    stereotype: ActivityStereotype
    """
    The activity the step carried out is of, as written for the home.
    """

    plate: Plate
    """
    The plate on the kitchen island, which the orchestrator was scripted to fetch.
    """

    orchestrator: OrchestratorAnsweringFromTheSlots
    """
    The orchestrator the two stages were asked of.
    """

    outcome: TransportOutcome
    """
    How the transport ended.
    """


def transport_of_the_first_step(
    *,
    resting_on_the_table: bool,
    stance_at_the_plate: tuple[float, float, float],
    slot_key: NeededThing = NeededThing.PLATE,
) -> FinishedTransport:
    """
    :param resting_on_the_table: Whether the activity says that the table supports
        the plate.
    :param slot_key: The key of the slot the transport is asked to bring a thing for.
    :param stance_at_the_plate: Where the orchestrator has the robot stand to fetch the
        plate: along the world's x axis, along its y axis and the way it faces.
    :return: The first step of setting a table for two carried out once, the
        orchestrator, over the belief state as its sub-agent stating poses, proposing
        the plate on the kitchen island by each of its grasps with the left arm from
        that stance, and then each spot offered from behind the seat.
    """
    world = Pr2InApartmentWithTableware().create_world()
    belief_state = BeliefState(world=world)
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    (plate,) = [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    profiles = ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    stereotype = table_for_two_in_home(
        profiles=profiles, resting_on_the_table=resting_on_the_table
    )
    goal_check = GoalChecker(home=BelievedHome(belief_state=belief_state)).check(
        stereotype=stereotype
    )
    writer_stating(statement=steps_statement(), profiles=profiles).write_steps(
        stereotype=stereotype, instructions=instructions(), goal_check=goal_check
    )

    def fetching(slots: list[Slot]) -> list[dict[str, Any]]:
        x, y, yaw = stance_at_the_plate
        return [
            {
                fetch_path("navigate", "planar_goal_pose"): Pose2D.from_xy_yaw(
                    x=x, y=y, yaw=yaw, reference_frame=world.root
                ),
                fetch_path("pick_up", "grasp_candidate"): grasp,
                fetch_path("pick_up", "arm"): robot.left_arm,
            }
            for grasp in belief_state.grasps.grasps_of(graspable=plate)
        ]

    def delivering(slots: list[Slot]) -> list[dict[str, Any]]:
        (spot_slot,) = [
            slot for slot in slots if slot.path == deliver_path("place", "goal_pose")
        ]
        return [
            {
                deliver_path("navigate", "planar_goal_pose"): Pose2D.from_xy_yaw(
                    x=4.2, y=4.0, yaw=0.0, reference_frame=world.root
                ),
                deliver_path("place", "goal_pose"): spot,
            }
            for spot in spot_slot.candidates
        ]

    orchestrator = OrchestratorAnsweringFromTheSlots(
        answers=[fetching, delivering],
        subagents=[
            BeliefStateSubAgent(belief_state=belief_state, client=ScriptedToolClient())
        ],
    )
    outcome = TransportForStep(
        belief_state=belief_state,
        robot=robot,
        orchestrator=orchestrator,
        stereotype=stereotype,
        step=DraftPlan.from_description(
            stereotype=stereotype, goal_check=goal_check
        ).steps[0],
        slot_key=slot_key,
    ).run()
    return FinishedTransport(
        belief_state=belief_state,
        stereotype=stereotype,
        plate=plate,
        orchestrator=orchestrator,
        outcome=outcome,
    )


@pytest.fixture(scope="module")
def finished() -> FinishedTransport:
    """
    :return: The transport run once, the plate said to rest on the table and fetched
        from in front of the kitchen island.
    """
    return transport_of_the_first_step(
        resting_on_the_table=True, stance_at_the_plate=(1.75, 2.8, 0.0)
    )


# %% what the orchestrator is asked
def test_the_orchestrator_is_asked_once_for_each_stage(
    finished: FinishedTransport,
) -> None:
    assert [
        [slot.path for slot in slots if slot.is_open]
        for slots in finished.orchestrator.slots_asked_about
    ] == [
        [
            fetch_path("navigate", "planar_goal_pose"),
            fetch_path("pick_up", "grasp_candidate"),
            fetch_path("pick_up", "arm"),
        ],
        [
            deliver_path("navigate", "planar_goal_pose"),
            deliver_path("place", "goal_pose"),
        ],
    ]


def test_the_grasps_to_choose_among_are_those_of_the_things_lying_free(
    finished: FinishedTransport,
) -> None:
    belief_state = finished.belief_state
    (grasp_slot,) = [
        slot
        for slot in finished.orchestrator.slots_asked_about[0]
        if slot.path == fetch_path("pick_up", "grasp_candidate")
    ]
    lying_free = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if not belief_state.relations.enclosing_bodies(body=plate.root)
    ]
    assert len(lying_free) == 2
    assert {id(grasp) for grasp in grasp_slot.candidates} == {
        id(grasp)
        for plate in lying_free
        for grasp in belief_state.grasps.grasps_of(graspable=plate)
    }


def test_the_delivery_is_given_the_thing_fetched_and_the_arm_holding_it(
    finished: FinishedTransport,
) -> None:
    (robot,) = finished.belief_state.world.get_semantic_annotations_by_type(PR2)
    given = {
        slot.path: slot.bound_value
        for slot in finished.orchestrator.slots_asked_about[1]
        if slot.is_given
    }
    assert given == {
        deliver_path("place", "arm"): robot.left_arm,
        deliver_path("place", "graspable"): finished.plate,
    }


def test_the_spots_to_choose_among_are_those_offered_for_the_thing_fetched(
    finished: FinishedTransport,
) -> None:
    (spot_slot,) = [
        slot
        for slot in finished.orchestrator.slots_asked_about[1]
        if slot.path == deliver_path("place", "goal_pose")
    ]
    offered = finished.belief_state.spots.spots_offered(thing=finished.plate)
    assert len(offered) > 0
    assert all(
        candidate is spot.pose
        for candidate, spot in zip(spot_slot.candidates, offered, strict=True)
    )


def test_each_stage_is_told_the_step_it_serves_and_what_it_does(
    finished: FinishedTransport,
) -> None:
    fetch_task, deliver_task = finished.orchestrator.tasks_asked
    step_label = finished.stereotype.description.has_step[0].label
    assert [fetch_task.constraints, deliver_task.constraints] == [
        TransportStage.FETCH,
        TransportStage.DELIVER,
    ]
    assert step_label in fetch_task.goal
    assert fetch_task.goal == deliver_task.goal


# %% how the transport ends
def test_the_transport_succeeds_with_the_thing_and_the_arm_it_used(
    finished: FinishedTransport,
) -> None:
    (robot,) = finished.belief_state.world.get_semantic_annotations_by_type(PR2)
    handles = finished.belief_state.handles
    assert finished.outcome.succeeded
    assert finished.outcome.thing == handles.handle_of(individual=finished.plate)
    assert finished.outcome.arm == handles.handle_of(individual=robot.left_arm)
    assert finished.outcome.no_spot_reason is None


def test_the_plate_of_the_first_seat_is_laid_by_the_plate_fetched(
    finished: FinishedTransport,
) -> None:
    check = GoalChecker(home=BelievedHome(belief_state=finished.belief_state)).check(
        stereotype=finished.stereotype
    )
    (plate_slot,) = [
        slot for slot in check.sets[0].slots if slot.slot_key == NeededThing.PLATE
    ]
    assert plate_slot.state is SlotState.LAID
    assert plate_slot.filled_by == finished.outcome.thing


# %% a transport that stops
def test_a_thing_fetched_that_is_offered_no_spot_stays_held_and_the_reason_is_told() -> (
    None
):
    stopped = transport_of_the_first_step(
        resting_on_the_table=False, stance_at_the_plate=(1.75, 2.8, 0.0)
    )
    (robot,) = stopped.belief_state.world.get_semantic_annotations_by_type(PR2)

    assert not stopped.outcome.succeeded
    assert stopped.outcome.fetch.succeeded
    assert stopped.outcome.deliver is None
    assert stopped.outcome.no_spot_reason is NoSpotReason.NO_SUPPORT_STATED
    assert stopped.belief_state.relations.things_held_by_gripper(
        gripper=robot.left_arm.end_effector
    ) == [stopped.plate]
    assert len(stopped.orchestrator.slots_asked_about) == 1


def test_a_fetch_that_fails_ends_the_transport_with_nothing_fetched() -> None:
    failed = transport_of_the_first_step(
        resting_on_the_table=True, stance_at_the_plate=(1.2, 2.0, 0.0)
    )

    assert not failed.outcome.succeeded
    assert not failed.outcome.fetch.succeeded
    assert failed.outcome.deliver is None
    assert failed.outcome.thing is None
    assert len(failed.orchestrator.slots_asked_about) == 1


def test_a_transport_for_a_slot_the_step_brings_nothing_for_is_refused() -> None:
    with pytest.raises(SlotNotBroughtByStep):
        transport_of_the_first_step(
            resting_on_the_table=True,
            stance_at_the_plate=(1.75, 2.8, 0.0),
            slot_key=NeededThing.FORK,
        )
