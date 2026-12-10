"""
The PR2 carries out the first step of setting a table for two in kinematic simulation:
it fetches a plate and delivers it to the first seat, what the two stages leave open
given by a scripted orchestrator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import pytest
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate
from semantic_digital_twin.world import World
from typing_extensions import Any

from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.belief_state.resting_spots import NoSpotReason
from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.run_observations import FreeObjectMove
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.inner_world.trials import TrialRequest, TrialRunner
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import DraftPlan
from llm_reasoner.planner.goal_check import GoalChecker, SlotState
from llm_reasoner.plans.exceptions import SlotNotBroughtByStep
from llm_reasoner.plans.stage_actions import CarryAndPlaceAction
from llm_reasoner.plans.transport_for_step import (
    TransportForStep,
    TransportOutcome,
    TransportStage,
    UnsettledStage,
)
from llm_reasoner.plans.stage_actions import (
    SlideAndPickUpAction,
    StandAndPickUpAction,
    WayOfFetching,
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


def way_path() -> str:
    """
    :return: The access path of the kind of fetching, as a slot names it.
    """
    return slot_path(WayOfFetching, "kind")


def deliver_path(*attribute_names: str) -> str:
    """
    :return: The access path of a field of the delivery, as a slot names it.
    """
    return slot_path(CarryAndPlaceAction, *attribute_names)


# %% trials in Isaac, answered by a stand-in
def report_of_an_action(*, moves: list[FreeObjectMove]) -> ActionRunReport:
    """
    :return: The report of an action that succeeded, the objects lying free moved so.
    """
    return ActionRunReport(
        failure=None,
        duration=1.0,
        trajectory=Trajectory(
            times=np.array([0.0]), degree_of_freedom_ids=[], positions=np.zeros((1, 0))
        ),
        detected_events=[],
        liquid_flow=None,
        free_object_moves=moves,
    )


@dataclass(kw_only=True)
class TrialRunnerPlacingTheThing(TrialRunner):
    """
    Answers a trial of a fetch and a delivery as if every action succeeded: the thing
    delivered ends where the delivery puts it, unless the trial leaves it lying.
    """

    left_lying_in: frozenset[int] = frozenset()
    """
    The numbers of the trials that leave the thing where it lay.
    """

    other_moves: list[FreeObjectMove] = field(default_factory=list)
    """
    How other objects lying free move in every trial.
    """

    def run_requests(
        self, *, requests: list[TrialRequest]
    ) -> list[list[ActionRunReport]]:
        return [
            self._reports(request=request, number=len(self.trials) + 1 + position)
            for position, request in enumerate(requests)
        ]

    def _reports(self, *, request: TrialRequest, number: int) -> list[ActionRunReport]:
        """
        :return: A report for each action of the trial, the last telling where the
            thing delivered and the other objects ended.
        """
        (place,) = [
            tried.action.place
            for tried in request.tried_actions
            if isinstance(tried.action, CarryAndPlaceAction)
        ]
        world_T_thing = place.graspable.root.global_transform.to_np()
        thing_move = FreeObjectMove(
            body_id=place.graspable.root.id,
            world_T_body_at_start=world_T_thing,
            world_T_body_at_end=(
                world_T_thing
                if number in self.left_lying_in
                else place.goal_pose.to_np()
            ),
        )
        reports = [report_of_an_action(moves=[]) for _ in request.tried_actions[:-1]]
        return [*reports, report_of_an_action(moves=[thing_move, *self.other_moves])]


def reached_first(*, grasps: list[GraspCandidate]) -> list[GraspCandidate]:
    """
    :param grasps: The grasps the plate on the kitchen island offers, in their order.
    :return: The grasps with the first two put last: tried kinematically when this test
        was written, the left arm does not reach those two from in front of the island,
        and a stand-in for Isaac cannot tell.
    """
    return [*grasps[2:], *grasps[:2]]


def other_plates(*, world: World) -> list[Plate]:
    """
    :return: The plates of the world that do not lie on the kitchen island.
    """
    return [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name != WorldBodyName.PLATE_ON_THE_ISLAND
    ]


def pushes_of_the_other_plate(
    *, world: World, distance: float | None
) -> list[FreeObjectMove]:
    """
    :return: The first of the other plates pushed so far along the world's x axis, or
        nothing when no distance is given.
    """
    if distance is None:
        return []
    (other_plate, *_) = other_plates(world=world)
    world_T_plate = other_plate.root.global_transform.to_np()
    pushed = world_T_plate.copy()
    pushed[0, 3] += distance
    return [
        FreeObjectMove(
            body_id=other_plate.root.id,
            world_T_body_at_start=world_T_plate,
            world_T_body_at_end=pushed,
        )
    ]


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

    runner: TrialRunnerPlacingTheThing
    """
    What tried the fetches and deliveries in place of Isaac.
    """

    outcome: TransportOutcome
    """
    How the transport ended.
    """


def transport_of_the_first_step(
    *,
    resting_on_the_table: bool,
    slot_key: NeededThing = NeededThing.PLATE,
    left_lying_in: frozenset[int] = frozenset(),
    other_plate_pushed_by: float | None = None,
    fetch_left_open: bool = False,
    slid_first: bool = False,
) -> FinishedTransport:
    """
    :param resting_on_the_table: Whether the activity says that the table supports
        the plate.
    :param slot_key: The key of the slot the transport is asked to bring a thing for.
    :param left_lying_in: The numbers of the trials in Isaac that leave the plate lying.
    :param other_plate_pushed_by: How far every trial pushes the first plate that is not
        on the island along the world's x axis, in metres; it stays put when not given.
    :param fetch_left_open: Whether the orchestrator leaves every slot of the fetch
        open.
    :param slid_first: Whether the orchestrator chooses to slide the plate before
        picking it up, from in front of the island, 9 cm, the fingertips' ends 13 mm
        above the island's top and 65 mm from the plate's origin.
    :return: The first step of setting a table for two carried out once, the
        orchestrator, over the belief state as its sub-agent stating poses, proposing
        the plate on the kitchen island by each of its grasps with the left arm from in
        front of the island, and then each spot offered from behind the seat.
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

    way = SlideAndPickUpAction if slid_first else StandAndPickUpAction

    def choosing_the_way(slots: list[Slot]) -> list[dict[str, Any]]:
        return [{way_path(): way}]

    def fetching(slots: list[Slot]) -> list[dict[str, Any]]:
        if fetch_left_open:
            return []
        stance = Pose2D.from_xy_yaw(x=1.75, y=2.8, yaw=0.0, reference_frame=world.root)
        slide = (
            {
                slot_path(way, "preparation", "navigate", "planar_goal_pose"): stance,
                slot_path(way, "preparation", "slide", "arm"): robot.left_arm,
                slot_path(way, "preparation", "slide", "thing"): plate,
                slot_path(way, "preparation", "slide", "drag_distance"): 0.09,
                slot_path(way, "preparation", "slide", "fingertip_clearance"): 0.013,
                slot_path(way, "preparation", "slide", "grip_offset"): 0.065,
            }
            if slid_first
            else {}
        )
        return [
            {
                **slide,
                slot_path(way, "navigate", "planar_goal_pose"): stance,
                slot_path(way, "pick_up", "grasp_candidate"): grasp,
                slot_path(way, "pick_up", "arm"): robot.left_arm,
            }
            for grasp in reached_first(
                grasps=belief_state.grasps.grasps_of(graspable=plate)
            )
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
        answers=[choosing_the_way, fetching, delivering],
        subagents=[
            BeliefStateSubAgent(belief_state=belief_state, client=ScriptedToolClient())
        ],
    )
    runner = TrialRunnerPlacingTheThing(
        left_lying_in=left_lying_in,
        other_moves=pushes_of_the_other_plate(
            world=world, distance=other_plate_pushed_by
        ),
    )
    outcome = TransportForStep(
        belief_state=belief_state,
        robot=robot,
        orchestrator=orchestrator,
        runner=runner,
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
        runner=runner,
        outcome=outcome,
    )


@pytest.fixture(scope="module")
def finished() -> FinishedTransport:
    """
    :return: The transport run once, the plate said to rest on the table, the first
        pair tried in Isaac working.
    """
    return transport_of_the_first_step(resting_on_the_table=True)


# %% what the orchestrator is asked
def test_the_orchestrator_is_asked_once_for_each_stage(
    finished: FinishedTransport,
) -> None:
    assert [
        [slot.path for slot in slots if slot.is_open]
        for slots in finished.orchestrator.slots_asked_about
    ] == [
        [way_path()],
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
        for slot in finished.orchestrator.slots_asked_about[1]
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
        for slot in finished.orchestrator.slots_asked_about[2]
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
        for slot in finished.orchestrator.slots_asked_about[2]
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
    way_task, fetch_task, deliver_task = finished.orchestrator.tasks_asked
    step_label = finished.stereotype.description.has_step[0].label
    assert [
        way_task.constraints,
        fetch_task.constraints,
        deliver_task.constraints,
    ] == [
        TransportStage.WAY_OF_FETCHING,
        TransportStage.FETCH,
        TransportStage.DELIVER,
    ]
    assert step_label in fetch_task.goal
    assert way_task.goal == fetch_task.goal == deliver_task.goal


# %% how the transport ends
def test_the_transport_succeeds_with_the_thing_and_the_arm_it_used(
    finished: FinishedTransport,
) -> None:
    (robot,) = finished.belief_state.world.get_semantic_annotations_by_type(PR2)
    handles = finished.belief_state.handles
    assert finished.outcome.succeeded
    assert finished.outcome.thing == handles.handle_of(individual=finished.plate)
    assert finished.outcome.arm == handles.handle_of(individual=robot.left_arm)
    assert finished.outcome.no_spot_reasons == {}


def test_the_first_pair_tried_that_works_in_isaac_is_the_one_carried_out(
    finished: FinishedTransport,
) -> None:
    (rehearsal,) = finished.outcome.rehearsals

    assert rehearsal.worked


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
def test_a_pair_that_leaves_the_thing_lying_in_isaac_is_passed_over_for_the_next() -> (
    None
):
    passed_over = transport_of_the_first_step(
        resting_on_the_table=True, left_lying_in=frozenset({1})
    )

    assert [rehearsal.worked for rehearsal in passed_over.outcome.rehearsals] == [
        False,
        True,
    ]
    assert passed_over.outcome.succeeded


def test_when_no_pair_works_in_isaac_nothing_is_carried_out_in_the_believed_world() -> (
    None
):
    world = Pr2InApartmentWithTableware().create_world()
    (plate,) = [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    world_T_plate_as_sent = plate.root.global_transform.to_np()

    stopped = transport_of_the_first_step(
        resting_on_the_table=True, left_lying_in=frozenset(range(1, 1000))
    )

    assert stopped.outcome.rehearsals != []
    assert not any(rehearsal.worked for rehearsal in stopped.outcome.rehearsals)
    assert stopped.outcome.carried_out is None
    assert stopped.outcome.thing is None
    assert stopped.plate.root.global_transform.to_np() == pytest.approx(
        world_T_plate_as_sent
    )


def test_a_thing_offered_no_spot_is_tried_nowhere_and_the_reason_is_told() -> None:
    stopped = transport_of_the_first_step(resting_on_the_table=False)
    (robot,) = stopped.belief_state.world.get_semantic_annotations_by_type(PR2)
    handles = stopped.belief_state.handles

    assert stopped.outcome.rehearsals == []
    assert stopped.outcome.carried_out is None
    assert stopped.outcome.no_spot_reasons == {
        handles.handle_of(individual=stopped.plate): NoSpotReason.NO_SUPPORT_STATED
    }
    assert (
        stopped.belief_state.relations.things_held_by_gripper(
            gripper=robot.left_arm.end_effector
        )
        == []
    )
    assert len(stopped.orchestrator.slots_asked_about) == 2


def test_other_things_a_trial_moves_are_told_with_how_far_they_moved() -> None:
    finished = transport_of_the_first_step(
        resting_on_the_table=True, other_plate_pushed_by=0.05
    )

    (rehearsal,) = finished.outcome.rehearsals
    (other_plate, *_) = other_plates(world=finished.belief_state.world)
    assert rehearsal.other_things_moved == {
        finished.belief_state.handles.handle_of(individual=other_plate.root): (
            pytest.approx(0.05)
        )
    }


def test_a_fetch_the_orchestrator_leaves_open_ends_the_transport_with_its_reason() -> (
    None
):
    unsettled = transport_of_the_first_step(
        resting_on_the_table=True, fetch_left_open=True
    )

    assert unsettled.outcome.unsettled == [
        UnsettledStage(
            stage=TransportStage.FETCH,
            slots_left_open=[
                fetch_path("navigate", "planar_goal_pose"),
                fetch_path("pick_up", "grasp_candidate"),
                fetch_path("pick_up", "arm"),
            ],
            reason="",
        )
    ]
    assert unsettled.outcome.rehearsals == []
    assert unsettled.outcome.carried_out is None


def test_a_way_of_fetching_that_slides_first_is_tried_with_its_slide() -> None:
    slid = transport_of_the_first_step(
        resting_on_the_table=True,
        slid_first=True,
        left_lying_in=frozenset(range(1, 1000)),
    )

    (first_trial, *_) = slid.runner.trials
    (fetch,) = [
        tried.action
        for tried in first_trial.tried_actions
        if isinstance(tried.action, SlideAndPickUpAction)
    ]
    slide = fetch.preparation.slide
    assert slide.thing is slid.plate
    assert [slide.drag_distance, slide.fingertip_clearance, slide.grip_offset] == [
        0.09,
        0.013,
        0.065,
    ]


def test_a_transport_for_a_slot_the_step_brings_nothing_for_is_refused() -> None:
    with pytest.raises(SlotNotBroughtByStep):
        transport_of_the_first_step(
            resting_on_the_table=True, slot_key=NeededThing.FORK
        )
