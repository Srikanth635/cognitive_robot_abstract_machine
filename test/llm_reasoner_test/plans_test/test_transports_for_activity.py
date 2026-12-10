"""
An activity carried out one transport at a time: the goal checked anew after each, the
draft drawn again from it, and the carrying out stopped as soon as a transport does not
bring what it was for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from coraplex.plans.executors import PlanOutcome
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
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.draft_plan import StepToCarryOut
from llm_reasoner.planner.goal_check import GoalChecker
from llm_reasoner.plans.stage_actions import StandAndPickUpAction
from llm_reasoner.plans.transport_for_step import TransportOutcome
from llm_reasoner.plans.transports_for_activity import (
    ActivityEnding,
    ActivityOutcome,
    RobotTransporter,
    Transporter,
    TransportsForActivity,
)
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)

from ..orchestrator_mimics import OrchestratorAnsweringFromTheSlots
from ..planner_test.stated_home import HomeOfStatedFacts
from ..planner_test.table_for_two import (
    HeldKind,
    NeededThing,
    instructions,
    step_name,
    steps_statement,
)
from ..planner_test.written_activity import table_for_two_in_home, writer_stating
from ..scripted_client import ScriptedToolClient
from .test_transport_for_step import TrialRunnerPlacingTheThing, fetch_path, way_path


# %% a transporter that states what a transport did
@dataclass(kw_only=True)
class TransporterStatingFacts(Transporter):
    """
    Brings a thing for a slot by stating in a home the facts the test gives for that
    slot of that set, and fails where the test says so.
    """

    home: HomeOfStatedFacts
    """
    The home the facts are stated in.
    """

    facts_by_slot: dict[tuple[str, int | None], set] = field(default_factory=dict)
    """
    The facts a transport for a slot of a set states, by the slot's key and the set.
    """

    failing: tuple[str, int | None] | None = None
    """
    The slot of a set whose transport fails, if any.
    """

    transported: list[tuple[str, int | None]] = field(default_factory=list)
    """
    Each slot of a set a transport was asked for, in order.
    """

    def transport(
        self, *, stereotype: ActivityStereotype, step: StepToCarryOut, slot_key: str
    ) -> TransportOutcome:
        slot = (slot_key, step.set_number)
        self.transported.append(slot)
        if slot == self.failing:
            return TransportOutcome(
                rehearsals=[],
                carried_out=None,
                thing=None,
                arm=None,
                no_spot_reasons={},
            )
        self.home.facts |= self.facts_by_slot.get(slot, set())
        return TransportOutcome(
            rehearsals=[],
            carried_out=PlanOutcome(),
            thing=None,
            arm=None,
            no_spot_reasons={},
        )


# %% the activity and its home
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    """
    :return: The profiles of the shipped ontologies.
    """
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


def home_with_nothing_laid() -> HomeOfStatedFacts:
    """
    :return: A home with two plates, two forks, two seats and a table, nothing laid.
    """
    return HomeOfStatedFacts(
        things_by_kind={
            HeldKind.PLATE: ["plate_a", "plate_b"],
            HeldKind.FORK: ["fork_a", "fork_b"],
            HeldKind.SEAT: ["seat_a", "seat_b"],
            HeldKind.TABLE: ["table"],
        }
    )


def written_for(
    *,
    home: HomeOfStatedFacts,
    profiles: ActionProfiles,
    bringing: tuple[NeededThing, ...] | None = None,
) -> ActivityStereotype:
    """
    :param bringing: The things the steps bring, when not the plate and then the fork.
    :return: Setting a table for two as written for the home, with its steps.
    """
    stereotype = table_for_two_in_home(profiles=profiles)
    writer_stating(
        statement=steps_statement(bringing=bringing), profiles=profiles
    ).write_steps(
        stereotype=stereotype,
        instructions=instructions(),
        goal_check=GoalChecker(home=home).check(stereotype=stereotype),
    )
    return stereotype


def laying_everything() -> dict[tuple[str, int | None], set]:
    """
    :return: The facts each transport states: a plate in front of each seat, its fork
        left of it.
    """
    return {
        (NeededThing.PLATE, 0): {
            (RelationDefinition.IN_FRONT_OF, ("plate_a", "seat_a"))
        },
        (NeededThing.FORK, 0): {
            (RelationDefinition.LEFT_OF, ("fork_a", "plate_a", "seat_a"))
        },
        (NeededThing.PLATE, 1): {
            (RelationDefinition.IN_FRONT_OF, ("plate_b", "seat_b"))
        },
        (NeededThing.FORK, 1): {
            (RelationDefinition.LEFT_OF, ("fork_b", "plate_b", "seat_b"))
        },
    }


def carried_out(
    *,
    profiles: ActionProfiles,
    bringing: tuple[NeededThing, ...] | None = None,
    **stated: Any,
) -> tuple[ActivityOutcome, TransporterStatingFacts]:
    """
    :param stated: How the transporter states facts and where it fails.
    :return: How carrying out the activity in a home with nothing laid ended, and the
        transporter it used.
    """
    home = home_with_nothing_laid()
    stereotype = written_for(home=home, profiles=profiles, bringing=bringing)
    transporter = TransporterStatingFacts(home=home, **stated)
    outcome = TransportsForActivity(
        home=home, stereotype=stereotype, transporter=transporter
    ).run()
    return outcome, transporter


def slots_transported(*, outcome: ActivityOutcome) -> list[tuple[str, int | None]]:
    """
    :return: The slot of a set each transport of the outcome was for, in order.
    """
    return [
        (transport.slot_key, transport.step.set_number)
        for transport in outcome.transports
    ]


# %% carrying out the activity
def test_every_slot_is_brought_in_the_order_of_the_draft_until_the_goal_is_reached(
    profiles: ActionProfiles,
) -> None:
    outcome, transporter = carried_out(
        profiles=profiles, facts_by_slot=laying_everything()
    )

    assert outcome.ending is ActivityEnding.GOAL_REACHED
    assert slots_transported(outcome=outcome) == list(laying_everything())
    assert outcome.goal_check.is_done


def test_the_draft_is_drawn_anew_so_a_slot_filled_on_the_way_is_not_brought_again(
    profiles: ActionProfiles,
) -> None:
    facts = laying_everything()
    facts[(NeededThing.PLATE, 0)] |= facts.pop((NeededThing.PLATE, 1))

    outcome, transporter = carried_out(profiles=profiles, facts_by_slot=facts)

    assert outcome.ending is ActivityEnding.GOAL_REACHED
    assert transporter.transported == [
        (NeededThing.PLATE, 0),
        (NeededThing.FORK, 0),
        (NeededThing.FORK, 1),
    ]


def test_a_transport_that_fails_stops_the_activity(profiles: ActionProfiles) -> None:
    outcome, transporter = carried_out(
        profiles=profiles,
        facts_by_slot=laying_everything(),
        failing=(NeededThing.FORK, 0),
    )

    assert outcome.ending is ActivityEnding.TRANSPORT_FAILED
    assert slots_transported(outcome=outcome) == [
        (NeededThing.PLATE, 0),
        (NeededThing.FORK, 0),
    ]


def test_a_transport_that_succeeds_but_leaves_its_slot_open_stops_the_activity(
    profiles: ActionProfiles,
) -> None:
    facts = laying_everything()
    del facts[(NeededThing.FORK, 0)]

    outcome, transporter = carried_out(profiles=profiles, facts_by_slot=facts)

    assert outcome.ending is ActivityEnding.SLOT_STILL_OPEN
    assert slots_transported(outcome=outcome)[-1] == (NeededThing.FORK, 0)


def test_slots_no_step_brings_a_thing_for_stop_the_activity(
    profiles: ActionProfiles,
) -> None:
    home = home_with_nothing_laid()
    stereotype = written_for(home=home, profiles=profiles)
    (plate_step,) = [
        each
        for each in stereotype.description.has_step
        if stereotype.identifier(fragment=each) == step_name(key=NeededThing.PLATE)
    ]
    plate_step.directly_precedes = []
    stereotype.description.has_step = [plate_step]
    transporter = TransporterStatingFacts(home=home, facts_by_slot=laying_everything())

    outcome = TransportsForActivity(
        home=home, stereotype=stereotype, transporter=transporter
    ).run()

    assert outcome.ending is ActivityEnding.NO_STEP_LEFT
    assert slots_transported(outcome=outcome) == [
        (NeededThing.PLATE, 0),
        (NeededThing.PLATE, 1),
    ]
    assert not outcome.goal_check.is_done


def test_an_activity_already_done_needs_no_transport(profiles: ActionProfiles) -> None:
    home = home_with_nothing_laid()
    stereotype = written_for(home=home, profiles=profiles)
    for facts in laying_everything().values():
        home.facts |= facts
    transporter = TransporterStatingFacts(home=home)

    outcome = TransportsForActivity(
        home=home, stereotype=stereotype, transporter=transporter
    ).run()

    assert outcome.ending is ActivityEnding.GOAL_REACHED
    assert outcome.transports == []


# %% the robot carrying the transports out
def test_a_transport_of_the_robot_that_finds_no_spot_stops_the_activity(
    profiles: ActionProfiles,
) -> None:
    world = Pr2InApartmentWithTableware().create_world()
    belief_state = BeliefState(world=world)
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    (plate,) = [
        plate
        for plate in world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    home = BelievedHome(belief_state=belief_state)
    stereotype = table_for_two_in_home(profiles=profiles)
    writer_stating(statement=steps_statement(), profiles=profiles).write_steps(
        stereotype=stereotype,
        instructions=instructions(),
        goal_check=GoalChecker(home=home).check(stereotype=stereotype),
    )

    def choosing_the_plain_way(slots: list[Slot]) -> list[dict[str, Any]]:
        return [{way_path(): StandAndPickUpAction}]

    def fetching(slots: list[Slot]) -> list[dict[str, Any]]:
        return [
            {
                fetch_path("navigate", "planar_goal_pose"): Pose2D.from_xy_yaw(
                    x=1.75, y=2.8, yaw=0.0, reference_frame=world.root
                ),
                fetch_path("pick_up", "grasp_candidate"): grasp,
                fetch_path("pick_up", "arm"): robot.left_arm,
            }
            for grasp in belief_state.grasps.grasps_of(graspable=plate)
        ]

    orchestrator = OrchestratorAnsweringFromTheSlots(
        answers=[choosing_the_plain_way, fetching],
        subagents=[
            BeliefStateSubAgent(belief_state=belief_state, client=ScriptedToolClient())
        ],
    )

    outcome = TransportsForActivity(
        home=home,
        stereotype=stereotype,
        transporter=RobotTransporter(
            belief_state=belief_state,
            robot=robot,
            orchestrator=orchestrator,
            runner=TrialRunnerPlacingTheThing(),
        ),
    ).run()

    assert outcome.ending is ActivityEnding.TRANSPORT_FAILED
    assert slots_transported(outcome=outcome) == [(NeededThing.PLATE, 0)]
    assert outcome.transports[0].outcome.no_spot_reasons == {
        belief_state.handles.handle_of(individual=plate): NoSpotReason.NO_SUPPORT_STATED
    }
