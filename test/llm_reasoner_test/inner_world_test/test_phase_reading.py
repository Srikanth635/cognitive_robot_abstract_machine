"""
The phases a run went through, read from the events that happened in it to the thing an
action acts on, in the order the ontology chains the kinds of phase of the action.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState

from llm_reasoner.inner_world.exceptions import PhasesWithoutOrder
from llm_reasoner.inner_world.phase_reading import (
    MissingEvent,
    PhaseChain,
    PhaseReader,
    ProfiledPhaseReader,
    ReadPhase,
)
from llm_reasoner.inner_world.situations import DetectedEvent, SimulatedRun, TimeSpan
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from ..development_world.pouring_scene import PouringScene


# %% runs made of events
def run_of(
    *, events: list[tuple[DetectedEventKind, float]], individual: UUID
) -> SimulatedRun:
    """
    :param events: What happened to the individual, each at its second.
    :return: A run in which only those events happened.
    """
    return SimulatedRun(
        held_situations=[],
        detected_events=[
            DetectedEvent(kind=kind, individuals=(individual,), second=second)
            for kind, second in events
        ],
        duration=max((second for _, second in events), default=0.0),
    )


@pytest.fixture
def source() -> UUID:
    """
    :return: The id of the thing poured from.
    """
    return uuid4()


@pytest.fixture
def pouring_reader() -> PhaseReader:
    """
    :return: The reader of the phases of a pouring.
    """
    return PhaseReader(action_kind=ActionKind.POURING)


# %% the order of the phases
def test_each_phase_of_a_pouring_begins_at_the_event_the_one_before_ends_at():
    ordered = PhaseChain.from_action_kind(
        action_kind=ActionKind.POURING
    ).ordered_kinds()

    assert set(ordered) == {
        kind for kind in PhaseKind if kind.action_kind is ActionKind.POURING
    }
    assert [kind.beginning_event_kind for kind in ordered[1:]] == [
        kind.ending_event_kind for kind in ordered[:-1]
    ]


def test_kinds_of_phase_that_leave_a_gap_have_no_order():
    with pytest.raises(PhasesWithoutOrder):
        PhaseChain(
            kinds=frozenset({PhaseKind.APPROACH, PhaseKind.STEADY_POUR})
        ).ordered_kinds()


def test_no_kinds_of_phase_are_in_no_order():
    assert PhaseChain(kinds=frozenset()).ordered_kinds() == []


# %% reading the phases
def test_a_whole_pouring_goes_through_every_phase(pouring_reader, source):
    run = run_of(
        events=[
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_STARTED, 2.0),
            (DetectedEventKind.FLOW_STARTED, 3.0),
            (DetectedEventKind.FLOW_ENDED, 4.0),
            (DetectedEventKind.TILT_ENDED, 5.0),
            (DetectedEventKind.TRANSLATION_ENDED, 6.0),
        ],
        individual=source,
    )

    reading = pouring_reader.read_phases(run=run, individual=source)

    assert reading.phases == [
        ReadPhase(kind=kind, span=TimeSpan(start=start, end=start + 1.0))
        for kind, start in [
            (PhaseKind.APPROACH, 1.0),
            (PhaseKind.TILT_TO_FLOW_ONSET, 2.0),
            (PhaseKind.STEADY_POUR, 3.0),
            (PhaseKind.RETURN_UPRIGHT, 4.0),
            (PhaseKind.WITHDRAW, 5.0),
        ]
    ]
    assert reading.missing_event is None


def test_a_pouring_never_tilted_back_misses_the_flow_ending(pouring_reader, source):
    run = run_of(
        events=[
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_STARTED, 2.0),
            (DetectedEventKind.FLOW_STARTED, 3.0),
        ],
        individual=source,
    )

    reading = pouring_reader.read_phases(run=run, individual=source)

    assert [phase.kind for phase in reading.phases] == [
        PhaseKind.APPROACH,
        PhaseKind.TILT_TO_FLOW_ONSET,
    ]
    assert reading.missing_event == MissingEvent(
        phase=PhaseKind.STEADY_POUR, event=DetectedEventKind.FLOW_ENDED
    )


def test_a_phase_begins_no_earlier_than_the_one_before_it_ends(pouring_reader, source):
    """
    A tilt before the source started to move begins no phase.
    """
    run = run_of(
        events=[
            (DetectedEventKind.TILT_STARTED, 0.5),
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_STARTED, 2.0),
        ],
        individual=source,
    )

    (approach,) = pouring_reader.read_phases(run=run, individual=source).phases

    assert approach == ReadPhase(
        kind=PhaseKind.APPROACH, span=TimeSpan(start=1.0, end=2.0)
    )


def test_no_phase_is_read_after_one_that_was_not_found(pouring_reader, source):
    """
    A source standing upright again and stopping after it was moved, without having
    tilted, has not withdrawn from a pour.
    """
    run = run_of(
        events=[
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_ENDED, 2.0),
            (DetectedEventKind.TRANSLATION_ENDED, 3.0),
        ],
        individual=source,
    )

    reading = pouring_reader.read_phases(run=run, individual=source)

    assert reading.phases == []
    assert reading.missing_event == MissingEvent(
        phase=PhaseKind.APPROACH, event=DetectedEventKind.TILT_STARTED
    )


def test_what_happens_to_another_thing_begins_no_phase(pouring_reader, source):
    run = run_of(
        events=[
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_STARTED, 2.0),
        ],
        individual=uuid4(),
    )

    reading = pouring_reader.read_phases(run=run, individual=source)

    assert reading.phases == []


# %% the phases of an action whose class a profile describes
@pytest.fixture
def pouring(pouring_scene: PouringScene) -> PouringAction:
    """
    :return: Pouring the cup into the bowl with the right arm.
    """
    return PouringAction(
        arm=pouring_scene.robot.right_arm,
        target_container=pouring_scene.bowl.root,
        source_container=pouring_scene.cup,
    )


def test_the_phases_of_a_profiled_action_are_read_for_the_body_furthest_through(
    profiled_phase_reader: ProfiledPhaseReader,
    pouring: PouringAction,
    pouring_scene: PouringScene,
    pouring_reader: PhaseReader,
):
    cup = pouring_scene.cup.root
    run = run_of(
        events=[
            (DetectedEventKind.TRANSLATION_STARTED, 1.0),
            (DetectedEventKind.TILT_STARTED, 2.0),
        ],
        individual=cup.id,
    )

    reading = profiled_phase_reader.read_action_phases(
        action=pouring, run=run, bodies=[pouring_scene.bowl.root, cup]
    )

    assert reading == pouring_reader.read_phases(run=run, individual=cup.id)


def test_an_action_no_profile_describes_has_no_phases_read(profiled_phase_reader):
    reading = profiled_phase_reader.read_action_phases(
        action=MoveTorsoAction(torso_state=TorsoState.HIGH),
        run=run_of(events=[], individual=uuid4()),
        bodies=[],
    )

    assert reading is None
