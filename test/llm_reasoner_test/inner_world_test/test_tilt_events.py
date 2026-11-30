"""
How far a watched body leans from upright while a world changes: the tilt told to start
when it leans beyond its upright tolerance and to end when it stands upright again, and
the flow read off the tilt told to start when it reaches the flow-onset tilt.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from llm_reasoner.inner_world.monitors import SituationMonitor, WatchedBodies
from llm_reasoner.inner_world.observed_runs import ForwardRunObserver
from llm_reasoner.inner_world.situations import DetectedEvent, SimulatedRun
from llm_reasoner.inner_world.tilt_watches import FlowOnsetWatch, UprightWatch
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)

from .box_worlds import BoxOnATable


# %% the events of a tilt
def tilt_events(*, run: SimulatedRun) -> list[DetectedEvent]:
    """
    :return: The tilts that started and ended in the run, in the order they were told.
    """
    return [
        event
        for event in run.detected_events
        if event.kind in (DetectedEventKind.TILT_STARTED, DetectedEventKind.TILT_ENDED)
    ]


@pytest.fixture
def tilt_monitor(box_on_a_table: BoxOnATable) -> SituationMonitor:
    """
    :return: A monitor of the box, in the believed world itself, watching it lean.
    """
    return SituationMonitor(
        world=box_on_a_table.world,
        bodies=[box_on_a_table.box],
        tilt_watches=[UprightWatch(body=box_on_a_table.box)],
    )


# %% leaning
def test_a_tilt_lasts_from_leaning_beyond_upright_until_upright_again(
    tilt_monitor, box_on_a_table
):
    for second, pitch in enumerate([0.0, 0.0, 0.3, 0.5, 0.0]):
        box_on_a_table.put_box(z=0.6, pitch=pitch)
        tilt_monitor.observe(time=float(second))

    box = box_on_a_table.box.id
    assert tilt_events(run=tilt_monitor.observed_run(until=5.0)) == [
        DetectedEvent(
            kind=DetectedEventKind.TILT_STARTED, individuals=(box,), second=2.0
        ),
        DetectedEvent(
            kind=DetectedEventKind.TILT_ENDED, individuals=(box,), second=4.0
        ),
    ]


def test_a_lean_within_the_upright_tolerance_is_no_tilt(tilt_monitor, box_on_a_table):
    lean = UprightWatch(body=box_on_a_table.box).upright_tolerance / 2
    for second, pitch in enumerate([0.0, lean, -lean, 0.0]):
        box_on_a_table.put_box(z=0.6, pitch=pitch)
        tilt_monitor.observe(time=float(second))

    assert tilt_events(run=tilt_monitor.observed_run(until=4.0)) == []


def test_a_body_leaning_when_first_observed_starts_tilting_then(
    tilt_monitor, box_on_a_table
):
    box_on_a_table.put_box(z=0.6, pitch=0.3)
    tilt_monitor.observe(time=0.0)

    assert tilt_events(run=tilt_monitor.observed_run(until=0.0)) == [
        DetectedEvent(
            kind=DetectedEventKind.TILT_STARTED,
            individuals=(box_on_a_table.box.id,),
            second=0.0,
        ),
    ]


# %% falling flat
def test_a_box_set_down_leaning_stands_upright_once_it_falls_flat(
    mirror, box_on_a_table
):
    """
    The box set down on one edge, leaning by 0.3 rad, falls onto its face in the
    hypothetical world its watch is carried into.
    """
    box_on_a_table.put_box(z=0.12, pitch=0.3)
    with mirror.hypothetical_world() as hypothetical:
        run = ForwardRunObserver(
            hypothetical=hypothetical,
            watched=WatchedBodies(
                bodies=[box_on_a_table.box],
                tilt_watches=[UprightWatch(body=box_on_a_table.box)],
            ),
        ).observed_run(duration=timedelta(seconds=2))

    started, ended = tilt_events(run=run)
    assert started == DetectedEvent(
        kind=DetectedEventKind.TILT_STARTED,
        individuals=(box_on_a_table.box.id,),
        second=0.0,
    )
    assert ended.kind is DetectedEventKind.TILT_ENDED
    assert ended.individuals == (box_on_a_table.box.id,)
    assert 0.0 < ended.second < 2.0


# %% flow read off the tilt
@pytest.fixture
def flow_monitor(box_on_a_table: BoxOnATable) -> SituationMonitor:
    """
    :return: A monitor of the box, in the believed world itself, watching it lean and
        reading the flow off its tilt as if it let its content out from 0.4 rad on.
    """
    return SituationMonitor(
        world=box_on_a_table.world,
        bodies=[box_on_a_table.box],
        tilt_watches=[
            UprightWatch(body=box_on_a_table.box),
            FlowOnsetWatch(body=box_on_a_table.box, flow_onset_tilt=0.4),
        ],
    )


def test_a_flow_lasts_from_the_flow_onset_tilt_until_tilted_back_below_it(
    flow_monitor, box_on_a_table
):
    for second, pitch in enumerate([0.0, 0.3, 0.5, 0.6, 0.3, 0.0]):
        box_on_a_table.put_box(z=0.6, pitch=pitch)
        flow_monitor.observe(time=float(second))

    box = box_on_a_table.box.id
    assert [
        event
        for event in flow_monitor.observed_run(until=6.0).detected_events
        if event.kind
        not in (DetectedEventKind.ROTATION_STARTED, DetectedEventKind.ROTATION_ENDED)
    ] == [
        DetectedEvent(kind=kind, individuals=(box,), second=second)
        for kind, second in [
            (DetectedEventKind.TILT_STARTED, 1.0),
            (DetectedEventKind.FLOW_STARTED, 2.0),
            (DetectedEventKind.FLOW_ENDED, 4.0),
            (DetectedEventKind.TILT_ENDED, 5.0),
        ]
    ]


def test_a_tilt_short_of_the_flow_onset_lets_nothing_flow(flow_monitor, box_on_a_table):
    for second, pitch in enumerate([0.0, 0.3, 0.0]):
        box_on_a_table.put_box(z=0.6, pitch=pitch)
        flow_monitor.observe(time=float(second))

    assert [
        event.kind
        for event in flow_monitor.observed_run(until=3.0).detected_events
        if event.kind in (DetectedEventKind.FLOW_STARTED, DetectedEventKind.FLOW_ENDED)
    ] == []
