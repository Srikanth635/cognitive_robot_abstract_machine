"""
A hypothetical world run forward and observed after each step: what holds in it and what
happens in it, at the seconds of the run.
"""

from __future__ import annotations

import math
from datetime import timedelta

import pytest

from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.observed_runs import ForwardRunObserver
from llm_reasoner.inner_world.situations import TimeSpan
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)

from .box_worlds import BoxOnATable
from .test_situation_monitor import touching


# %% falling
def landing_second(*, box_on_a_table: BoxOnATable, height: float) -> float:
    """
    :return: When the box, let go with its middle at the height, reaches the table.
    """
    return math.sqrt(2 * (height - box_on_a_table.standing_height) / 9.81)


def test_a_box_at_rest_touches_the_table_throughout(mirror, box_on_a_table):
    with mirror.hypothetical_world() as hypothetical:
        run = ForwardRunObserver(
            hypothetical=hypothetical,
            watched=WatchedBodies(bodies=[box_on_a_table.box]),
        ).observed_run(duration=timedelta(seconds=0.5))

    contacts = [
        held.span
        for held in run.held_situations
        if held.situation.relation is RelationDefinition.IN_CONTACT_WITH
    ]
    assert contacts == [TimeSpan(start=0.0, end=0.5)]
    assert run.detected_events == []


def test_a_dropped_box_lands_when_it_falls_onto_the_table(mirror, box_on_a_table):
    """
    The box let go at 0.3 m touches the table, and is supported by it, from the second
    free fall takes it there on.
    """
    box_on_a_table.put_box(z=0.3)
    with mirror.hypothetical_world() as hypothetical:
        run = ForwardRunObserver(
            hypothetical=hypothetical,
            watched=WatchedBodies(bodies=[box_on_a_table.box]),
        ).observed_run(duration=timedelta(seconds=1))

    landed = landing_second(box_on_a_table=box_on_a_table, height=0.3)
    (contact,) = [
        held
        for held in run.held_situations
        if held.situation.relation is RelationDefinition.IN_CONTACT_WITH
    ]
    assert contact.situation.individuals == touching(
        first=box_on_a_table.box.id, second=box_on_a_table.table.id
    )
    assert contact.span.start == pytest.approx(landed, abs=0.03)
    assert contact.span.end == 1.0
    (support,) = [
        held
        for held in run.held_situations
        if held.situation.relation is RelationDefinition.SUPPORTS
    ]
    assert support.situation.individuals == (
        box_on_a_table.table.id,
        box_on_a_table.box.id,
    )
    assert support.span.start == pytest.approx(landed, abs=0.03)
    assert support.span.end == 1.0


def test_a_dropped_box_is_told_to_start_moving_before_it_lands(mirror, box_on_a_table):
    box_on_a_table.put_box(z=0.3)
    with mirror.hypothetical_world() as hypothetical:
        run = ForwardRunObserver(
            hypothetical=hypothetical,
            watched=WatchedBodies(bodies=[box_on_a_table.box]),
        ).observed_run(duration=timedelta(seconds=1))

    first = run.detected_events[0]
    assert first.kind is DetectedEventKind.TRANSLATION_STARTED
    assert first.individuals == (box_on_a_table.box.id,)
    assert first.second < landing_second(box_on_a_table=box_on_a_table, height=0.3)


def test_a_run_lasts_as_long_as_asked_and_leaves_the_believed_world(
    mirror, box_on_a_table
):
    box_on_a_table.put_box(z=0.3)
    with mirror.hypothetical_world() as hypothetical:
        run = ForwardRunObserver(
            hypothetical=hypothetical,
            watched=WatchedBodies(bodies=[box_on_a_table.box]),
        ).observed_run(duration=timedelta(seconds=0.4))

    assert run.duration == 0.4
    assert float(box_on_a_table.box.global_pose.z) == pytest.approx(0.3)
