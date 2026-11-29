"""
What segmind's detectors find to happen in a world while it changes: events, in the
ontology's terms, at the second they were detected.
"""

from __future__ import annotations

from llm_reasoner.inner_world.situations import DetectedEvent
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)


# %% events
def test_a_motion_is_told_when_it_is_detected(monitor, box_on_a_table):
    """
    A box that was moved is told to have started moving, and to have stopped once it
    stays where it is.
    """
    for second in range(8):
        if second == 3:
            box_on_a_table.put_box(z=0.6)
        monitor.observe(time=float(second))

    box = box_on_a_table.box.id
    assert monitor.observed_run(until=8.0).detected_events == [
        DetectedEvent(
            kind=DetectedEventKind.TRANSLATION_STARTED, individuals=(box,), second=3.0
        ),
        DetectedEvent(
            kind=DetectedEventKind.TRANSLATION_ENDED, individuals=(box,), second=6.0
        ),
    ]


def test_a_slow_motion_is_told_however_often_it_is_observed(monitor, box_on_a_table):
    """
    A box moved by 8 cm a second, observed every 0.01 seconds, is told to have started
    moving once it moved 5 mm, and to have stopped once it moved less than that for 1.5
    seconds.
    """
    period = 0.01
    monitor.set_observation_period(period=period)
    for observation in range(460):
        moved = min(max(observation - 200, 0), 100)
        box_on_a_table.put_box(z=0.6 + 0.0008 * moved)
        monitor.observe(time=observation * period)

    box = box_on_a_table.box.id
    assert monitor.observed_run(until=4.6).detected_events == [
        DetectedEvent(
            kind=DetectedEventKind.TRANSLATION_STARTED,
            individuals=(box,),
            second=207 * period,
        ),
        DetectedEvent(
            kind=DetectedEventKind.TRANSLATION_ENDED,
            individuals=(box,),
            second=444 * period,
        ),
    ]


def test_a_motion_from_the_start_on_is_told(monitor, box_on_a_table):
    """
    A box that rested at the start and moved by 1 cm right after is told to have started
    moving at once, before as many observations as motion is told over were made.
    """
    period = 0.01
    monitor.set_observation_period(period=period)
    monitor.observe_start_at_rest(time=0.0)
    box_on_a_table.put_box(z=box_on_a_table.standing_height + 0.01)
    monitor.observe(time=period)

    assert monitor.observed_run(until=period).detected_events == [
        DetectedEvent(
            kind=DetectedEventKind.TRANSLATION_STARTED,
            individuals=(box_on_a_table.box.id,),
            second=period,
        )
    ]
