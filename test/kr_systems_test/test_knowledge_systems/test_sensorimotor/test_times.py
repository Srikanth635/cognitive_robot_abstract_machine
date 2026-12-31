"""When an event is predicted, and what it means if it comes at another time."""

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems.knowledge_systems.sensorimotor import (
    Movement,
    Observation,
    Outcome,
    PredictedAt,
    Remembered,
    SensorimotorEvent,
    SensorimotorSystem,
    compare,
)

HAND, TABLE = "gripper", "table"


@pytest.fixture
def system():
    return SensorimotorSystem()


def put_down(system, touches=None, begins=10.0, takes=1.0, ends=None, now=None, is_over=False, thing="mug"):
    """Going down onto the table.  It gives back the predicted contact."""
    action = system.expect("Placing", object=thing, support=TABLE, hand=HAND, kind="Mug")
    event = action.event_ending("Transport")
    event.movement = Movement(begins=begins, takes=takes, ends=ends)
    seen = [] if touches is None else [Observation(makes_contact=True, tracked_object=thing, with_object=TABLE, at=touches)]
    compare(action, seen, now=now, is_over=is_over)
    system.learn_from(action)
    return event


def test_without_a_movement_there_is_no_time(system):
    event = system.expect("Placing", object="mug").event_ending("Transport")
    assert event.predicted is None


def test_the_first_time_only_the_movement_tells(system):
    assert put_down(system, now=12.0).outcome is Outcome.NOT_YET  # it still goes on
    assert put_down(system, now=12.05, ends=12.0).outcome is Outcome.NOT_YET
    assert put_down(system, now=12.2, ends=12.0).outcome is Outcome.MISSING


def test_before_the_movement_is_too_early(system):
    assert put_down(system, touches=9.0).outcome is Outcome.TOO_EARLY
    assert system.memory.entries == []  # it tells nothing about the movement


def test_the_next_time_it_has_a_moment(system):
    put_down(system, touches=11.2)
    event = put_down(system, begins=20.0, takes=1.1)  # a little further
    assert event.predicted.at == pytest.approx(21.32)
    assert put_down(system, thing="another mug").predicted.at == pytest.approx(11.2)


@pytest.mark.parametrize(("touches", "outcome"), [(10.5, Outcome.TOO_EARLY), (11.1, Outcome.AS_PREDICTED), (11.6, Outcome.TOO_LATE)])
def test_at_another_moment(system, touches, outcome):
    put_down(system, touches=11.0)
    assert put_down(system, touches=touches).outcome is outcome


def test_it_is_missed_while_the_movement_goes_on(system):
    put_down(system, touches=11.0)
    assert put_down(system, now=11.3).outcome is Outcome.NOT_YET
    assert put_down(system, now=11.4).outcome is Outcome.MISSING
    assert put_down(system, now=11.2, ends=11.0).outcome is Outcome.MISSING  # sooner, if nothing more can come of it


def test_an_odd_time_counts_half(system):
    put_down(system, touches=11.0)
    put_down(system, touches=11.05)
    [pace] = system.memory.entries
    assert pace.value == 1.0
    put_down(system, touches=11.6)
    [pace] = system.memory.entries
    assert pace.value == pytest.approx(1.3)


def test_a_much_slower_movement_is_only_known_between_two_times(system):
    put_down(system, touches=11.2)
    slow = put_down(system, begins=20.0, takes=3.0)  # it takes three times as long, or a part of it does not depend on the speed
    assert slow.predicted.at is None
    assert slow.predicted.earliest == pytest.approx(20.8) and slow.predicted.latest == pytest.approx(24.6)
    assert put_down(system, touches=12.0, takes=3.0).outcome is Outcome.AS_PREDICTED
    [pace] = system.memory.entries
    assert pace.value == pytest.approx(2 / 3) and pace.took == 3.0  # from now on it is known for slow ones
    assert put_down(system, takes=3.0).predicted.at == pytest.approx(12.0)


def test_a_pace_without_its_movement_is_not_used(tmp_path):
    """Files from before 0.3.0 do not say how long the movements took."""
    path = tmp_path / "felt.json"
    path.write_text('{"remembered": [{"thing": "mug", "kind": "Mug", "property": "pace of Transport", "value": 9.0}, {"thing": "mug", "kind": "Mug", "property": "weight", "value": 0.3}]}')
    assert [each.property for each in SensorimotorSystem(remembered=path).memory.entries] == ["weight"]


def test_queries(system):
    put_down(system, touches=11.0)
    action = system.expect("Placing", object="mug")
    action.event_ending("Transport").movement = Movement(begins=20.0, takes=1.0)
    event = variable(SensorimotorEvent, action.events)
    at = PredictedAt(event=event)
    assert [each.phase for each in entity(event).where(at != None, at < 21.5).tolist()] == ["Transport"]  # noqa: E711
    known = variable(Remembered, system.memory.entries)
    assert len(entity(known).where(known.property == "pace of Transport").tolist()) == 1


def test_a_wrong_place_is_not_a_wrong_time(system):
    put_down(system, touches=11.0)
    late = put_down(system, touches=12.5, ends=11.05)  # it was lower, and the hand had to go on
    early = system.expect("Placing", object="mug", support=TABLE, hand=HAND)
    contact = early.event_ending("Transport")
    contact.movement = Movement(begins=10.0, takes=1.0, left=0.03)  # it was higher
    compare(early, [Observation(makes_contact=True, tracked_object="mug", with_object=TABLE, at=10.4)])
    system.learn_from(early)
    assert (late.outcome, contact.outcome) == (Outcome.TOO_LATE, Outcome.TOO_EARLY)
    [pace] = system.memory.entries
    assert pace.value == 1.0


def test_less_in_it_is_not_a_wrong_time(system):
    def pour(begins_at, level):
        action = system.expect("Pouring", object="carton", goal="mug", contents="milk", cues={"fill level": 0.9})
        event = action.event_ending("Tilt")
        event.movement = Movement(begins=0.0, takes=2.0)
        seen = Observation(makes_contact=True, tracked_object="milk", with_object="mug", at=begins_at, measured={"fill level": level})
        compare(action, [seen])
        return event, system.learn_from(action)

    assert pour(5.6, 0.5)[1] == []  # also the first time
    event, [pace] = pour(2.0, 0.9)
    assert event.outcome is Outcome.AS_PREDICTED and event.surprises == [] and pace.value == 1.0
    event, new = pour(5.6, 0.5)
    assert event.outcome is Outcome.TOO_LATE and new == []
    [surprise] = event.surprises
    assert (surprise.predicted, surprise.measured) == (0.9, 0.5)
