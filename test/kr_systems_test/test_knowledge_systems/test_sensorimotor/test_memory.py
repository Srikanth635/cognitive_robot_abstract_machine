"""What is remembered of a thing, and how it changes the next prediction."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems import Trust
from kr_systems.knowledge_systems.sensorimotor import (
    FLANAGAN_2006,
    OURS,
    HappenedAsPredicted,
    ImpossibleValue,
    LiftOff,
    Movement,
    Observation,
    Outcome,
    PredictedValue,
    Remembered,
    SensorimotorError,
    SensorimotorEvent,
    SensorimotorSystem,
    Source,
    advice,
    compare,
)

HAND, TABLE = "gripper", "table"


@pytest.fixture
def system():
    return SensorimotorSystem()


def lift(system, thing="mug", weighs=None, friction=None, kind="Mug", **how):
    """One lift, with what is felt at it.  It gives back the action and what is new."""
    cues, expected_between, at = how.get("cues"), how.get("expected_between"), how.get("at", 2.0)
    action = system.expect("PickingUp", object=thing, support=TABLE, hand=HAND, kind=kind, cues=cues)
    seen = [
        Observation(makes_contact=True, tracked_object=thing, with_object=HAND, at=1.0, measured=friction and {"friction": friction}),
        Observation(makes_contact=False, tracked_object=thing, with_object=TABLE, at=at, measured=weighs and {"weight": weighs}),
    ]
    compare(action, seen if at else seen[:1], is_over=True, expected_between=expected_between)
    return action, system.learn_from(action)


def weight(system, thing="mug", **how):
    return system.expect("PickingUp", object=thing, **how).event_ending("Lift").beliefs["weight"]


def test_nothing_is_known_of_a_thing_never_touched(system):
    assert (weight(system).value, weight(system).source) == (None, Source.NOTHING)


def test_one_lift_is_enough(system):
    lift(system, weighs=0.3)
    assert (weight(system).value, weight(system).source) == (0.3, Source.THIS_THING)
    heavier, [new] = lift(system, weighs=0.45)
    assert heavier.event_ending("Lift").outcome is Outcome.TOO_LATE and "heavier" in advice(heavier)[0]
    assert (new.value, new.source) == (0.45, FLANAGAN_2006) and weight(system).value == 0.45
    again, new = lift(system, weighs=0.45)
    assert new == [] and advice(again) == [] and again.problems == []


def test_lighter_than_remembered(system):
    lift(system, weighs=0.45)
    action, _ = lift(system, weighs=0.3)
    assert action.event_ending("Lift").outcome is Outcome.TOO_EARLY and "lighter" in advice(action)[0]


def test_a_small_difference_is_no_surprise(system):
    lift(system, weighs=0.3)
    assert lift(system, weighs=0.31)[1] == [] and weight(system).value == 0.3


def test_a_cue_counts_until_it_was_lifted(system):
    assert (weight(system, cues={"weight": 0.2}).value, weight(system, cues={"weight": 0.2}).source) == (0.2, Source.CUE)
    lift(system, weighs=0.5, cues={"weight": 0.2})
    assert weight(system, cues={"weight": 0.2}).value == 0.5


def test_a_cue_that_was_right_is_remembered_too(system):
    [new] = lift(system, weighs=0.2, cues={"weight": 0.2})[1]
    assert new.value == 0.2 and weight(system).source is Source.THIS_THING


def test_others_of_its_kind(system):
    lift(system, "red mug", weighs=0.3)
    lift(system, "blue mug", weighs=0.5)
    belief = weight(system, "new mug", kind="Mug")
    assert (belief.value, belief.source) == (pytest.approx(0.4), Source.ITS_KIND)
    assert weight(system, "red mug", kind="Mug").value == 0.3 and weight(system, "plate", kind="Plate").value is None


def test_without_a_sensor_only_the_side_is_known(system):
    late = {"expected_between": {"Lift": (1.5, 2.5)}, "cues": {"weight": 0.3}}
    _, [new] = lift(system, at=3.5, **late)
    assert (new.value, new.more_than, new.source) == (None, 0.3, OURS)
    assert weight(system, cues={"weight": 0.3}).value is None  # the cue was wrong
    assert weight(system, cues={"weight": 0.6}).value == 0.6
    _, [new] = lift(system, at=1.2, expected_between=late["expected_between"], cues={"weight": 0.6})
    assert (new.more_than, new.less_than) == (0.3, 0.6)


def test_too_heavy_to_lift(system):
    _, [new] = lift(system, at=None, cues={"weight": 0.3})
    assert new.more_than == 0.3


def test_friction_is_learned_at_the_first_touch(system):
    lift(system, friction=0.8)
    action, [new] = lift(system, friction=0.4)
    assert new.property == "friction" and "grip more firmly" in advice(action)[0]
    assert action.event_ending("Reach").outcome is Outcome.AS_PREDICTED  # it came in time, and felt different
    event = variable(SensorimotorEvent, action.events)
    assert "Reach" not in [each.phase for each in entity(event).where(HappenedAsPredicted(event=event)).tolist()]


def test_slipping_means_less_friction(system):
    lift(system, friction=0.8)
    action = system.expect("PickingUp", object="mug", support=TABLE, hand=HAND)
    seen = [(True, HAND), (False, TABLE), (False, HAND)]
    compare(action, [Observation(makes_contact=m, tracked_object="mug", with_object=o, at=i) for i, (m, o) in enumerate(seen)], is_over=True)
    [new] = system.learn_from(action)
    assert (new.property, new.less_than) == ("friction", 0.8)


def pour(system, measured=None):
    action = system.expect("Pouring", object="carton", goal="mug", contents="milk", hand=HAND)
    ends = Observation(makes_contact=False, tracked_object="milk", with_object="carton", at=2.0, measured=measured)
    compare(action, [Observation(makes_contact=True, tracked_object="milk", with_object="mug", at=1.0), ends], is_over=True)
    return action, system.learn_from(action)


def test_after_pouring_the_weights_are_not_what_they_were(system):
    lift(system, "carton", weighs=1.0, kind="Carton")
    lift(system, "mug", weighs=0.3)
    pour(system)
    assert (weight(system, "carton").value, weight(system, "carton").less_than) == (None, 1.0)
    assert (weight(system, "mug").value, weight(system, "mug").more_than) == (None, 0.3)
    lift(system, "mug", weighs=0.5)
    assert weight(system, "mug").value == 0.5


def test_what_is_left_can_be_felt_while_pouring(system):
    lift(system, "carton", weighs=1.0, kind="Carton")
    action, _ = pour(system, {"weight": 0.7})
    assert weight(system, "carton").value == 0.7 and advice(action) == []


def test_it_is_kept_in_a_file(tmp_path):
    path = tmp_path / "remembered.json"
    lift(SensorimotorSystem(remembered=path), weighs=0.3)
    later = SensorimotorSystem(remembered=path)
    assert weight(later).value == 0.3 and later.memory.forget("mug") == 1
    assert weight(SensorimotorSystem(remembered=path)).value is None
    path.write_text("{")
    with pytest.raises(SensorimotorError, match="damaged"):
        SensorimotorSystem(remembered=path)


def test_queries(system):
    """What is not known is None, which has no order, so a query leaves it out first."""
    lift(system, "mug", weighs=0.3)
    lift(system, "pan", weighs=1.2, kind="Pan")
    known = variable(Remembered, system.memory.entries)
    assert [each.thing for each in entity(known).where(known.property == "weight", known.value != None, known.value > 1).tolist()] == ["pan"]  # noqa: E711
    event = variable(LiftOff, system.expect("PickingUp", object="pan").events)
    predicted = PredictedValue(event=event, of="weight")
    assert [each.phase for each in entity(event).where(predicted != None, predicted > 1).tolist()] == ["Lift"]  # noqa: E711


# %% what tells nothing of the weight


@pytest.mark.parametrize("seen", [None, [], [(True, 1.0), (False, 2.0)]], ids=["nobody looked", "never touched", "fell out of the hand"])
def test_a_lift_that_was_never_tried_says_nothing_of_the_weight(system, seen):
    action = system.expect("PickingUp", object="mug", support=TABLE, hand=HAND, cues={"weight": 0.3})
    touches = seen and [Observation(makes_contact=makes, tracked_object="mug", with_object=HAND, at=at) for makes, at in seen]
    compare(action, touches, is_over=True)
    assert [each for each in system.learn_from(action) if each.property == "weight"] == []
    assert weight(system, cues={"weight": 0.3}).value == 0.3


def test_a_lift_that_never_began_says_nothing_of_the_weight(system):
    action = system.expect("PickingUp", object="mug", support=TABLE, hand=HAND, cues={"weight": 0.3})
    action.event_ending("Reach").movement = Movement(begins=0.0, ends=1.0)
    compare(action, [Observation(makes_contact=True, tracked_object="mug", with_object=HAND, at=1.0)], is_over=True)
    assert action.event_of(LiftOff).outcome is Outcome.MISSING and system.learn_from(action) == []


# What was only simulated


def test_what_a_robot_felt_is_not_replaced_by_a_simulation(system):
    for weighs, is_simulation in ((0.4, False), (0.9, True)):
        picking_up = system.expect("PickingUp", object="mug", support=TABLE, hand=HAND)
        seen = [
            Observation(makes_contact=True, tracked_object="mug", with_object=HAND, at=1.0),
            Observation(makes_contact=False, tracked_object="mug", with_object=TABLE, at=2.0, measured={"weight": weighs}),
        ]
        compare(picking_up, seen, is_over=True, is_simulation=is_simulation)
        system.learn_from(picking_up)
    assert weight(system).value == 0.4
    [kept] = [each for each in system.memory.entries if each.property == "weight"]
    assert kept.trust is Trust.SEEN and not kept.is_hypothesis


def test_what_was_felt_in_a_simulation_says_so(system):
    lift(system, weighs=0.3)
    [kept] = [each for each in system.memory.entries if each.property == "weight"]
    assert kept.trust is Trust.SIMULATED and kept.said_by is None


def test_a_file_from_before_is_still_read(system, tmp_path):
    entry = {"thing": "mug", "kind": "Mug", "property": "weight", "value": 0.3, "said_by": OURS}
    (tmp_path / "felt.json").write_text(json.dumps({"remembered": [entry]}))
    [kept] = SensorimotorSystem(remembered=tmp_path / "felt.json").memory.entries
    assert (kept.value, kept.source) == (0.3, OURS)


# What cannot be right


def test_one_bad_entry_is_left_out_and_stays_to_be_put_right(tmp_path):
    felt = tmp_path / "felt.json"
    good = {"thing": "cup", "kind": "Mug", "property": "weight", "value": 0.2}
    bad = [good | {"value": -3}, good | {"value": "heavy"}, good | {"colour": "red"}, {"thing": "cup"}, "cup", good | {"property": "smell"}]
    felt.write_text(json.dumps({"remembered": [*bad, good | {"thing": "jug"}]}))
    system = SensorimotorSystem(remembered=felt)
    assert [each.thing for each in system.memory.entries] == ["jug"] and system.memory.unusable == bad
    lift(system, weighs=0.3)
    kept = json.loads(felt.read_text())["remembered"]
    assert [each for each in bad if each not in kept] == []


@pytest.mark.parametrize("weighs", [-3, float("nan"), "heavy"])
def test_what_no_thing_can_weigh_is_not_learned(system, weighs):
    picking_up, _ = lift(system, weighs=weighs, cues={"weight": 0.3})
    assert picking_up.problems == [] and not any(each.property == "weight" for each in system.memory.entries)


@pytest.mark.parametrize("value", [-3, 0, "heavy", True])
def test_no_cue_is_taken_that_no_thing_can_have(system, value):
    with pytest.raises(ImpossibleValue) as refused:
        weight(system, cues={"weight": value})
    assert refused.value.property == "weight"


def test_no_lift_is_lost_if_two_learn_at_the_same_time(tmp_path):
    things = [f"mug {number}" for number in range(12)]

    def lift_one(thing):
        lift(SensorimotorSystem(remembered=tmp_path / "felt.json"), thing=thing, weighs=0.3)

    with ThreadPoolExecutor(max_workers=6) as several:
        list(several.map(lift_one, things))
    known = SensorimotorSystem(remembered=tmp_path / "felt.json").memory.entries
    assert {each.thing for each in known if each.property == "weight"} == {*things}
