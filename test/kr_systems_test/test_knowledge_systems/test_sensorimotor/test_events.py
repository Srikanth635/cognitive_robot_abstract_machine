"""The actions that the system comes with, and comparing them with what happened.  None of it needs CRAM's world."""

import pytest
from krrood.entity_query_language.factories import entity, not_, set_of, variable, variable_from

from kr_systems import Trust
from kr_systems.knowledge_systems.sensorimotor import (
    FLANAGAN_2006,
    JOHANSSON_2009,
    OURS,
    Condition,
    CorrectionFor,
    DependsOn,
    FlowBegins,
    FlowEnds,
    GoalStateReached,
    GraspContact,
    HasBegun,
    Holds,
    IsFelt,
    IsHeard,
    IsHeldDuring,
    IsHypothesis,
    IsMissing,
    IsSeen,
    LettingGo,
    LiftOff,
    MakesContact,
    NoSuchAction,
    NoSuchProperty,
    Observation,
    Outcome,
    Phase,
    PredictedValue,
    Prepares,
    Relation,
    Role,
    SaidBy,
    Sense,
    SensorimotorEvent,
    SensorimotorSystem,
    Standing,
    StandingOf,
    SurfaceContact,
    WasChecked,
    Way,
    WentOtherwise,
    advice,
    compare,
    look_before,
)
from kr_systems.knowledge_systems.sensorimotor.questions import FORM

HAND, MUG, TABLE = "gripper", "mug", "table"


@pytest.fixture
def system():
    return SensorimotorSystem()


@pytest.fixture
def picking_up(system):
    return system.expect("PickingUp", object=MUG, support=TABLE, hand=HAND)


@pytest.fixture
def placing(system):
    return system.expect("Placing", object=MUG, support=TABLE, hand=HAND)


def made(thing, other, at, senses=None):
    return Observation(makes_contact=True, tracked_object=thing, with_object=other, at=at, senses=senses)


def broken(thing, other, at):
    return Observation(makes_contact=False, tracked_object=thing, with_object=other, at=at)


def outcomes(action):
    """Of the contact events.  Nobody reports goal states here."""
    return [each.outcome for each in action.events if not isinstance(each, GoalStateReached)]


def contacts(action):
    return [each for each in action.events if not isinstance(each, GoalStateReached)]


# What the model said, held against what the papers show.  The answers are those that the system comes with


def test_the_contact_events_are_those_of_the_paper_in_their_order(picking_up, placing):
    """Figure 1 of 2006.  Nobody told the model which events these are."""
    assert [type(each) for each in contacts(picking_up) + contacts(placing)] == [GraspContact, LiftOff, SurfaceContact, LettingGo]
    assert [each.phase for each in contacts(picking_up) + contacts(placing)] == ["Reach", "Lift", "Transport", "Release"]
    assert {each.described_in for each in contacts(picking_up)} == {FLANAGAN_2006}


def test_reaching_the_goal_height_is_a_subgoal_of_its_own(picking_up):
    """Box 3 of 2009: object approaches goal height."""
    last = picking_up.phases[-1]
    assert isinstance(last.ends_with, GoalStateReached) and last.motion.way is Way.UP and last.ends_with.described_in == JOHANSSON_2009


def test_the_senses_include_those_of_the_paper(picking_up, placing):
    assert all(Sense.TOUCH in each.senses for each in contacts(picking_up) + contacts(placing))
    assert placing.event_of(SurfaceContact).senses == {Sense.TOUCH, Sense.SIGHT, Sense.SOUND}


def test_lifting_has_everything_that_a_phase_has(picking_up):
    lift = next(each for each in picking_up.phases if isinstance(each.ends_with, LiftOff))
    assert {"mug rests on table", "gripper holds mug"} <= {str(each) for each in lift.preconditions}
    assert lift.motion.moves == MUG and lift.motion.way is Way.UP
    assert {str(each) for each in lift.forces} == {"load rises", "grip follows the load"}
    assert str(lift.subgoal) == "mug does not touch table" and str(lift.ends_with) == "mug leaves table"
    assert lift.signals and "heavier" in lift.if_missing.means and lift.if_missing.updates == "weight"


def test_everything_is_a_hypothesis_of_the_model(system, picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, TABLE, 2.0)], is_over=True)
    assert all(each.is_hypothesis for each in picking_up.everything)  # also what came as predicted
    assert {(each.said_by, each.source) for each in picking_up.everything} == {(picking_up.said_by, None), (None, JOHANSSON_2009)}  # slips are from the paper
    lift = picking_up.event_of(LiftOff)
    assert lift.standing is Standing.AGREED and lift.evidence[0].agrees and lift.forces[0].standing is Standing.OPEN


def test_one_phase_begins_where_the_one_before_ended(picking_up):
    first, *others = picking_up.phases
    assert first.begins_with is None
    assert all(each.begins_with is before.ends_with for before, each in zip(picking_up.phases, others, strict=False))


def test_every_subgoal_prepares_a_later_phase(system):
    for name in ("PickingUp", "Placing", "Pouring"):
        phases = system.expect(name).phases
        for number, phase in enumerate(phases[1:], 1):
            assert any(each.brought_about_by in phases[:number] for each in phase.preconditions)


def test_the_eyes_go_to_the_next_contact(picking_up, placing):
    assert picking_up.phases[0].look_at is MUG and placing.phases[0].look_at is TABLE


def test_a_role_that_nobody_fills_stays_a_role(system):
    assert system.expect("PlaceAction", object=MUG).event_of(SurfaceContact).with_object is Role.SUPPORT


@pytest.mark.parametrize("name", ["Navigating", "NavigateAction", "juggle"])
def test_where_there_is_nothing_to_say_it_says_so(system, name):
    with pytest.raises(NoSuchAction, match="There are no phases"):
        system.expect(name)


# Which phase can start


def waiting(action):
    """As one would ask in CRAM: which phase cannot start yet, and what is missing."""
    phase = variable(Phase, action.phases)
    needed = variable_from(phase.preconditions)
    query = set_of(phase, needed).where(not_(HasBegun(phase=phase)), not_(Holds(condition=needed)))
    return [(each[phase], each[needed]) for each in query.evaluate()]


def test_which_phase_cannot_start_yet_and_why(placing):
    later = {phase.name for phase, _ in waiting(placing)}
    assert later == {each.name for each in placing.phases[1:]}
    compare(placing, [broken(MUG, HAND, 1.0)], is_over=True)
    phase, why = waiting(placing)[0]
    assert phase is placing.phases[1] and str(why) == "mug touches table"
    assert why.brought_about_by.name == "Transport" and "lower" in why.brought_about_by.if_missing.means
    assert any("cannot start yet, since this is not so: mug touches table" in each for each in advice(placing))


def test_nothing_waits_when_all_came_about(placing):
    compare(placing, [made(MUG, TABLE, 1.0), broken(MUG, HAND, 2.0)], is_over=True)
    assert waiting(placing) == [] and all(each.is_over for each in placing.phases)


def test_what_is_needed_before_the_action(picking_up):
    assert "mug rests on table" in {str(each) for each in picking_up.needed_before}
    assert not picking_up.phases[0].missing_preconditions
    look_before(picking_up, lambda one, other: False)
    assert [str(each) for each in picking_up.phases[0].missing_preconditions] == ["mug rests on table"]
    condition = picking_up.phases[0].missing_preconditions[0]
    assert condition.standing is Standing.DISAGREED and condition.is_hypothesis


def test_which_phase_prepares_which(picking_up):
    phase, later = variable(Phase, picking_up.phases), variable(Phase, picking_up.phases)
    names = [each.name for each in entity(phase).where(Prepares(phase=phase, later=later), later.name == "Lift").tolist()]
    assert "Reach" in names and "Lift" not in names


# Comparing


def test_all_as_predicted(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, TABLE, 2.0)], is_over=True)
    assert outcomes(picking_up) == [Outcome.AS_PREDICTED] * 2 and advice(picking_up) == []


def test_while_it_goes_on_nothing_is_missing(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0)])
    assert outcomes(picking_up) == [Outcome.AS_PREDICTED, Outcome.NOT_YET] and picking_up.event_of(LiftOff).outcome is Outcome.NOT_YET


def test_heavier_than_predicted(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0)], now=3.0, expected_between={"Lift": (1.5, 2.5)})
    assert outcomes(picking_up)[1] is Outcome.MISSING
    correction = picking_up.event_of(LiftOff).correction
    assert "heavier" in correction.means and correction.updates == "weight"
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, TABLE, 3.5)], expected_between={"Lift": (1.5, 2.5)})
    assert outcomes(picking_up)[1] is Outcome.TOO_LATE and "heavier" in picking_up.event_of(LiftOff).correction.means


def test_lighter_than_predicted(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, TABLE, 1.2)], expected_between={"Lift": (1.5, 2.5)})
    assert outcomes(picking_up)[1] is Outcome.TOO_EARLY and "lighter" in picking_up.event_of(LiftOff).correction.means


def test_let_go_in_mid_air(placing):
    compare(placing, [broken(MUG, HAND, 1.0)], is_over=True)
    assert outcomes(placing) == [Outcome.MISSING, Outcome.BEFORE_ITS_TURN]


def test_put_down_only_after_letting_go(placing):
    compare(placing, [broken(MUG, HAND, 1.0), made(MUG, TABLE, 1.5)], is_over=True)
    assert outcomes(placing) == [Outcome.AS_PREDICTED, Outcome.BEFORE_ITS_TURN]


def test_put_down_on_something_else(placing):
    compare(placing, [made(MUG, "chair", 1.0), broken(MUG, HAND, 2.0)], is_over=True)
    assert outcomes(placing) == [Outcome.MISSING, Outcome.BEFORE_ITS_TURN]
    assert [each.with_object for each in placing.unexpected] == ["chair"]


def test_brushing_against_something_on_the_way(system):
    """Nobody said where it is put down, so any contact would do, but the first one did not last."""
    placing = system.expect("Placing", object=MUG, hand=HAND)
    seen = [made(MUG, "door", 1.0), broken(MUG, "door", 1.5), made(MUG, "shelf", 2.0), broken(MUG, HAND, 3.0)]
    compare(placing, seen, is_over=True)
    assert outcomes(placing) == [Outcome.AS_PREDICTED] * 2 and placing.event_ending("Transport").observed.with_object == "shelf"
    assert "door" in [each.with_object for each in placing.unexpected]
    compare(placing, seen[:2])  # as long as nothing else was touched it counts
    assert placing.event_ending("Transport").observed.with_object == "door"


def test_slipping_while_it_is_carried(picking_up):
    seen = [made(MUG, HAND, 1.0), broken(MUG, TABLE, 2.0), broken(MUG, HAND, 3.0)]
    compare(picking_up, seen, is_over=True)
    assert outcomes(picking_up) == [Outcome.AS_PREDICTED] * 2 and "it slipped" in advice(picking_up)[0]
    [slip] = [each for each in picking_up.disturbances if each.observed]
    assert slip.phase == picking_up.phases[-1].name and slip.standing is Standing.DISAGREED


def test_what_was_sensed_is_compared_only_if_somebody_says_how(placing):
    compare(placing, [made(MUG, TABLE, 1.0, senses=frozenset({Sense.SIGHT}))])
    assert placing.events[0].missed_senses == {Sense.TOUCH, Sense.SOUND} and "sound and touch" in advice(placing)[0]
    compare(placing, [made(MUG, TABLE, 1.0)])
    assert not placing.events[0].missed_senses


def test_comparing_again_starts_afresh(placing):
    compare(placing, [broken(MUG, HAND, 1.0)], is_over=True)
    compare(placing, [])
    assert outcomes(placing) == [Outcome.NOT_YET] * 2 and placing.phase.name == "Transport"


# Pouring, which is ours

MILK, CARTON = "milk", "carton"


@pytest.fixture
def pouring(system):
    return system.expect("PouringAction", object=CARTON, goal=MUG, contents=MILK, hand=HAND)


def test_pouring_ends_when_nothing_runs_any_more(pouring):
    assert [type(each) for each in contacts(pouring)] == [FlowBegins, FlowEnds] and isinstance(pouring.events[-1], FlowEnds)
    assert all(each.senses >= {Sense.SIGHT, Sense.SOUND} and each.described_in == OURS for each in contacts(pouring))
    tilt = next(each for each in pouring.phases if isinstance(each.ends_with, FlowBegins))
    assert tilt.look_at is MUG and tilt.motion.way is Way.TILTS and all(each.holding == (CARTON,) for each in pouring.phases)


def test_less_in_it_than_predicted(pouring):
    compare(pouring, [], now=3.0, expected_between={"Tilt": (1.0, 2.0)})
    assert outcomes(pouring) == [Outcome.MISSING, Outcome.NOT_YET]
    assert "less" in pouring.event_of(FlowBegins).correction.means and pouring.event_of(FlowBegins).correction.updates == "fill level"


def test_it_still_runs_at_the_end(pouring):
    compare(pouring, [made(MILK, MUG, 1.0)], is_over=True)
    assert outcomes(pouring) == [Outcome.AS_PREDICTED, Outcome.MISSING] and "back" in advice(pouring)[0]


def test_nothing_runs_at_all(pouring):
    compare(pouring, [], is_over=True)
    assert outcomes(pouring) == [Outcome.MISSING, Outcome.NOT_YET] and len(pouring.problems) == 1


def test_it_stops_in_between(pouring):
    seen = [made(MILK, MUG, 1.0), broken(MILK, CARTON, 2.0), made(MILK, MUG, 3.0), broken(MILK, CARTON, 4.0)]
    compare(pouring, seen, is_over=True)
    assert outcomes(pouring) == [Outcome.AS_PREDICTED] * 2 and pouring.event_of(FlowEnds).observed.at == 4.0
    assert ["stopped running in between" in each for each in advice(pouring)] == [True]


def test_spilling(pouring):
    compare(pouring, [made(MILK, TABLE, 1.0), broken(MILK, CARTON, 2.0)], is_over=True)
    assert outcomes(pouring) == [Outcome.MISSING, Outcome.BEFORE_ITS_TURN] and any("runs beside" in each for each in advice(pouring))


# In EQL


def test_queries(system, picking_up):
    event = variable(SensorimotorEvent, system.stored)
    of_weight = entity(event).where(MakesContact(event=event) == False, IsFelt(event=event), DependsOn(event=event, on="weight")).tolist()
    assert "Lift" in {each.phase for each in of_weight} and all(each.makes_contact is False for each in of_weight)
    assert "Transport" in {each.phase for each in entity(event).where(IsHeard(event=event)).tolist()}
    assert {"Reach", "Transport", "Tilt"} <= {each.phase for each in entity(event).where(MakesContact(event=event), IsSeen(event=event)).tolist()}
    phase = variable(Phase, picking_up.phases)
    assert "Lift" in [each.name for each in entity(phase).where(IsHeldDuring(thing=MUG, phase=phase)).tolist()]
    assert "Reach" not in [each.name for each in entity(phase).where(IsHeldDuring(thing=MUG, phase=phase)).tolist()]


def test_a_query_over_who_said_it_and_what_became_of_it(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0)], is_over=True)
    said = variable(Phase, picking_up.everything)
    query = entity(said).where(IsHypothesis(statement=said), SaidBy(statement=said) == picking_up.said_by, StandingOf(statement=said) == Standing.DISAGREED)
    assert [each.name for each in query.tolist()] == ["Lift"]


def test_queries_for_what_went_wrong(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0)], is_over=True)
    event = variable(SensorimotorEvent, picking_up.events)
    [lift] = entity(event).where(event.tracked_object == MUG, IsFelt(event=event), StandingOf(statement=event) == Standing.DISAGREED).tolist()
    assert isinstance(lift, LiftOff)
    [correction] = entity(CorrectionFor(event=event)).where(IsMissing(event=event)).tolist()
    assert correction.updates == "weight"


def test_a_query_reads_as_english(picking_up):
    from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

    event = variable(SensorimotorEvent, picking_up.events)
    query = entity(event).where(IsFelt(event=event), DependsOn(event=event, on="weight"))
    assert "felt" in verbalize_expression(query).lower()
    assert "otherwise" in verbalize_expression(entity(event).where(WentOtherwise(event=event))).lower()


def test_what_nobody_said_did_not_go_otherwise(picking_up):
    event = variable(SensorimotorEvent, picking_up.events)
    otherwise = entity(event).where(WentOtherwise(event=event))
    compare(picking_up, None, is_over=True)
    assert otherwise.tolist() == []
    compare(picking_up, [made(MUG, HAND, 1.0)], is_over=True)
    assert [each.phase for each in otherwise.tolist()] == ["Lift"]


def test_a_supposition_was_not_checked(picking_up):
    needed = variable(Condition, picking_up.conditions)
    supposed = entity(needed).where(Holds(condition=needed), not_(WasChecked(condition=needed)))
    assert supposed.tolist() == [each for each in picking_up.conditions if each.holds] != []
    compare(picking_up, [made(MUG, HAND, 1.0)])
    checked = [each for each in picking_up.conditions if each.holds and each not in supposed.tolist()]
    assert {(each.first, each.relation) for each in checked} == {(HAND, Relation.HOLDS), (HAND, Relation.TOUCHES)}


@pytest.mark.parametrize("asked", [lambda event: DependsOn(event=event, on="wieght"), lambda event: PredictedValue(event=event, of="wieght") > 1])
def test_a_misspelt_property_is_not_taken_for_one_that_nothing_is_known_of(system, picking_up, asked):
    event = variable(SensorimotorEvent, picking_up.events)
    with pytest.raises(NoSuchProperty, match="wieght"):
        entity(event).where(asked(event)).tolist()
    with pytest.raises(NoSuchProperty, match="wieght"):
        system.expect("PickingUp", object=MUG, cues={"wieght": 0.3})


# %% what is not named, and what nobody looked at


def test_a_hand_is_not_taken_for_a_support_that_nobody_named(system):
    picking_up = system.expect("PickingUp", object=MUG, hand=HAND)
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, HAND, 2.0)], is_over=True)
    assert picking_up.event_of(LiftOff).outcome is Outcome.MISSING
    assert any("slipped" in each for each in advice(picking_up))


def test_whoever_grasped_is_the_hand_from_then_on(system):
    picking_up = system.expect("PickingUp", object=MUG)
    compare(picking_up, [made(MUG, HAND, 1.0), broken(MUG, HAND, 2.0)], is_over=True)
    assert outcomes(picking_up) == [Outcome.AS_PREDICTED, Outcome.MISSING]


def test_a_firmer_grasp_is_no_contact_with_a_surface(system):
    placing = system.expect("Placing", object=MUG, hand=HAND)
    compare(placing, [made(MUG, HAND, 1.0), broken(MUG, HAND, 2.0)], is_over=True)
    assert outcomes(placing) == [Outcome.MISSING, Outcome.BEFORE_ITS_TURN]


def test_nobody_looked(picking_up):
    compare(picking_up, None, is_over=True)
    assert {each.outcome for each in picking_up.events} == {Outcome.NOT_SAID}
    assert picking_up.problems == [] and advice(picking_up) == []


def test_nobody_looked_at_this_thing(picking_up):
    compare(picking_up, [made("plate", HAND, 1.0)], is_over=True, watched=["plate"])
    assert {each.outcome for each in picking_up.events} == {Outcome.NOT_SAID}


def test_somebody_looked_and_saw_nothing(picking_up):
    compare(picking_up, [], is_over=True, watched=[MUG])
    assert outcomes(picking_up) == [Outcome.MISSING, Outcome.MISSING]


# The actions that CRAM joins from others


@pytest.mark.parametrize(
    "called, parts",
    [
        ("CarryAction", ["Carrying"]),
        ("MoveAndPickUpAction", ["PickingUp"]),
        ("MoveAndPlaceAction", ["Carrying", "Placing"]),
        ("PickAndPlaceAction", ["PickingUp", "Placing"]),
        ("TransportAction", ["PickingUp", "Carrying", "Placing"]),
    ],
)
def test_a_joined_action_has_the_phases_of_its_parts(called, parts):
    system = SensorimotorSystem()
    joined = system.expect(called, object=MUG)
    alone = [event for part in parts for event in system.expect(part, object=MUG).events]
    assert [type(each) for each in joined.events] == [type(each) for each in alone]
    assert [each.number for each in joined.phases] == [*range(1, len(alone) + 1)]
    assert len({each.name for each in joined.phases}) == len(alone)
    assert [each.phase for each in joined.events] == [each.name for each in joined.phases]


def test_what_one_part_needs_another_brings_about():
    joined = SensorimotorSystem().expect("TransportAction", object=MUG, support="island", other_support=TABLE, hand=HAND)
    lowering = next(each for each in joined.phases if isinstance(each.ends_with, SurfaceContact))
    held = next(each for each in lowering.preconditions if each.relation is Relation.HOLDS)
    assert held.brought_about_by is joined.phases[0], "the fingers touched it there"
    assert not any(each.relation is Relation.HOLDS for each in joined.needed_before)


def test_a_thing_is_taken_from_one_support_and_put_on_the_other():
    joined = SensorimotorSystem().expect("TransportAction", object=MUG, support="island", other_support=TABLE, hand=HAND)
    lifted, landed = joined.event_of(LiftOff), joined.event_of(SurfaceContact)
    assert (lifted.with_object, landed.with_object) == ("island", TABLE)
    seen = [made(MUG, HAND, 1.0), broken(MUG, "island", 2.0), made(MUG, TABLE, 9.0), broken(MUG, HAND, 10.0)]
    compare(joined, seen, is_over=True)
    assert joined.problems == [] and joined.unexpected == []
    compare(joined, [*seen[:2], made(MUG, "island", 9.0), broken(MUG, HAND, 10.0)], is_over=True)
    assert landed.outcome is Outcome.MISSING, "it was put back where it came from"


def test_a_thing_can_be_put_back_on_the_same_support():
    joined = SensorimotorSystem().expect("PickAndPlaceAction", object=MUG, support=TABLE, other_support=TABLE, hand=HAND)
    compare(joined, [made(MUG, HAND, 1.0), broken(MUG, TABLE, 2.0), made(MUG, TABLE, 9.0), broken(MUG, HAND, 10.0)], is_over=True)
    assert joined.problems == []
    lowering = next(each for each in joined.phases if isinstance(each.ends_with, SurfaceContact))
    free = next(each for each in lowering.preconditions if each.relation is Relation.IS_FREE_OF)
    assert isinstance(free.brought_about_by.ends_with, LiftOff)


def test_no_model_is_offered_the_other_support():
    assert Role.OTHER_SUPPORT not in FORM["properties"]["parts"]["properties"]


# What an earlier run says about the phases


def went(system, *seen, is_simulation=True):
    picking_up = system.expect("PickingUp", object=MUG, support=TABLE, hand=HAND)
    compare(picking_up, seen, is_over=True, is_simulation=is_simulation)
    assert system.remember(picking_up)


GOOD = made(MUG, HAND, 1.0), broken(MUG, TABLE, 2.0)


@pytest.mark.parametrize("is_simulation, trust", [(True, Trust.SIMULATED), (False, Trust.SEEN)])
def test_what_is_stored_is_no_guess_any_more_once_it_was_seen(tmp_path, is_simulation, trust):
    went(SensorimotorSystem(seen=tmp_path / "seen.json"), *GOOD, is_simulation=is_simulation)
    said = variable(LiftOff, SensorimotorSystem(seen=tmp_path / "seen.json").stored)
    [lifted] = entity(said).where(said.phase == "Lift", StandingOf(statement=said) == Standing.AGREED).tolist()
    assert lifted.trust is trust
    others = [each for each in SensorimotorSystem().stored if isinstance(each, LiftOff)]
    assert {each.trust for each in others} == {Trust.GUESSED}


def test_one_lift_that_went_wrong_does_not_outweigh_those_that_went_well(system):
    went(system, GOOD[0])
    assert system.expect("PickingUp").event_of(LiftOff).standing is Standing.DISAGREED
    for _ in range(2):
        went(system, *GOOD)
    assert system.expect("PickingUp").event_of(LiftOff).standing is Standing.AGREED
    went(system, GOOD[0], is_simulation=False)
    assert system.expect("PickingUp").event_of(LiftOff).trust is Trust.DOUBTED, "a real robot counts more"


def test_nothing_is_kept_if_nobody_looked(system):
    picking_up = system.expect("PickingUp", object=MUG)
    compare(picking_up, None, is_over=True)
    assert not system.remember(picking_up) and system.runs_of("PickingUp") == []


def test_a_sense_that_did_not_notice_it_speaks_against_it(picking_up):
    compare(picking_up, [made(MUG, HAND, 1.0, senses=frozenset({Sense.SIGHT})), GOOD[1]], is_over=True)
    grasped, lifted = (picking_up.event_of(each) for each in (GraspContact, LiftOff))
    assert (grasped.standing, lifted.standing) == (Standing.MIXED, Standing.AGREED)


def test_the_phase_that_ends_the_pouring_is_called_after_what_the_hand_does():
    *_, last = SensorimotorSystem().expect("Pouring").phases
    assert last.name == "Straighten" and isinstance(last.ends_with, FlowEnds)
