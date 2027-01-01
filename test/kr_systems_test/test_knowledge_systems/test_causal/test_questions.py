"""What if, why and what to change, on a small model written by hand (see conftest.py)."""

import pytest
from kr_systems import Standing

from kr_systems.knowledge_systems.causal import CausalError, CausalSystem, Known, compare


def causes(situation, name):
    return [tuple(str(each) for each in found.facts) for found in situation.causes_of(name)]


def test_what_if_leaves_everything_else_as_usual(watering):
    assert watering.what_if().is_success
    fast = watering.what_if(tilt_speed="fast")
    assert fast.value_of("flow") == "strong" and fast.value_of("spilled") == "little" and not fast.is_success


def test_to_set_what_a_mechanism_decides_cuts_it_off(watering):
    held = watering.what_if(tilt_speed="fast", flow="gentle")
    assert held.is_success
    assert held.fact("flow").known is Known.SET and held.causes_of("flow") == []


def test_what_went_wrong_is_explained_by_the_fewest_unusual_things(watering):
    explanations = watering.explain(spilled="little")
    unusual = [{str(fact) for fact in each.facts if fact.known is Known.ASSUMED and fact.is_unusual} for each in explanations]
    assert unusual == [{"tilt speed is fast"}, {"fill level is full"}]


def test_what_was_seen_is_not_explained_by_something_else(watering):
    [only] = watering.explain(tilt_speed="medium", spilled="little")
    assert only.value_of("fill_level") == "full"
    assert watering.explain(flow="gentle", spilled="much") == []


def test_only_what_was_not_seen_is_a_hypothesis(watering):
    [only] = watering.explain(tilt_speed="medium", spilled="little")
    assert not only.fact("spilled").is_hypothesis
    assert only.fact("fill_level").is_hypothesis and only.fact("fill_level").said_by == "prepared answers"


def test_the_unusual_cause_comes_first_and_ordinary_ones_are_told_too(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    found = causes(time, "spilled")
    assert found[0] == ("tilt speed is fast",)
    assert ("pot moved closer is no",) in found and ("fill level is half",) not in found
    assert time.causes_of("spilled")[0].instead == {"tilt speed": "medium"}
    assert [each.effect.name for each in time.causes_of("spilled")[0].by] == ["flow", "spilled"]


def test_had_it_been_otherwise_keeps_what_explains_the_real_case(watering):
    """That the can was full was only found out from the spilling.  To ask what if anew would forget it."""
    [time] = watering.explain(tilt_speed="medium", spilled="little")
    assert time.had(tilt_speed="medium").value_of("spilled") == "little"
    assert watering.what_if(tilt_speed="medium").value_of("spilled") == "nothing"
    assert time.had(tilt_speed="slow").is_success


def test_remedies_are_enough_and_nothing_in_them_is_idle(watering):
    [time] = watering.explain(tilt_speed="fast", fill_level="full", pot_size="large", spilled="little")
    assert [each.settings for each in time.remedies] == [{"pot moved closer": "yes"}, {"tilt speed": "slow"}]
    assert all(each.is_enough and each.prevents(time.fact("spilled")) for each in time.remedies)
    assert watering.what_if().remedies == []


def test_what_is_given_cannot_be_chosen(watering):
    with pytest.raises(CausalError, match="cannot choose fill level"):
        watering.what_if().change(fill_level="low")


def test_names_and_values_that_are_not_there(watering):
    with pytest.raises(CausalError, match="There is no 'colour'"):
        watering.what_if(colour="red")
    with pytest.raises(CausalError, match="cannot be 'enormous'"):
        watering.what_if(pot_size="enormous")


def test_an_observation_is_held_against_one_mechanism_at_a_time(watering):
    [wrong] = compare(watering, source="a person", tilt_speed="slow", flow="gentle", pot_size="large", spilled="little")
    assert wrong.effect.name == "spilled"
    flow, spilled = watering.mechanisms
    assert flow.standing is Standing.AGREED and spilled.standing is Standing.DISAGREED
    assert "not nothing" in spilled.evidence[0].what and spilled.is_hypothesis


def test_what_depends_on_something_unseen_is_no_evidence(watering):
    assert compare(watering, source="a person", tilt_speed="medium", flow="strong") == []
    assert watering.mechanisms[0].standing is Standing.OPEN
    compare(watering, source="a person", tilt_speed="fast", flow="strong")
    assert watering.mechanisms[0].standing is Standing.AGREED


def test_a_mechanism_can_be_used_by_itself(watering):
    flow = watering.variable("flow").mechanism
    assert flow.gives(tilt_speed="medium", fill_level="full") == "strong"
    with pytest.raises(CausalError, match="also depends on fill level"):
        flow.gives(tilt_speed="medium")


def test_why_it_went_wrong_is_not_why_it_was_no_worse(watering):
    """That the pot is large is why it was little and not much.  It is no reason that anything was spilled."""
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    assert ("pot size is large",) not in causes(time, "spilled")
    assert ("pot size is large",) not in causes(watering.what_if(), "spilled")


def test_to_be_bad_in_another_way_is_not_prevented(answer):
    from kr_systems.knowledge_systems.causal import CausalSystem, Prepared

    answer["mechanisms"][1]["rules"].insert(0, {"when": [{"variable": "pot moved closer", "is": ["yes"]}], "then": "much"})
    system = CausalSystem()
    with system.asking(Prepared(answers={"water a plant": answer})):
        time = system.model_of("water a plant").what_if(tilt_speed="fast")
    assert time.value_of("spilled") == "little" and time.change(pot_moved_closer="yes").after.value_of("spilled") == "much"
    assert not time.change(pot_moved_closer="yes").prevents(time.fact("spilled"))
    assert time.change(tilt_speed="slow").prevents(time.fact("spilled"))


# What nobody saw --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seen", "went_well"),
    [({}, None), ({"object_ends_up": "in place"}, None), ({"object_ends_up": "fallen off"}, False), ({"object_ends_up": "in place", "object_broken": "no", "neighbours": "untouched"}, True)],
)
def test_it_only_went_well_if_every_outcome_was_seen(seen, went_well):
    placing = CausalSystem().model_of("Placing")
    time = placing.explain(**seen)[0]
    assert time.went_well == went_well
    assert {each.variable.name.replace(" ", "_") for each in time.unseen_outcomes} == {each.name.replace(" ", "_") for each in placing.outcomes} - {*seen}


def test_what_was_seen_is_not_overturned():
    lifting = CausalSystem().model_of("PickingUp")
    [time] = lifting.explain(lift_result="comes away", object_damage="none")
    assert time.is_safe and time.open_questions == []


def test_what_was_seen_still_counts_if_something_were_done_otherwise(watering):
    """It went well at medium speed with a small pot, so the can was not full."""
    [time] = watering.explain(tilt_speed="medium", spilled="nothing")
    assert time.had(pot_moved_closer="no").is_safe


def test_it_says_what_is_dangerous_only_together():
    [soon] = CausalSystem().model_of("Placing").explain()
    asked = {(each.fact.variable.name, each.if_it_is): each.together_with for each in soon.open_questions}
    assert not soon.is_safe
    assert asked["object shape", "round"] == {"support slope": "sloped"}
