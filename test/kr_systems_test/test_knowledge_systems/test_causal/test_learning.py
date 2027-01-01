"""What runs do to a causal model, and how a model is asked to revise it.  All answers here were written by hand."""

import copy

import pytest
from kr_systems import Trust

from kr_systems.knowledge_systems.causal import CausalError, CausalSystem, NoSuchModel, Prepared, Standing, compare
from kr_systems.knowledge_systems.causal.revising import AskedRevision, RevisedCauses
from kr_systems.knowledge_systems.causal.runs import Run

PLANT = "water a plant"


def known(answer, tmp_path=None):
    system = CausalSystem(learned=tmp_path and tmp_path / "learned.json", library=None)
    with system.asking(Prepared(answers={PLANT: answer})):
        system.model_of(PLANT)
    return system


def with_wind(answer):
    """The same, and wind blows the jet away."""
    revised = copy.deepcopy(answer)
    revised["variables"].insert(0, {"name": "wind", "about": "none", "role": "given", "values": ["still", "windy"], "usual": "still", "wanted": []})
    revised["mechanisms"][1]["rules"].insert(0, {"when": [{"variable": "wind", "is": ["windy"]}], "then": "little"})
    return revised


def test_runs_are_kept_in_a_file(answer, tmp_path):
    compare(known(answer, tmp_path).model_of(PLANT), source="a robot", tilt_speed="fast", flow="gentle")
    again = CausalSystem(learned=tmp_path / "learned.json", library=None).model_of(PLANT)
    assert len(again.runs) == 1 and [str(each.effect) for each in again.contradicted] == ["flow"]
    assert again.contradicted[0].standing is Standing.DISAGREED and again.contradicted[0].evidence[0].source == "a robot"


def test_strategies_come_from_runs_alone(watering):
    assert watering.strategies == []
    for spilled in ("nothing", "nothing", "little"):
        compare(watering, source="a simulation", tilt_speed="medium", fill_level="half", spilled=spilled)
    compare(watering, source="a simulation", tilt_speed="fast", spilled="much")
    best, worst = watering.strategies
    assert (best.choices, best.worked, best.failed) == ({"tilt speed": "medium"}, 2, 1)
    assert (worst.choices, worst.worked) == ({"tilt speed": "fast"}, 0)
    assert not best.is_hypothesis and best.standing is Standing.MIXED
    assert watering.mechanism_of(watering.variable("spilled")).seen() == {"nothing": 2, "little": 1, "much": 1}
    assert watering.how_often["tilt speed"] == {"slow": 1, "medium": 4, "fast": 2}


def test_what_failed_in_runs_is_offered_last(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    first = str(time.remedies[0])
    assert time.remedies[0].standing is Standing.OPEN
    compare(watering, source="a robot", spilled="much", **{name.replace(" ", "_"): value for name, value in time.remedies[0].settings.items()})
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    assert len(time.remedies) > 1 and str(time.remedies[-1]) == first and time.remedies[-1].standing is Standing.DISAGREED


def test_words_that_have_a_variable_need_no_revision(answer):
    system = known(answer)
    said = {"this_time": [{"variable": "tilt speed", "value": "fast"}, {"variable": "spilled", "value": "little"}], "missing": []}
    with system.asking(Prepared(answers={"what happened: tipped it at once, a few drops beside": said})) as asked:
        [time] = system.what_happened(PLANT, "tipped it at once, a few drops beside", fill_level="half")
    assert len(asked.calls) == 1 and [str(each.facts[0].variable) for each in time.causes_of("spilled") if each.is_unusual][0] == "tilt speed"
    assert len(system.model_of(PLANT).runs) == 1


def test_what_the_model_cannot_explain_revises_it(answer):
    system = known(answer)
    before = {"this_time": [{"variable": "spilled", "value": "little"}, {"variable": "tilt speed", "value": "slow"}], "missing": ["a gust of wind"]}
    after = {"this_time": [*before["this_time"], {"variable": "wind", "value": "windy"}], "missing": []}
    words = "a gust blew the water aside"
    model = Prepared(answers={f"what happened: {words}": [before, after], PLANT: with_wind(answer)})
    with system.asking(model):
        [time] = system.what_happened(PLANT, words)
    assert [str(each) for cause in time.causes_of("spilled") for each in cause.facts] == ["wind is windy"]
    assert "a gust of wind" in model.asked[1].text and "cannot explain this" in model.asked[1].text
    assert [len(each.variables) for each in system.earlier(PLANT)] == [6] and len(system.model_of(PLANT).variables) == 7
    assert time.said_by == "prepared answers"


def test_a_revision_has_to_explain_the_runs(answer):
    run = Run(observed={"tilt speed": "slow", "fill level": "low", "spilled": "little"}, source="a robot")
    about = AskedRevision(name=PLANT, earlier=answer, runs=(run,))
    contract = RevisedCauses()
    assert any("still cannot happen" in each or "explains no more" in each for each in contract.check(about, contract.read(about, answer)))
    assert contract.check(about, contract.read(about, with_wind(answer))) == []
    renamed = with_wind(answer)
    renamed["variables"][-1]["values"][1] = "some"
    for rule in renamed["mechanisms"][1]["rules"]:
        rule["then"] = rule["then"].replace("little", "some")
    assert any("so the variable has to stay" in each for each in contract.check(about, contract.read(about, renamed)))


def test_nothing_is_revised_without_a_reason(answer):
    system = known(answer)
    with system.asking(Prepared(answers={})) as asked:
        assert not system.revise(PLANT)
    assert asked.calls == []
    with pytest.raises(CausalError, match="Nobody can be asked"):
        system.revise(PLANT)


# What nobody knows ------------------------------------------------------------------------------------


def test_what_is_worth_finding_out(watering):
    [soon] = watering.explain(tilt_speed="medium")
    assert soon.is_success and not soon.is_safe
    assert [(str(each.fact.variable), each.if_it_is) for each in soon.open_questions] == [("fill level", "full")]
    [soon] = watering.explain(tilt_speed="medium", fill_level="low")
    assert soon.is_safe and soon.open_questions == [] and soon.safe_changes == []


def test_a_safe_choice_works_whatever_nobody_knows(watering):
    [soon] = watering.explain()
    assert "slow" in str(soon.safe_changes[0]) and all(each.is_safe for each in soon.safe_changes)
    for full in ("low", "half", "full"):
        for size in ("small", "large"):
            [time] = watering.explain(fill_level=full, pot_size=size)
            assert time.had(**{key.replace(" ", "_"): value for key, value in soon.safe_changes[0].settings.items()}).is_success


# Several steps ----------------------------------------------------------------------------------------

FILLING = {
    "found": "causes and effects",
    "participants": ["can"],
    "variables": [
        {"name": "tap time", "about": "can", "role": "chosen", "values": ["short", "long"], "usual": "short", "wanted": []},
        {"name": "water in can", "about": "can", "role": "follows", "values": ["enough", "brimful"], "usual": "enough", "wanted": ["enough", "brimful"]},
        {"name": "floor", "about": "none", "role": "follows", "values": ["dry", "wet"], "usual": "dry", "wanted": ["dry"]},
        {"name": "can tilted", "about": "can", "role": "chosen", "values": ["no", "yes"], "usual": "no", "wanted": []},
    ],
    "mechanisms": [
        {"effect": "water in can", "how": "More runs in.", "rules": [{"when": [{"variable": "tap time", "is": ["long"]}], "then": "brimful"}], "otherwise": "enough"},
        {"effect": "floor", "how": "It runs over.", "rules": [{"when": [{"variable": "water in can", "is": ["brimful"]}, {"variable": "can tilted", "is": ["yes"]}], "then": "wet"}], "otherwise": "dry"},
    ],
}  # fmt: skip
FILLING["variables"][1]["wanted"] = []
LINK = {
    "effect": "step 2 fill level",
    "how": "What ran in is in it.",
    "rules": [{"when": [{"variable": "step 1 water in can", "is": ["brimful"]}], "then": "full"}],
    "otherwise": "half",
}
BOTH = "fill the can(can=green can), then water a plant(can=green can)"
STEPS = ("fill the can", {"can": "green can"}), (PLANT, {"can": "green can"})


def test_a_failure_has_its_cause_in_an_earlier_step(answer):
    system = known(answer)
    with system.asking(Prepared(answers={"fill the can": FILLING, BOTH: {"links": [LINK]}})):
        both = system.sequence(*STEPS)
    [time] = both.explain(step_1_tap_time="long", step_2_spilled="little")
    causes = [str(each.facts[0].variable) for each in time.causes_of("step_2_spilled") if each.is_unusual]
    assert "step 1 tap time" in causes and time.value_of("step_1_floor") == "dry"
    assert "step 1 tap time: short instead of long" in map(str, time.remedies)
    compare(both, source="a robot", step_1_tap_time="long", step_1_water_in_can="enough")
    assert [str(each.effect) for each in system.model_of("fill the can").contradicted] == ["water in can"]
    assert system.sequence(*STEPS).name == BOTH  # nobody has to be asked again


@pytest.mark.parametrize(
    ("change", "told"),
    [
        ({"effect": "step 2 flow"}, "is no variable that is given"),
        ({"rules": [{"when": [{"variable": "step 2 tilt speed", "is": ["fast"]}], "then": "full"}]}, "is not of a step before"),
        ({"otherwise": "low"}, "is said to be half usually"),
    ],
)
def test_what_cannot_tie_steps_together(answer, change, told):
    system = known(answer)
    with system.asking(Prepared(answers={"fill the can": FILLING, BOTH: {"links": [LINK | change]}})), pytest.raises(NoSuchModel, match=told):
        system.sequence(*STEPS)


# What only some saw, and where ------------------------------------------------------------------------


def test_runs_in_which_nobody_saw_everything_count_too():
    placing = CausalSystem().model_of("Placing")
    for _ in range(9):
        compare(placing, source="a robot", release_height="near", object_ends_up="in place")
    compare(placing, source="a robot", release_height="near", object_ends_up="tipped over")
    [near] = placing.strategies
    assert (near.worked, near.failed, near.nothing_wrong_seen, near.times) == (0, 1, 9, 10)
    assert near.reliability == pytest.approx(0.9)


def test_a_good_run_that_was_partly_seen_speaks_for_a_remedy():
    placing = CausalSystem().model_of("Placing")
    compare(placing, source="a robot", release_height="near", object_ends_up="in place")
    [time] = placing.explain(release_height="high", object_shape="narrow base", object_ends_up="tipped over")
    [lower] = [each for each in time.remedies if each.settings == {"release height": "near"}]
    assert lower.standing is Standing.AGREED


def test_a_real_robot_counts_more_than_a_simulation(tmp_path):
    placing = CausalSystem(learned=tmp_path / "learned.json").model_of("Placing")
    impact = placing.variable("impact").mechanism
    compare(placing, source="a simulation", release_height="high", impact="soft")
    assert impact.trust is Trust.DOUBTED and placing.contradicted == [impact]
    compare(placing, source="a robot", is_simulation=False, release_height="high", impact="hard")
    again = CausalSystem(learned=tmp_path / "learned.json").model_of("Placing")
    assert again.variable("impact").mechanism.trust is Trust.SEEN and again.contradicted == []


def test_to_see_nothing_is_no_run(watering):
    with pytest.raises(CausalError, match="Nothing was observed"):
        compare(watering, source="a robot")
    assert len(watering.runs) == 0
