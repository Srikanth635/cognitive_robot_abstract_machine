"""
The examples of Halpern (2015), with the answers that the paper gives for the modified definition.  They have nothing to do with a household, and no model was asked.
"""

import pytest

from kr_systems.knowledge_systems.causal.equations import Equation, Equations, Rule, actual_causes

YES, NO = "yes", "no"


def rule(then, **when):
    return Rule(when={name: (value,) for name, value in when.items()}, then=then)


def equations(roots, **rules):
    names = [*roots, *rules]
    return Equations(
        values=dict.fromkeys(names, (NO, YES)),
        equations={effect: Equation(effect=effect, rules=tuple(some), otherwise=NO) for effect, some in rules.items()},
    )


def causes(model, context, effect):
    actual = model.solve(context)
    names = [each for each in model.order if each != effect]
    return actual_causes(model, actual, effect, names, usual=dict.fromkeys(names, NO))


FIRE_IF_EITHER = equations(["lightning", "match"], fire=[rule(YES, lightning=YES), rule(YES, match=YES)])
FIRE_IF_BOTH = equations(["lightning", "match"], fire=[rule(YES, lightning=YES, match=YES)])
BOTTLE = equations(
    ["suzy_throws", "billy_throws"],
    suzy_hits=[rule(YES, suzy_throws=YES)],
    billy_hits=[rule(YES, billy_throws=YES, suzy_hits=NO)],
    shatters=[rule(YES, suzy_hits=YES), rule(YES, billy_hits=YES)],
)
PRISONER = equations(["a_loads", "b_shoots", "c_shoots"], dies=[rule(YES, a_loads=YES, b_shoots=YES), rule(YES, c_shoots=YES)])


def test_if_both_are_needed_each_is_a_cause():
    """Example 3.1, the conjunctive scenario."""
    assert set(causes(FIRE_IF_BOTH, {"lightning": YES, "match": YES}, "fire")) == {("lightning",), ("match",)}


def test_if_either_is_enough_only_both_together_are_a_cause():
    """Example 3.1, the disjunctive scenario."""
    assert set(causes(FIRE_IF_EITHER, {"lightning": YES, "match": YES}, "fire")) == {("lightning", "match")}


def test_suzy_shattered_the_bottle_and_billy_did_not():
    """Example 3.2.  Without Suzy the bottle would have shattered too, so to ask only what would have been otherwise is not enough."""
    found = causes(BOTTLE, {"suzy_throws": YES, "billy_throws": YES}, "shatters")
    assert set(found) == {("suzy_throws",), ("suzy_hits",)}
    assert found[("suzy_throws",)].held == ("billy_hits",)


def test_who_only_loaded_a_gun_that_was_not_fired_is_no_cause():
    """Example 3.3."""
    assert set(causes(PRISONER, {"a_loads": YES, "b_shoots": NO, "c_shoots": YES}, "dies")) == {("c_shoots",)}


def test_what_is_set_is_not_what_is_seen():
    """To see the barometer fall says that a storm comes, and to push its needle down does not (Pearl 2009)."""
    weather = equations(["low_pressure"], barometer_falls=[rule(YES, low_pressure=YES)], storm=[rule(YES, low_pressure=YES)])
    assert weather.solve({"low_pressure": NO}, do={"barometer_falls": YES})["storm"] == NO
    assert not weather.acts_on("barometer_falls", "storm") and weather.acts_on("low_pressure", "storm")


def test_nothing_can_cause_itself():
    with pytest.raises(ValueError, match="hen, egg|egg, hen"):
        equations([], hen=[rule(YES, egg=YES)], egg=[rule(YES, hen=YES)])


def test_against_the_definition_word_by_word():
    """The search only looks on the way from the cause to the effect.  Here it is held against one that tries every set, for all small models of random rules."""
    import itertools
    import random

    dice = random.Random(3)
    for _ in range(150):
        names, rules = ["a", "b"], {}
        for effect in ("c", "d", "e"):
            rules[effect] = [rule(dice.choice((NO, YES)), **{each: dice.choice((NO, YES)) for each in dice.sample(names, 2)}) for _ in range(2)]
            names.append(effect)
        model = equations(["a", "b"], **rules)
        context = {"a": dice.choice((NO, YES)), "b": dice.choice((NO, YES))}
        actual = model.solve(context)
        others = ["a", "b", "c", "d"]

        def is_enough(some, model=model, context=context, actual=actual, others=others):
            flipped = {each: NO if actual[each] == YES else YES for each in some}
            rest = [each for each in others if each not in some]
            sets = itertools.chain.from_iterable(itertools.combinations(rest, size) for size in range(len(rest) + 1))
            return any(model.solve(context, {**{each: actual[each] for each in held}, **flipped})["e"] != actual["e"] for held in sets)

        enough = [set(some) for size in range(1, 4) for some in itertools.combinations(others, size) if is_enough(some)]
        by_the_book = {frozenset(each) for each in enough if not any(other < each for other in enough)}
        found = {frozenset(each) for each in causes(model, context, "e")}
        assert found == by_the_book
