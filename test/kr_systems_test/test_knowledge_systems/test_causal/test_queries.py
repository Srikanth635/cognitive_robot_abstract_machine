"""The same in the entity query language, together with what KRROOD brings."""

from krrood.entity_query_language.factories import entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.causal import (
    ActualCause,
    CanBeChosen,
    CausalSystem,
    CausalVariable,
    Causes,
    Change,
    DirectlyCauses,
    Fact,
    IsCauseOf,
    IsEnough,
    IsHypothesis,
    IsObserved,
    IsSafe,
    IsUnusual,
    IsWanted,
    IsWorthFindingOut,
    Mechanism,
    Prevents,
    Statement,
)


def names(found):
    return {str(each) for each in found}


def test_what_acts_on_an_outcome_and_can_be_chosen(watering):
    cause, effect = variable(CausalVariable, watering.variables), variable(CausalVariable, watering.outcomes)
    query = entity(cause).where(Causes(cause=cause, effect=effect), CanBeChosen(variable=cause))
    assert names(query.tolist()) == {"tilt speed", "pot moved closer"}
    query = entity(cause).where(Causes(cause=cause, effect=effect), not_(DirectlyCauses(cause=cause, effect=effect)))
    assert names(query.tolist()) == {"tilt speed", "fill level"}


def test_why_it_happened(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    cause, effect = variable(Fact, time.facts), variable(Fact, time.facts)
    query = set_of(cause, effect).where(IsWanted(fact=effect) == False, IsCauseOf(cause=cause, effect=effect), IsUnusual(fact=cause), IsObserved(fact=cause))
    assert [(str(row[cause]), str(row[effect])) for row in query.tolist()] == [("tilt speed is fast", "spilled is little")]


def test_what_to_do_otherwise(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    change = variable(Change, time.changes)
    spilled = time.fact("spilled")
    assert names(entity(change).where(Prevents(change=change, effect=spilled), IsEnough(change=change)).tolist()) == {
        "tilt speed: slow instead of fast",
        "tilt speed: medium instead of fast",
        "pot moved closer: yes instead of no",
    }


def test_causes_themselves_can_be_asked_about(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    cause = variable(ActualCause, time.causes_of("spilled"))
    mechanism = variable(Mechanism, watering.mechanisms)
    [found] = entity(cause).where(IsUnusual(fact=cause), cause.facts[0].variable.name == "tilt speed").tolist()
    assert found.would_be == "nothing"
    assert entity(mechanism).where(mechanism.effect.name == "flow", IsHypothesis(statement=mechanism)).tolist()


def test_a_query_can_be_said_in_english(watering):
    cause, effect = variable(CausalVariable, watering.variables), variable(CausalVariable, watering.outcomes)
    said = verbalize_expression(entity(cause).where(Causes(cause=cause, effect=effect), CanBeChosen(variable=cause)))
    assert "cause" in said.lower() and "chosen" in said.lower()


def test_everything_stored_is_a_statement_of_a_model():
    said = variable(Statement, CausalSystem().stored)
    assert all(each.said_by for each in entity(said).where(IsHypothesis(statement=said)).tolist())


def test_what_is_safe_and_what_is_worth_finding_out(watering):
    [soon] = watering.explain(tilt_speed="medium")
    fact, change = variable(Fact, soon.facts), variable(Change, soon.changes)
    assert names(entity(fact).where(IsWorthFindingOut(fact=fact)).tolist()) == {"fill level is half"}
    assert names(entity(change).where(IsSafe(change=change)).tolist()) == {"tilt speed: slow instead of medium"}
