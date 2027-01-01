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
    IsCalled,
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


def test_a_variable_is_found_by_its_name_as_it_is_written_in_code(watering):
    some = variable(CausalVariable, watering.variables)
    assert names(entity(some).where(IsCalled(variable=some, name="tilt_speed")).tolist()) == {"tilt speed"}
    assert names(entity(some).where(IsCalled(variable=some, name="tilt speed")).tolist()) == {"tilt speed"}


def test_an_action_that_was_asked_for_twice_has_the_same_causes():
    """Each part of a query may ask for the model anew."""
    system = CausalSystem()

    def count(relation, causes, effects):
        cause, effect = variable(CausalVariable, causes), variable(CausalVariable, effects)
        return len(set_of(cause, effect).where(relation(cause=cause, effect=effect)).tolist())

    once = system.model_of("Pouring")
    for relation in (Causes, DirectlyCauses):
        expected = count(relation, once.variables, once.outcomes)
        assert expected and count(relation, system.model_of("Pouring").variables, system.model_of("Pouring").outcomes) == expected
        assert not count(relation, once.variables, system.model_of("Carrying").outcomes)


def test_what_is_not_wanted_is_something_else_than_what_nobody_cares_about(watering):
    [time] = watering.explain(tilt_speed="fast", spilled="little")
    fact = variable(Fact, time.facts)
    assert names(entity(fact).where(IsWanted(fact=fact) == False).tolist()) == {"spilled is little"}
    assert len(entity(fact).where(not_(IsWanted(fact=fact))).tolist()) == len(time.facts)
