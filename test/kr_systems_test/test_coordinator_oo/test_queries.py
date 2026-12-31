"""
Every decision can be asked for in CRAM's own query language.
"""

from .conftest import PHYSICS, SPEED
from kr_systems.knowledge_core import SaidBy, StandingOf, Statement
from krrood.entity_query_language.factories import and_, entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from .test_trust import against_the_shelf, earned, one_run

from kr_systems.coordinator_oo import (
    Clash,
    Decision,
    Ending,
    Expected,
    Fact,
    IsBehind,
    IsUndone,
    MistakeOf,
    OutcomeOf,
    ReachedTheAction,
    RestsOn,
    RuledOut,
    SettledBy,
    SpeaksAgainst,
    SpeaksFor,
    TrustChange,
)  # fmt: skip


def test_what_spoke_for_and_against(kitchen):
    against_the_shelf(kitchen)
    kitchen.prepared()
    coordinator = kitchen.coordinator
    decision, said = (
        variable(Decision, coordinator.decisions),
        variable(Statement, coordinator.said),
    )
    [row] = (
        set_of(decision, said)
        .where(SpeaksAgainst(statement=said, decision=decision))
        .tolist()
    )
    assert (row[decision].value, row[said].expert.name) == ("shelf", "causes")
    assert [
        each.words
        for each in entity(said)
        .where(
            SpeaksFor(statement=said, decision=decision),
            RestsOn(statement=said, decision=decision),
        )
        .tolist()
    ] == ["the jar is usually on the shelf"]


def test_what_settled_it_and_what_was_ruled_out(kitchen):
    kitchen.room["shelf"] = False
    kitchen.prepared()
    decision, fact = (
        variable(Decision, kitchen.coordinator.decisions),
        variable(Fact, kitchen.coordinator.steps[0].facts),
    )
    assert [
        each.field
        for each in entity(decision)
        .where(SettledBy(decision=decision) == "the world")
        .tolist()
    ] == ["goal"]
    assert [
        each.option
        for each in entity(fact)
        .where(RuledOut(statement=fact, decision=decision))
        .tolist()
    ] == ["shelf"]


def test_whose_mistake_and_what_got_lost(kitchen):
    step = kitchen.prepared()
    step.reached(goal="ledge", **{SPEED: 0.4})
    kitchen.stands = False
    step.finish(done=True, source=PHYSICS)
    ending, decision = (
        variable(Ending, kitchen.coordinator.endings),
        variable(Decision, kitchen.coordinator.decisions),
    )
    assert entity(ending).where(
        MistakeOf(ending=ending) == "a decision never reached the action",
        OutcomeOf(ending=ending) == "not as wanted",
    ).tolist() == [step.ending]
    assert [
        each.field
        for each in entity(decision)
        .where(not_(ReachedTheAction(decision=decision)))
        .tolist()
    ] == ["goal"]


def test_why_it_trusts_whom(kitchen):
    earned(kitchen)
    change, clash = (
        variable(TrustChange, kitchen.coordinator.trust_changes),
        variable(Clash, kitchen.coordinator.clashes),
    )
    behind = set_of(change, clash).where(
        IsBehind(clash=clash, change=change), not_(IsUndone(change=change))
    )
    assert len(behind.tolist()) == 4


def test_everything_at_once(kitchen):
    against_the_shelf(kitchen)
    one_run(kitchen, stands=True)
    said = variable(Statement, kitchen.coordinator.statements)
    agreed = (
        entity(said)
        .where(
            and_(
                StandingOf(statement=said) == "agreed",
                SaidBy(statement=said) == "a scripted model",
            )
        )
        .tolist()
    )
    assert any(isinstance(each, Expected) for each in agreed)


def test_a_query_can_be_read_aloud(kitchen):
    kitchen.prepared()
    decision, said = (
        variable(Decision, kitchen.coordinator.decisions),
        variable(Statement, kitchen.coordinator.said),
    )
    for query in (
        set_of(decision, said).where(SpeaksAgainst(statement=said, decision=decision)),
        entity(decision).where(SettledBy(decision=decision) == "reasoning"),
        entity(decision).where(not_(ReachedTheAction(decision=decision))),
    ):
        assert verbalize_expression(query)
        print(verbalize_expression(query))
