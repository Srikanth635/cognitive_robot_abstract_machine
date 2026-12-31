"""What a system is given instead of a world."""

from dataclasses import dataclass

import pytest

from kr_systems.knowledge_core import NOT_KNOWN, FactSource, GivenFacts, NobodyGaveThatFact, YesOrNo


class Thing:
    pass


@dataclass(kw_only=True, eq=False)
class IsWarm(YesOrNo):
    thing: Thing
    above: float = 30.0

    @property
    def said(self):
        raise AssertionError("a stand-in does not look")


def test_it_says_what_it_was_given():
    cup, plate, world = Thing(), Thing(), GivenFacts()
    world.give(question=IsWarm(thing=cup), holds=True, source=FactSource.NOTED)
    world.give(question=IsWarm(thing=plate), holds=NOT_KNOWN, source=FactSource.NOT_SEEN)
    fact = world.ask(IsWarm(thing=cup), asked_by="properties")
    assert fact.holds is True and fact.source is FactSource.NOTED and world.facts == [fact]
    assert world.ask(IsWarm(thing=plate)).holds is NOT_KNOWN


def test_what_nobody_gave_is_an_error_and_not_unknown():
    cup, world = Thing(), GivenFacts()
    world.give(question=IsWarm(thing=cup), holds=True)
    for other in (IsWarm(thing=cup, above=50.0), IsWarm(thing=Thing())):
        with pytest.raises(NobodyGaveThatFact):
            world.ask(other)


def test_it_can_change_its_mind():
    cup, world = Thing(), GivenFacts()
    for holds in (True, False):
        world.give(question=IsWarm(thing=cup), holds=holds)
        assert world.ask(IsWarm(thing=cup)).holds is holds
    assert [each.holds for each in world.facts] == [True, False]


def test_a_query_is_given_as_that_query():
    query, world = object(), GivenFacts()
    world.give(question=query, holds=["cup"])
    assert world.ask(query).holds == ["cup"]


@dataclass(kw_only=True, eq=False)
class Notebook(GivenFacts):
    """
    Its notes change, and nobody tells it.
    """

    notes: dict
    source: FactSource = FactSource.NOTED

    def _look(self, *, question):
        return self.notes[question.thing], self.source


def test_a_note_that_was_changed_is_noticed_by_everybody():
    cup = Thing()
    world = Notebook(notes={cup: 0.2})
    for who in ("physics", "properties", "physics"):
        assert world.ask(IsWarm(thing=cup), asked_by=who).holds == 0.2
    assert len(world.facts) == 2
    world.notes[cup] = 0.9
    for who in ("properties", "physics"):
        assert world.ask(IsWarm(thing=cup), asked_by=who).holds == 0.9


def test_what_is_measured_is_looked_up_once_until_the_world_changes():
    cup = Thing()
    world = Notebook(notes={cup: 0.2}, source=FactSource.MEASURED)
    first = world.ask(IsWarm(thing=cup))
    world.notes[cup] = 0.9
    assert world.ask(IsWarm(thing=cup)) is first
