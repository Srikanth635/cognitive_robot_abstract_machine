"""How far a statement can be relied on follows from who said it and what was seen."""

from dataclasses import dataclass

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems.knowledge_core import BasicFact, BasicFacts, Claim, Evidence, Extent, Rank, Standing, Statement, TellsBasicFacts, Trust, TrustOf


@dataclass(frozen=True)
class Said(Statement):
    said_by: str | None = "a model"
    evidence: tuple = ()
    also_said_by: tuple = ()


def seen(agrees=True, **more):
    return Evidence(agrees=agrees, what="it held", source="a run", **more)


REAL, OWN = {"is_simulation": False}, {"rests_on": ("a model",)}


@pytest.mark.parametrize(
    ("said", "trust"),
    [
        (Said(), Trust.GUESSED),
        (Said(also_said_by=("a model",)), Trust.GUESSED),
        (Said(also_said_by=("another",)), Trust.AGREED),
        (Said(said_by=None), Trust.WRITTEN),
        (Said(evidence=(seen(),)), Trust.SIMULATED),
        (Said(evidence=(seen(**REAL),)), Trust.SEEN),
        (Said(evidence=(seen(False),)), Trust.DOUBTED),
        (Said(evidence=(seen(), seen(False))), Trust.DOUBTED),
        (Said(evidence=(seen(**OWN), seen(False, **OWN))), Trust.GUESSED),
        (Said(evidence=(seen(False), seen(**REAL))), Trust.SEEN),
        (Said(evidence=(seen(), seen(False, **REAL))), Trust.DOUBTED),
    ],
)
def test_each_level(said, trust):
    assert said.trust is trust


def test_a_model_does_not_confirm_itself_but_somebody_else():
    evidence = (seen(**OWN),)
    assert Said(evidence=evidence).standing is Standing.OPEN
    assert Said(said_by="another", evidence=evidence).trust is Trust.SIMULATED


def test_it_can_be_asked_for():
    said = variable(Said, [Said(), Said(said_by=None)])
    (found,) = entity(said).where(TrustOf(statement=said) >= Trust.WRITTEN).tolist()
    assert found.said_by is None


def test_two_models_that_agree_on_a_basic_fact_count_more_than_one_that_says_it_twice():
    class Tells(TellsBasicFacts):
        def __init__(self, *who):
            self.who = who

        def basic_facts(self):
            size = Extent(low=1, high=2)
            return [Claim(kind="Cup", fact=BasicFact.WIDTH, value=size, rank=Rank.GUESSED, told_by="x", said_by=each) for each in self.who]

    def trust(*who):
        return BasicFacts(systems=[Tells(*who)]).of("Cup", BasicFact.WIDTH).trust

    assert trust("a", "a") is Trust.GUESSED and trust("a", "b") is Trust.AGREED
