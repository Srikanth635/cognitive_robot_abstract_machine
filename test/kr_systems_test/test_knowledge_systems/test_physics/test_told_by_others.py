"""
What other systems know of a sort of thing, before a model is asked.
"""

from dataclasses import dataclass, field

from .answers import answer
from kr_systems import (
    BasicFact,
    BasicFacts,
    Claim,
    Extent,
    OneOf,
    Prepared,
    Rank,
    TellsBasicFacts,
)
from kr_systems.knowledge_systems.physics import Trait


@dataclass
class Tells(TellsBasicFacts):
    """
    Another system.
    """

    claims: list = field(default_factory=list)

    def basic_facts(self):
        return self.claims


def says(fact, value, rank=Rank.WRITTEN, **more):
    return Claim(
        kind="Glass", fact=fact, value=value, rank=rank, told_by="other", **more
    )


def share(physics, *claims):
    BasicFacts(systems=[physics, Tells([*claims])]).connect()


HEAVY = Extent(low=0.5, high=0.55)


def test_what_is_known_is_not_asked_and_not_kept(physics):
    share(physics, says(BasicFact.EMPTY_MASS, Extent(low=0.25, high=0.28)))
    said = {k: v for k, v in answer().items() if k != "empty_mass"}
    model = Prepared(answers={"traits of glass": said})
    with physics.asking(model):
        glass = physics.look_up(thing="glass")
    assert glass.empty_mass.value.lower == 0.25 and glass.empty_mass.said_by is None
    assert glass.friction_in_hand.said_by == model.name
    assert "empty_mass" not in str(model.asked[0].form)
    assert not [x for x in physics.basic_facts() if x.fact is BasicFact.EMPTY_MASS]


def test_what_a_person_wrote_counts_more_than_a_guess_and_a_guess_does_not(
    informed_physics,
):
    share(informed_physics, says(BasicFact.EMPTY_MASS, HEAVY, Rank.GUESSED))
    assert informed_physics.look_up(thing="glass").empty_mass.value.lower == 0.2
    share(informed_physics, says(BasicFact.EMPTY_MASS, HEAVY))
    glass = informed_physics.look_up(thing="glass")
    assert glass.empty_mass.value.lower == 0.5
    assert glass.full_mass.value.lower == 0.5, "never lighter when it is full"


def test_a_plate_is_not_hollow_and_its_inside_is_still_asked_for(informed_physics):
    share(informed_physics, says(BasicFact.HOLLOW, OneOf(words=frozenset({False}))))
    assert isinstance(informed_physics.look_up(thing="glass").inner_radius, Trait)
