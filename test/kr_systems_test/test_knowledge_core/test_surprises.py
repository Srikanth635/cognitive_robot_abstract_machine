"""What was measured on a thing, held against what is known of its type."""

from dataclasses import dataclass, field

from kr_systems.knowledge_core import BasicFact, BasicFacts, Claim, Extent, Rank, Surprise, Suspected, TellsBasicFacts
from krrood.entity_query_language.factories import entity, variable


@dataclass
class Telling(TellsBasicFacts):
    claims: list = field(default_factory=list)

    def basic_facts(self):
        return self.claims


def claim(low, high=None, rank=Rank.GUESSED, thing=None, fact=BasicFact.HEIGHT):
    return Claim(kind="Lantern", fact=fact, value=Extent(low=low, high=high or low), rank=rank, told_by="somebody", thing=thing,
                 said_by="a model" if rank is Rank.GUESSED else None)  # fmt: skip


def measured(height, thing="this one"):
    return claim(height, rank=Rank.MEASURED, thing=thing)


def surprises(known, *found):
    return BasicFacts(systems=[Telling(known)]).surprises(found)


def test_what_is_a_little_off_is_no_surprise():
    assert surprises([claim(0.1, 0.2)], measured(0.15), measured(0.25), measured(0.07)) == []


def test_what_is_far_off_is_one_in_either_direction():
    large, small = surprises([claim(0.1, 0.2)], measured(0.6), measured(0.02))
    assert round(large.times_off, 6) == 3 and round(small.times_off, 6) == 5


def test_without_anything_known_there_is_none():
    assert surprises([claim(0.1, 0.2, fact=BasicFact.WIDTH)], measured(9.0)) == []


def test_who_is_suspected_depends_on_who_said_it_and_on_others_of_the_type():
    guess, written = claim(0.1, 0.2), claim(0.1, 0.2, rank=Rank.WRITTEN)
    another = measured(0.15, thing="another one")
    for known, suspected in (
        ([guess], Suspected.THE_KNOWLEDGE),
        ([written], Suspected.EITHER),
        ([guess, another], Suspected.THE_THING),
    ):
        (found,) = surprises(known, measured(0.6))
        assert found.suspected is suspected


def test_a_thing_is_not_held_against_itself():
    assert len(surprises([claim(0.1, 0.2), measured(0.6)], measured(0.6))) == 1


def test_they_can_be_asked_for():
    surprise = variable(Surprise, surprises([claim(0.1, 0.2)], measured(0.15), measured(0.6, thing="tall")))
    assert [each.thing for each in entity(surprise).where(surprise.suspected == Suspected.THE_KNOWLEDGE).tolist()] == ["tall"]
