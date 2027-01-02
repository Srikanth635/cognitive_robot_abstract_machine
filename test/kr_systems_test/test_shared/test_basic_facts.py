"""Several systems say something of the same thing, and nobody has to agree."""

from dataclasses import dataclass, field

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems import (
    NOT_KNOWN,
    BasicFact,
    BasicFacts,
    Claim,
    Extent,
    GoesByBasicFacts,
    IsDisputed,
    IsStrained,
    OneOf,
    Rank,
    SettledFact,
    Side,
    TellsBasicFacts,
    Trust,
)


@dataclass
class Told(TellsBasicFacts):
    claims: list = field(default_factory=list)

    def basic_facts(self):
        return self.claims


def width(low, high, rank=Rank.WRITTEN, kind="Cup", fact=BasicFact.WIDTH, **more):
    return Claim(kind=kind, fact=fact, value=Extent(low=low, high=high), rank=rank, told_by="somebody", **more)


def facts(*claims):
    return BasicFacts(systems=[Told([each]) for each in claims])


def test_a_written_one_counts_more_than_a_guess_and_both_are_kept():
    found = facts(width(8, 11, Rank.GUESSED, said_by="a model"), width(7, 9)).of("Cup", BasicFact.WIDTH)
    assert found.value == Extent(low=7, high=9) and found.rank is Rank.WRITTEN and len(found.claims) == 2


def test_two_that_overlap_give_what_they_share():
    found = facts(width(7, 9), width(8, 11)).of("Cup", BasicFact.WIDTH)
    assert found.value == Extent(low=8, high=9) and not found.is_disputed


def test_two_that_have_nothing_in_common_are_disputed_and_the_careful_end_depends_on_the_question():
    place = facts(width(5, 6), width(8, 11), width(1, 2, kind="Egg"))
    found = place.of("cup", BasicFact.WIDTH)
    assert found.is_disputed and (found.careful(Side.LOW), found.careful(Side.HIGH)) == (5, 11)
    fact = variable(SettledFact, place.settled)
    assert [each.kind for each in entity(fact).where(IsDisputed(fact=fact)).tolist()] == ["Cup"]


def test_two_that_meet_are_strained_if_what_is_typical_for_one_is_unusual_for_the_other():
    place = facts(width(5, 12, typical=6), width(8, 11, typical=9), width(1, 3, kind="Egg", typical=2), width(1, 3, kind="Egg", typical=1))
    fact = variable(SettledFact, place.settled)
    assert [each.kind for each in entity(fact).where(IsStrained(fact=fact)).tolist()] == ["Cup"]


def test_what_was_measured_on_a_thing_counts_for_it_and_only_widens_what_is_usual():
    place = facts(width(7, 9), width(9.4, 9.4, Rank.MEASURED, thing="cup_2"))
    assert place.of("Cup", BasicFact.WIDTH, thing="cup_2").value == Extent(low=9.4, high=9.4)
    assert place.of("Cup", BasicFact.WIDTH).value == Extent(low=7, high=9.4)


def test_enough_things_say_what_is_usual():
    seen = [width(size, size, Rank.MEASURED, thing=f"cup_{size}") for size in (8, 9, 10)]
    found = facts(width(3, 4), *seen).of("Cup", BasicFact.WIDTH)
    assert found.value == Extent(low=8, high=10) and found.rank is Rank.OBSERVED and [*found.overruled]


def test_another_meaning_is_another_fact():
    place = facts(width(7, 9), width(5, 6, fact=BasicFact.INNER_WIDTH))
    assert not any(each.is_disputed for each in place.settled) and not place.misfits


def test_an_inside_that_is_wider_than_the_outside_does_not_fit():
    (found,) = facts(width(7, 9, fact=BasicFact.LENGTH), width(12, 13, fact=BasicFact.INNER_WIDTH)).misfits
    assert found.smaller.fact is BasicFact.INNER_WIDTH


def test_a_claim_with_a_condition_counts_only_if_that_holds():
    place = facts(width(7, 9, conditions=frozenset({"wet"})))
    assert place.of("Cup", BasicFact.WIDTH) is NOT_KNOWN
    assert place.of("Cup", BasicFact.WIDTH, conditions=["wet"]).value == Extent(low=7, high=9)


def test_the_three_systems_mean_the_same_by_it():
    frames = pytest.importorskip("kr_systems.knowledge_systems.frames.asking.frames")
    properties, physics = pytest.importorskip("kr_systems.knowledge_systems.properties"), pytest.importorskip("kr_systems.knowledge_systems.physics.system")
    place = BasicFacts(systems=[frames.Frames(), properties.Properties(), physics.PhysicsSystem()])
    told_by_two = [each for each in place.settled if len({claim.told_by for claim in each.claims}) > 1]
    assert len(told_by_two) > 100 and not place.misfits
    assert not [str(each) for each in told_by_two if each.is_disputed]
    mug = place.of("Mug", BasicFact.WIDTH)
    assert 0.05 < mug.value.low < mug.value.high < 0.15 and mug.rank is Rank.WRITTEN


@pytest.mark.parametrize("kind", ["Cup", "Glass", "Bowl", "Plate", "Apple", "Knife", "Spoon", "Fork"])
def test_the_frames_tell_of_every_kind_whether_it_is_a_class_or_in_a_file(kind):
    frames = pytest.importorskip("kr_systems.knowledge_systems.frames.asking.frames").Frames()
    told = {each.fact: each.value for each in frames.basic_facts() if each.kind == kind}
    assert {BasicFact.WIDTH, BasicFact.HEIGHT, BasicFact.MASS} <= told.keys()
    assert told[BasicFact.HAS_HANDLE] == OneOf(words=frozenset({bool(frames.frame(kind).has_handle)}))


def test_words_share_what_both_name():
    one, other = OneOf(words=frozenset({"steel", "glass"})), OneOf(words=frozenset({"steel"}))
    assert one.shared_with(other) == other


class Asks(Told, GoesByBasicFacts):
    pass


def test_a_system_is_told_what_others_know_and_not_what_it_said_itself():
    one, other = Asks([width(1, 2)]), Told([width(7, 9), width(3, 4, fact=BasicFact.HEIGHT, conditions=frozenset({"wet"}))])
    assert not one.told_by_others("cup")
    BasicFacts(systems=[one, other]).connect()
    told = one.told_by_others("cup")
    assert told.keys() == {BasicFact.WIDTH} and told[BasicFact.WIDTH].value == Extent(low=7, high=9)


def test_what_others_do_not_agree_on_is_still_asked():
    one = Asks()
    BasicFacts(systems=[one, Told([width(1, 2)]), Told([width(7, 9)])]).connect()
    assert not one.told_by_others("cup")


# %% sources and rules of thumb


def test_a_value_that_was_copied_has_one_source():
    original, copied = width(7, 9), width(7, 9, taken_from="somebody")
    other = width(8, 9, said_by="a model")
    assert facts(original, copied).of("Cup", BasicFact.WIDTH).sources == {original.told_by}
    assert facts(original, other).of("Cup", BasicFact.WIDTH).sources == {original.told_by, other.said_by}


def test_a_guess_that_was_copied_does_not_agree_with_itself():
    guess = {"rank": Rank.GUESSED, "said_by": "a model"}
    found = facts(width(7, 9, **guess), width(7, 9, taken_from="somebody", **guess)).of("Cup", BasicFact.WIDTH)
    assert found.trust is Trust.GUESSED


def test_a_rule_of_thumb_gives_way_to_what_was_estimated():
    rule = width(56, 98, typical=75)
    estimated = width(60, 110, typical=80)
    assert rule.is_rule_of_thumb and not estimated.is_rule_of_thumb
    found = facts(rule, estimated).of("Cup", BasicFact.WIDTH)
    assert found.value == estimated.value and not found.is_rule_of_thumb
    assert facts(rule).of("Cup", BasicFact.WIDTH).is_rule_of_thumb


def test_what_the_properties_took_from_the_frames_is_still_the_same_there():
    frames, properties = pytest.importorskip("kr_systems.knowledge_systems.frames.asking.frames"), pytest.importorskip("kr_systems.knowledge_systems.properties")
    place = BasicFacts(systems=[frames.Frames(), properties.Properties()])
    copied = [each for each in place.settled if any(claim.taken_from for claim in each.claims)]
    assert copied and all(each.sources <= {"frames", each.said_by} for each in copied)
    assert all(len({claim.typical for claim in each.claims}) == 1 for each in copied)
