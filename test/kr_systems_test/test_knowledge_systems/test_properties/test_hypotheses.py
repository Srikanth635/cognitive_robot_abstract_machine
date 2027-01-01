"""What rests on the word of a model is a hypothesis, as in every system that builds on the core."""

from kr_systems import IsHypothesis, SaidBy, StandingOf, Trust
from krrood.entity_query_language.factories import and_, entity, variable

from kr_systems.knowledge_systems.properties import Mug, Properties, Property


def test_what_a_model_said_and_what_follows_from_it_is_a_hypothesis():
    properties = Properties()
    said = variable(Property, properties.statements)
    found = entity(said).where(and_(IsHypothesis(statement=said), StandingOf(statement=said) == "open")).tolist()
    assert found == properties.hypotheses == entity(said).where(SaidBy(statement=said) == "claude-haiku-5-5").tolist()
    assert {"Book"} <= {each.thing.name for each in found} and "Mug" not in {each.thing.name for each in found}
    assert {"suggested", "derived"} <= {str(each.origin) for each in found}


def test_an_observation_changes_the_standing_and_not_the_statement():
    properties = Properties()
    said = properties.observe("Book", "weight", 50.0, source="scale")
    assert said.standing == "disagreed" and said.is_hypothesis and said.value == Properties().of("Book").weight
    assert properties.of("Book").details("weight").standing == "disagreed"
    each = variable(Property, properties.statements)
    assert entity(each).where(StandingOf(statement=each) == "disagreed").tolist() == [said]
    assert properties.observe("Book", "weight", float(said.value), source="scale").standing == "mixed"


def test_what_is_observed_of_one_thing_also_speaks_for_or_against_what_is_usual():
    properties, mug = Properties(), Mug(name="mug_3", fill_level=0.9)
    assert properties.observe(mug, "fill_level", 0.88, source="simulation").standing == "agreed"
    assert properties.of("Mug").details("fill_level").standing == "open"  # nobody says how full mugs usually are
    assert properties.observe(mug, "material", "steel", source="camera").standing == "agreed"  # less usual, but usual
    assert properties.of("Mug").details("material").standing == "agreed"
    assert properties.observe(mug, "has_handle", False, source="camera").standing == "disagreed"


def test_an_observation_is_only_about_what_was_said_at_that_time():
    properties = Properties()
    assert properties.observe(Mug(name="mug_3", fill_level=0.9), "fill_level", 0.5, source="simulation").standing == "disagreed"
    assert properties.of(Mug(name="mug_3", fill_level=0.9)).details("fill_level").standing == "disagreed"
    assert properties.of(Mug(name="mug_3", fill_level=0.1)).details("fill_level").standing == "open"


def test_what_the_world_says_was_seen_and_what_follows_is_no_surer_than_what_it_rests_on():
    mug = Mug(name="mug_3", material="steel")
    assert mug.details("material").trust is Trust.SIMULATED and mug.details("colour").trust is Trust.WRITTEN
    assert mug.details("brittle").trust is Trust.WRITTEN, "the rule was written down"


def test_what_follows_from_something_doubted_is_doubted():
    properties = Properties()
    properties.observe("Mug", "brittle", False, source="camera")
    assert properties.of("Mug").details("fragile").trust is Trust.DOUBTED


def test_an_observation_can_be_of_the_real_world():
    properties = Properties()
    weight = float(Mug(name="Mug").weight)
    assert properties.observe("Mug", "empty_weight", weight, source="scale").trust is Trust.SIMULATED
    assert properties.observe("Mug", "empty_weight", weight, source="scale", is_simulation=False).trust is Trust.SEEN


def test_an_observation_of_one_thing_says_nothing_of_another_with_the_same_name():
    properties = Properties()
    ours, theirs = (Mug(name="mug", full_name=f"{place}/mug") for place in ("kitchen", "office"))
    properties.observe(ours, "has_handle", False, source="camera")
    assert properties.of(ours).details("has_handle").standing == "disagreed"
    assert properties.of(theirs).details("has_handle").standing == "open"


def test_the_trust_in_everything_can_be_told():
    assert {each.trust for each in Properties().statements} == {Trust.GUESSED, Trust.WRITTEN}
