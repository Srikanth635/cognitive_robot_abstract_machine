"""
What the physics system does about what nobody has told it, and which values it refuses.
"""

import json

import pytest
from krrood.entity_query_language.factories import entity, variable
from kr_systems import (
    DOES_NOT_APPLY,
    BasicFact,
    BasicFacts,
    Claim,
    OneOf,
    Prepared,
    Rank,
    Step,
    TellsBasicFacts,
    Trial,
    Trust,
)
from kr_systems.knowledge_systems.physics import PhysicsSystem, TraitName
from kr_systems.knowledge_systems.physics.digital_twin import PhysicsInWorld
from kr_systems.knowledge_systems.physics.exceptions import (
    ImpossibleObservation,
    NoSuchTrait,
    StateOfNoSingleThing,
)
from kr_systems.knowledge_systems.physics.system import KeptSort
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug

from .answers import ANSWERS, answer

FRICTION = TraitName.FRICTION_IN_HAND


class KnowsMaterials(TellsBasicFacts):
    """
    Another system, which knows that glasses are of glass and boxes of paper.
    """

    def basic_facts(self):
        return [
            Claim(
                kind=kind,
                fact=BasicFact.MATERIAL,
                value=OneOf(words=frozenset({material})),
                rank=Rank.WRITTEN,
                told_by="materials",
            )
            for kind, material in (("Glass", "glass"), ("Box", "paper"))
        ]


@pytest.fixture
def in_world():
    return PhysicsInWorld()


def kept_file(*, path, entry):
    """
    Writes a file in which something is kept of a glass and of a hammer.
    """
    good = {"model": "a model", "when": "", "answer": ANSWERS["traits of hammer"]}
    estimates = {"glass": entry, "hammer": good}
    path.write_text(
        json.dumps({KeptSort.ESTIMATES: estimates, KeptSort.OBSERVATIONS: {}})
    )
    return PhysicsSystem(learned_path=path, library_path=None)


# %% the steps


def test_what_is_stored_is_recalled_however_it_is_written(informed_physics):
    for name in ("glass", "Glass", "GLASS"):
        found = informed_physics.find_out(thing=name, property_name=FRICTION)
        assert (found.step, found.is_carried_over) == (Step.RECALLED, False)
        assert found.value == found.source.value


def test_something_unheard_of_goes_by_its_more_general_kind_and_nobody_is_asked(
    informed_physics,
):
    model = Prepared(answers={})
    with informed_physics.asking(model):
        found = informed_physics.find_out(thing="wine glass", property_name=FRICTION)
        assert not informed_physics.look_up(thing="wine glass").mass.value.is_empty()
    usual = informed_physics.find_out(thing="glass", property_name=FRICTION)
    assert found.value == usual.value and not model.asked
    assert (found.step, found.trust, found.is_hypothesis) == (
        Step.WORKED_OUT,
        Trust.GUESSED,
        True,
    )


def test_a_model_is_asked_last_and_its_answer_is_recalled(physics):
    with physics.asking(Prepared(answers=ANSWERS)):
        asked = physics.find_out(thing="glass", property_name=FRICTION)
    again = physics.find_out(thing="glass", property_name=FRICTION)
    assert (asked.step, again.step) == (Step.ASKED, Step.RECALLED)
    assert asked.value == again.value


def test_what_nobody_knows_says_what_would_tell_it_and_what_it_matters_for(physics):
    found = physics.find_out(thing="samovar", property_name=TraitName.FULL_MASS)
    assert (found.step, found.trial) == (Step.NOT_KNOWN, Trial.LIFTING)
    assert found.affected_actions == ("PickingUp", "Transporting")
    bearable = TraitName.BEARABLE_LANDING_SPEED
    found = physics.find_out(thing="samovar", property_name=bearable)
    assert found.trial is None and found.affected_actions == ("Placing",)


def test_what_makes_no_sense_is_an_answer(informed_physics):
    found = informed_physics.find_out(
        thing="sledge hammer", property_name=TraitName.INNER_RADIUS
    )
    assert found.value is DOES_NOT_APPLY and found.step is Step.WORKED_OUT


def test_the_weight_now_follows_from_other_traits(informed_physics):
    found = informed_physics.find_out(thing="glass", property_name=TraitName.MASS)
    assert found.step is Step.WORKED_OUT and not found.is_carried_over


def test_a_trait_that_there_is_not_is_refused(physics):
    with pytest.raises(NoSuchTrait, match="colour"):
        physics.find_out(thing="glass", property_name="colour")


# %% another material


def test_of_another_material_only_the_form_is_carried_over(informed_physics):
    BasicFacts(systems=[informed_physics, KnowsMaterials()]).connect()
    paper_glass = informed_physics.look_up(thing="paper glass")
    assert {each.trait_name for each in paper_glass.traits} == {
        TraitName.BASE_RADIUS,
        TraitName.INNER_RADIUS,
        TraitName.INNER_HEIGHT,
    }
    glass_glass = informed_physics.look_up(thing="glass glass")
    assert glass_glass.bearable_press.is_carried_over


def test_a_noted_material_leaves_the_form_known(in_world, small_world):
    small_world.note(thing=small_world.vase, material="ceramic")
    vase = in_world.look_up(thing=small_world.vase)
    assert vase.inner_height.is_carried_over
    assert vase.bearable_press not in vase.traits


# %% learning by acting


def test_what_was_tried_on_one_thing_counts_for_it_and_widens_its_sort(
    in_world, small_world
):
    learned = in_world.learn_by_acting(
        thing=small_world.vase,
        property_name=FRICTION,
        value=0.1,
        source="robot",
        is_simulation=False,
    )
    assert (learned.step, learned.trust) == (Step.TRIED, Trust.SEEN)
    assert learned.value.lower == learned.value.upper == 0.1
    other = in_world.find_out(thing=small_world.fallen_vase, property_name=FRICTION)
    assert other.step is Step.RECALLED and other.value.lower == 0.1
    assert not other.evidence[0].is_simulation


def test_what_was_seen_of_an_unknown_sort_is_a_guess_for_others_of_it(physics):
    learned = physics.learn_by_acting(
        thing="samovar", property_name="full_mass", value=3.0, source="robot"
    )
    assert (learned.step, learned.trust) == (Step.TRIED, Trust.GUESSED)
    again = PhysicsSystem(learned_path=physics.learned_path, library_path=None)
    assert again.look_up(thing="Samovar").full_mass.value.lower == 3.0


def test_what_one_thing_weighs_now_says_nothing_of_others(in_world, small_world):
    learned = in_world.learn_by_acting(
        thing=small_world.vase, property_name="mass", value=0.7, source="robot"
    )
    assert (learned.step, learned.value.lower) == (Step.TRIED, 0.7)
    other = in_world.look_up(thing=small_world.fallen_vase)
    assert other.mass.value.lower < 0.7 < other.mass.value.upper
    with pytest.raises(StateOfNoSingleThing):
        in_world.observe(
            thing="vase", trait_name=TraitName.MASS, observed=0.7, source="robot"
        )


def test_a_thing_is_not_taken_for_a_sort_of_the_same_name(in_world, small_world):
    before = in_world.look_up(thing="mug").friction_in_hand.value
    in_world.observe(
        thing=small_world.mug, trait_name=FRICTION, observed=0.6, source="robot"
    )
    after = in_world.look_up(thing="mug").friction_in_hand.value
    assert after == before


def test_two_programs_keep_what_both_have_seen(physics):
    other = PhysicsSystem(learned_path=physics.learned_path, library_path=None)
    for system, mass in ((physics, 2.0), (other, 4.0)):
        system.observe(
            thing="samovar", trait_name=TraitName.FULL_MASS, observed=mass, source="a"
        )
    found = other.look_up(thing="samovar").full_mass.value
    assert (found.lower, found.upper) == (2.0, 4.0)


# %% in a world


def test_the_world_counts_first(in_world, small_world):
    found = in_world.find_out(
        thing=small_world.mug, property_name=TraitName.BASE_RADIUS
    )
    assert found.step is Step.LOOKED and found.value.lower == pytest.approx(0.035)


def test_an_annotation_goes_by_the_class_that_its_own_is_derived_from(
    in_world, small_world
):
    found = in_world.find_out(thing=small_world.mug, property_name=FRICTION)
    usual = in_world.find_out(thing=Mug, property_name=FRICTION)
    assert found.value == usual.value
    assert (found.step, usual.step) == (Step.WORKED_OUT, Step.RECALLED)


def test_it_can_be_asked_for_in_a_query(in_world, small_world):
    thing = variable(HasRootBody, small_world.world.semantic_annotations)
    found = in_world.find_out(thing=thing, property_name=FRICTION)
    unknown = entity(thing).where(found.step == Step.NOT_KNOWN).tolist()
    assert unknown == [small_world.table]


def test_what_is_stored_can_be_asked_about(in_world, small_world):
    known = in_world.look_up(thing=small_world.mug)
    for name in (FRICTION, TraitName.BASE_RADIUS):
        by_thing, by_known = (
            in_world.find_out(thing=each, property_name=name)
            for each in (small_world.mug, known)
        )
        assert by_thing == by_known


# %% what cannot be right


@pytest.mark.parametrize("observed", [-1.0, 0.0, 5.0, float("nan")])
def test_an_impossible_observation_is_refused_and_not_kept(physics, observed):
    with pytest.raises(ImpossibleObservation):
        physics.observe(
            thing="glass", trait_name=FRICTION, observed=observed, source="a sensor"
        )
    assert not physics.look_up(thing="glass").traits


@pytest.mark.parametrize(
    "damaged",
    [
        {"model": "m", "answer": answer(friction_in_hand=(5.0, 9.0))},
        {"model": "m", "answer": answer() | {"friction_in_hand": {"high": 1.0}}},
        {"model": "m", "answer": {"friction_in_hand": {"low": 0.5, "high": 1.0}}},
        {"model": "m"},
    ],
)
def test_a_damaged_entry_costs_only_itself_and_is_asked_anew(tmp_path, damaged):
    physics = kept_file(path=tmp_path / "learned.json", entry=damaged)
    assert not physics.look_up(thing="glass").traits
    assert physics.look_up(thing="hammer").traits and physics.stored
    with physics.asking(Prepared(answers=ANSWERS)):
        assert physics.look_up(thing="glass").friction_in_hand.value.upper == 1.0


def test_an_entry_without_what_others_knew_is_no_damage(tmp_path):
    partial = answer()
    for name in (TraitName.EMPTY_MASS, TraitName.INNER_RADIUS):
        del partial[name]
    physics = kept_file(
        path=tmp_path / "learned.json", entry={"model": "m", "answer": partial}
    )
    assert physics.look_up(thing="glass").inner_height.value.upper == 0.12
