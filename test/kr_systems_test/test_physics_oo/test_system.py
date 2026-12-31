"""
What the system knows, whom it asks and what it learns.
"""

import subprocess
import sys

import pytest
from kr_systems.knowledge_core import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    KnowledgeSystem,
    Prepared,
    Statement,
)
from krrood.entity_query_language.factories import entity, variable
from kr_systems.physics_oo import (
    CrushForecast,
    EstimateTraits,
    GripForecast,
    Origin,
    PhysicalThing,
    PhysicsSystem,
    ThingNotRecognized,
    Trait,
    TraitName,
)

from .answers import ANSWERS, answer

# %% asking


def test_nobody_is_asked_outside_of_asking(physics):
    assert physics.look_up(thing="glass").mass is NOT_KNOWN


def test_what_a_model_said_is_kept_and_not_asked_again(physics):
    model = Prepared(answers=ANSWERS)
    with physics.asking(model) as asked:
        physics.look_up(thing="glass")
        physics.look_up(thing="glass")
    assert len(model.asked) == 1 and asked.learned == ["glass"]
    again = PhysicsSystem(learned_path=physics.learned_path, library_path=None)
    glass = again.look_up(thing="glass")
    assert glass.friction_in_hand.value.lower == 0.5
    assert glass.friction_in_hand.said_by == model.name
    assert glass.friction_in_hand.is_hypothesis


def test_without_an_answer_nothing_is_known(physics):
    with physics.asking(Prepared(answers={})):
        assert physics.look_up(thing="glass").traits == []


def test_a_word_that_means_nothing_has_no_traits(physics):
    nothing = answer() | {"found": "no such thing"}
    with physics.asking(Prepared(answers={"traits of blorf": nothing})):
        assert not physics.look_up(thing="blorf").traits


def test_only_what_it_can_read_is_recognized(physics):
    with pytest.raises(ThingNotRecognized, match="int"):
        physics.look_up(thing=5)


def test_a_thing_is_the_same_until_something_new_is_known(informed_physics):
    glass = informed_physics.look_up(thing="glass")
    assert informed_physics.look_up(thing="glass") is glass
    assert informed_physics.look_up(thing=glass) is glass
    informed_physics.observe(
        thing="glass",
        trait_name=TraitName.FRICTION_IN_HAND,
        observed=0.3,
        source="test",
    )
    assert informed_physics.look_up(thing="glass") is not glass


# %% what cannot be right


@pytest.mark.parametrize(
    "changed, complaint",
    [
        ({"friction_in_hand": (0.0, 0.5)}, "more than 0"),
        ({"friction_on_surface": (0.5, 5.0)}, "more than 2"),
        ({"full_mass": (0.1, 0.2)}, "less than empty_mass"),
        ({"inner_radius": None}, "neither"),
        ({"full_mass": (400.0, 600.0)}, "litres"),
    ],
)
def test_a_wrong_answer_is_sent_back(physics, changed, complaint):
    model = Prepared(answers={"traits of glass": [answer(**changed), answer()]})
    with physics.asking(model):
        glass = physics.look_up(thing="glass")
    assert len(model.asked) == 2 and complaint in str(model.asked[1])
    assert glass.full_mass.value.upper == 0.6


def test_right_answers_are_not_complained_about():
    contract = EstimateTraits()
    for subject, each in ANSWERS.items():
        assert contract.check(subject, contract.read(subject, each)) == []


# %% what is seen


def test_an_observation_widens_the_range_and_never_narrows_it(informed_physics):
    for observed in (0.7, 0.3):
        informed_physics.observe(
            thing="glass",
            trait_name=TraitName.FRICTION_IN_HAND,
            observed=observed,
            source="test",
        )
    friction = informed_physics.look_up(thing="glass").friction_in_hand
    assert (friction.value.lower, friction.value.upper) == (0.3, 1.0)
    assert [each.agrees for each in friction.evidence] == [True, False]


# %% forecasts


def test_the_same_question_gets_the_same_forecast(informed_physics):
    def ask(setting):
        return informed_physics.forecast(
            forecast_type=GripForecast, thing="glass", setting=setting
        )

    assert ask(20.0) is ask(20.0) and ask(20.0) is not ask(21.0)
    assert len(informed_physics.forecasts) == 2


def test_traits_that_make_no_sense_do_not_apply(informed_physics):
    assert informed_physics.look_up(thing="hammer").inner_radius is DOES_NOT_APPLY


# %% as every system


def test_it_is_a_knowledge_system(informed_physics):
    informed_physics.forecast(forecast_type=CrushForecast, thing="glass", setting=5.0)
    assert isinstance(informed_physics, KnowledgeSystem)
    for kind in (PhysicalThing, Trait, CrushForecast):
        found = entity(variable(kind, informed_physics.stored)).tolist()
        assert found
    statements = informed_physics.statements
    assert statements and all(isinstance(each, Statement) for each in statements)
    assert all(each.is_hypothesis for each in statements if each.said_by)


def test_the_library_holds_answers_that_pass_the_checks():
    physics = PhysicsSystem()
    contract = physics.contract
    kept = physics._library["estimates"]
    assert "Mug" in kept
    for sort, each in kept.items():
        assert contract.check(sort, contract.read(sort, each["answer"])) == []
    assert physics.look_up(thing="Mug").friction_in_hand.origin is Origin.ESTIMATED


@pytest.mark.parametrize("package_name", ["physics_oo", "physics_sdt"])
def test_it_needs_no_other_system(package_name):
    code = f"import sys; from kr_systems import {package_name}; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    others = {
        "properties_oo",
        "minsky_oo",
        "sensorimotor_oo",
        "causal_oo",
        "planner_oo",
        "coordinator_oo",
    }
    loaded_systems = {
        each.removeprefix("kr_systems.").partition(".")[0]
        for each in loaded.stdout.split()
        if each.startswith("kr_systems.")
    }
    assert package_name in loaded_systems
    assert not loaded_systems & others
