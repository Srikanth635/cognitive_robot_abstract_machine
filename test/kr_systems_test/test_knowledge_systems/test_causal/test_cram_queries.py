"""CRAM's own causal queries, with ``cause`` and ``causes_effect``, on a causal model of this system."""

import pytest

pytest.importorskip("krrood.parametrization.probabilistic_backend")

from krrood.entity_query_language.factories import a, cause
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.causal.circuits import backend_for, class_for
from kr_systems.knowledge_systems.causal import CausalError, CausalSystem


def share(model, effect, value, **do):
    """The same by going through all cases."""
    equations = model.equations
    cases = list(equations.settings(equations.roots))
    return sum(equations.solve(each, model.values_from(do))[effect] == value for each in cases) / len(cases)


def test_which_setting_explains_an_outcome_best(watering):
    Watering = class_for(watering)
    tried = a(Watering)(tilt_speed=cause, pot_moved_closer=cause)
    tried.causes_effect(tried.spilled == "nothing")
    ranked = backend_for(watering).rank_causes(expression=tried)
    found = {each.cause_variable.name.partition(".")[2]: each.effect_probability_given_region for each in ranked}
    assert found["tilt_speed"] == pytest.approx(share(watering, "spilled", "nothing", tilt_speed="slow")) == 1
    assert found["pot_moved_closer"] == pytest.approx(share(watering, "spilled", "nothing", pot_moved_closer="yes"))
    assert ranked[0].cause_variable.name == "WaterAPlant.tilt_speed"


def test_what_a_query_gives_agrees_with_the_model(watering):
    Watering = class_for(watering)
    tried = a(Watering)(tilt_speed=cause)
    tried.causes_effect(tried.spilled == "much")
    some = list(tried.evaluate(backend=backend_for(watering)))
    assert some and all(each.tilt_speed == "fast" and each.spilled == "much" for each in some)
    assert "tilt_speed" in verbalize_expression(tried).replace(" ", "_")


def test_how_often_something_is_so_can_be_told(watering):
    Watering = class_for(watering)
    tried = a(Watering)(pot_moved_closer=cause)
    tried.causes_effect(tried.spilled == "nothing")
    [always] = backend_for(watering, {"tilt_speed": {"slow": 1}}).rank_causes(expression=tried)
    assert always.effect_probability_given_region == pytest.approx(1)
    with pytest.raises(CausalError, match="follows from its mechanism"):
        backend_for(watering, {"flow": {"strong": 1}})


def test_what_does_not_act_on_what_is_asked_about_makes_no_difference():
    """With everything that acts on any outcome, lifting has too many cases to list."""
    lifting = CausalSystem().model_of("PickUpAction")
    with pytest.raises(CausalError, match="outcomes"):
        backend_for(lifting)
    tried = a(class_for(lifting))(grip_force=cause)
    tried.causes_effect(tried.lift_result == "comes away")
    [found] = backend_for(lifting, outcomes=["lift_result"]).rank_causes(expression=tried)
    best = max(share(lifting, "lift result", "comes away", grip_force=each) for each in lifting.variable("grip_force").values)
    assert found.effect_probability_given_region == pytest.approx(best)
