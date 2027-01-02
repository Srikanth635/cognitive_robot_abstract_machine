"""
How firm a grip is depends on what the thing needs and bears.
"""

import math

import pytest

from kr_systems.knowledge_systems.causal import CausalSystem, Limits, Quantity

CARTON = Limits(needed=10.3, borne=20.0)
EGG = Limits(needed=0.7, borne=10.0)
HEAVY_AND_SLIPPERY = Limits(needed=33.0, borne=math.inf)


def lifting(*, limits, press, **numbers):
    model = CausalSystem().model_of("PickingUp")
    for quantity, number in numbers.items():
        model.tell(quantity=Quantity[quantity], number=number, source="a test")
    model.fit_scales(quantity=Quantity.FINGER_PRESS, limits=limits)
    model.tell(quantity=Quantity.FINGER_PRESS, number=press, source="a test")
    return model.what_if()


@pytest.mark.parametrize(
    ("press", "result"), [(6.0, "slips out"), (15.0, "comes away")]
)
def test_a_full_carton_slips_out_of_a_grip_that_an_egg_would_not(press, result):
    assert (
        lifting(limits=CARTON, press=press, MASS=1.05).value_of("lift result") == result
    )
    assert (
        lifting(limits=EGG, press=press, MASS=0.06).value_of("lift result")
        == "comes away"
    )


@pytest.mark.parametrize(("press", "damage"), [(8.0, "none"), (15.0, "damaged")])
def test_what_is_brittle_breaks_from_what_it_does_not_bear(press, damage):
    assert (
        lifting(limits=EGG, press=press, MASS=0.06, BRITTLENESS=1).value_of(
            "object damage"
        )
        == damage
    )


@pytest.mark.parametrize(("softness", "damage"), [(0, "none"), (1, "damaged")])
def test_what_is_soft_is_crushed_although_it_is_not_brittle(softness, damage):
    assert (
        lifting(limits=CARTON, press=30.0, MASS=1.05, SOFTNESS=softness).value_of(
            "object damage"
        )
        == damage
    )


@pytest.mark.parametrize(
    ("press", "result"), [(20.0, "slips out"), (35.0, "comes away")]
)
def test_enough_is_enough_also_for_what_is_heavy_and_slippery(press, result):
    found = lifting(limits=HEAVY_AND_SLIPPERY, press=press, MASS=2.0, FRICTION=0.3)
    assert (
        found.value_of("grip hold")
        == {"slips out": "too weak", "comes away": "enough"}[result]
    )


def test_if_it_breaks_before_it_holds_no_press_is_firm():
    model = CausalSystem().model_of("PickingUp")
    model.fit_scales(
        quantity=Quantity.FINGER_PRESS, limits=Limits(needed=10.0, borne=8.0)
    )
    scale = model.variable("grip force").scale
    assert [scale.word_for(number=each) for each in (7.0, 9.0, 11.0)] == [
        "light",
        "hard",
        "hard",
    ]


def test_a_broad_thing_let_go_from_high_ends_up_the_same_in_every_action():
    system = CausalSystem()
    alone = system.model_of("Placing").what_if(
        release_height="high", object_shape="wide base"
    )
    for name in ("Transporting", "PickingAndPlacing", "MovingAndPlacing"):
        whole = system.model_of(name).what_if(
            placing_release_height="high", placing_object_shape="wide base"
        )
        assert (
            whole.value_of("placing object ends up")
            == alone.value_of("object ends up")
            == "in place"
        )
