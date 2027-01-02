"""
How firm a grip is, and how fast a movement, depends on what the thing needs and bears.
"""

import json
import math
from pathlib import Path

import pytest

from kr_systems.knowledge_systems import causal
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


# %% how fast a thing may be carried


def carrying(*, borne, speed, is_open=1):
    model = CausalSystem().model_of("Carrying")
    model.fit_scales(quantity=Quantity.CARRYING_SPEED, limits=Limits(borne=borne))
    model.tell(quantity=Quantity.LOOSE_CONTENTS, number=is_open, source="a test")
    model.tell(quantity=Quantity.CARRYING_SPEED, number=speed, source="a test")
    return model.what_if().value_of("contents spilled")


@pytest.mark.parametrize(("speed", "spilled"), [(0.05, "no"), (0.2, "yes"), (0.4, "yes")])
def test_an_open_mug_spills_from_the_speed_that_it_does_not_bear(speed, spilled):
    assert carrying(borne=0.09, speed=speed) == spilled
    assert carrying(borne=0.09, speed=speed, is_open=0) == "no"


def test_what_bears_any_speed_is_still_carried_fast_from_the_same_speed_on():
    model = CausalSystem().model_of("Carrying")
    before = model.variable("move speed").scale
    model.fit_scales(quantity=Quantity.CARRYING_SPEED, limits=Limits(borne=math.inf))
    assert model.variable("move speed").scale.starts == before.starts


def test_a_brimful_mug_spills_however_slowly_it_is_carried():
    assert carrying(borne=0.0, speed=0.01) == "yes"


def test_what_breaks_and_what_slips_is_called_the_same_in_every_action():
    scales = json.loads((Path(causal.__file__).parent / "scales.json").read_text())["scales"]
    names = {
        quantity: {
            (name, *scale["from"])
            for action in scales.values()
            for name, scale in action["answer"].items()
            if scale["quantity"] == quantity
        }
        for quantity in ("brittleness", "friction")
    }
    assert all(len(each) == 1 for each in names.values()), names
