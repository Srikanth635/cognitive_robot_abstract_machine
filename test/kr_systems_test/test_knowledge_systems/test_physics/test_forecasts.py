"""
The laws, held against numbers that are worked out by hand.
"""

import math

import pytest
from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, NotKnown
from kr_systems.knowledge_systems.physics import (
    CanBeHeldSafely,
    CrushForecast,
    GripForecast,
    LandingForecast,
    NotPositive,
    Origin,
    PhysicalThing,
    PhysicsSystem,
    PushForecast,
    SpillForecast,
    Trait,
    TraitName,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import Quality


def thing_with(**spans) -> PhysicalThing:
    """
    :param spans: By the name of a trait its lower and upper end, or "not known".
    """
    traits = {
        name: (
            span
            if isinstance(span, NotKnown)
            else Trait(
                trait_name=TraitName(name),
                value=Quality.closed_range(lower=span[0], upper=span[1]),
                origin=Origin.ESTIMATED,
                said_by="somebody",
            )
        )
        for name, span in spans.items()
    }
    return PhysicalThing(thing_name="thing", sort="thing", **traits)


# %% the grip


def test_the_grip_needs_half_the_weight_over_the_friction():
    thing = thing_with(friction_in_hand=(0.5, 0.5), measured_mass=(1.0, 1.0))
    grip = GripForecast(thing=thing, setting=1.0)
    needed = grip.careful_setting(wanted_margin=1.0)
    assert needed == pytest.approx(9.80665)
    enough = GripForecast(thing=thing, setting=needed * 1.01)
    too_little = GripForecast(thing=thing, setting=needed * 0.99)
    assert enough.goes_well is True and too_little.goes_well is False


def test_lifting_fast_and_a_push_from_the_side_need_more_press():
    thing = thing_with(friction_in_hand=(0.5, 0.5), measured_mass=(1.0, 1.0))
    still = GripForecast(thing=thing, setting=10.0)
    lifted = GripForecast(thing=thing, setting=10.0, acceleration=9.80665)
    pushed = GripForecast(thing=thing, setting=10.0, sideways_force=9.80665)
    assert still.margin.lower / lifted.margin.lower == pytest.approx(2)
    assert still.margin.lower / pushed.margin.lower == pytest.approx(math.sqrt(2))


def test_it_is_only_said_what_holds_in_every_case():
    thing = thing_with(friction_in_hand=(0.4, 0.8), measured_mass=(1.0, 1.0))
    outcomes = [
        GripForecast(thing=thing, setting=press).goes_well for press in (5, 9, 13)
    ]
    assert outcomes == [False, NOT_KNOWN, True]


def test_the_least_certain_trait_comes_first():
    thing = thing_with(friction_in_hand=(0.4, 0.8), measured_mass=(0.1, 1.0))
    grip = GripForecast(thing=thing, setting=5.0)
    assert [each.trait_name for each in grip.uncertain_traits] == [
        TraitName.MEASURED_MASS,
        TraitName.FRICTION_IN_HAND,
    ]
    assert grip.said_by == "somebody" and grip.is_hypothesis


def test_a_trait_from_zero_on_is_the_least_certain():
    thing = thing_with(
        inner_radius=(0.03, 0.04), inner_height=(0.1, 0.1), fill_level=(0.0, 0.1)
    )
    spill = SpillForecast(thing=thing, setting=0.1)
    assert spill.uncertain_traits[0].trait_name is TraitName.FILL_LEVEL


# %% how heavy it is


@pytest.mark.parametrize(
    "known, lower, upper",
    [
        ({}, 0.2, 0.6),
        ({"fill_level": (0.5, 0.5)}, 0.3, 0.45),
        ({"measured_mass": (0.35, 0.35)}, 0.35, 0.35),
    ],
)
def test_the_mass_follows_from_what_is_known(known, lower, upper):
    thing = thing_with(empty_mass=(0.2, 0.3), full_mass=(0.4, 0.6), **known)
    assert thing.mass.value.lower == pytest.approx(lower)
    assert thing.mass.value.upper == pytest.approx(upper)


def test_without_any_trait_nothing_is_known():
    grip = GripForecast(thing=thing_with(), setting=5.0)
    assert grip.goes_well is NOT_KNOWN
    assert grip.careful_setting(wanted_margin=1.5) is NOT_KNOWN
    assert grip.said_by is None and grip.uncertain_traits == []
    assert grip.compare(went_well=True, source="test") is None
    assert "not known" in str(grip)


# %% press, push and landing


def test_a_press_is_borne_up_to_the_least_that_it_bears():
    thing = thing_with(bearable_press=(20.0, 40.0))
    crush = CrushForecast(thing=thing, setting=10.0)
    assert crush.goes_well is True
    assert crush.careful_setting(wanted_margin=1.0) == pytest.approx(20)
    assert CrushForecast(thing=thing, setting=30.0).goes_well is NOT_KNOWN
    assert CrushForecast(thing=thing, setting=50.0).goes_well is False


def test_what_nothing_harms_bears_any_press():
    thing = thing_with(bearable_press=(math.inf, math.inf))
    assert CrushForecast(thing=thing, setting=1000.0).goes_well is True


def test_it_tips_when_it_is_pushed_high_up():
    thing = thing_with(base_radius=(0.04, 0.04), friction_on_surface=(0.4, 0.4))
    assert PushForecast(thing=thing, setting=0.09).goes_well is True
    assert PushForecast(thing=thing, setting=0.11).goes_well is False


def test_the_speed_at_landing_comes_from_speed_and_fall():
    fall = LandingForecast.speed_at_landing(lowering_speed=0.0, drop_height=0.05)
    assert fall == pytest.approx(math.sqrt(2 * 9.80665 * 0.05))
    placed = LandingForecast.speed_at_landing(lowering_speed=0.1, drop_height=0.0)
    assert placed == pytest.approx(0.1)
    both = LandingForecast.speed_at_landing(lowering_speed=0.1, drop_height=0.05)
    assert both == pytest.approx(math.hypot(fall, placed))


def test_a_landing_is_borne_up_to_the_least_that_it_bears():
    thing = thing_with(bearable_landing_speed=(0.6, 0.9))
    assert LandingForecast(thing=thing, setting=0.5).goes_well is True
    assert LandingForecast(thing=thing, setting=1.0).goes_well is False


# %% liquid


def vessel(fill_level) -> PhysicalThing:
    return thing_with(
        inner_radius=(0.035, 0.035), inner_height=(0.1, 0.1), fill_level=fill_level
    )


def test_the_rise_of_the_liquid_is_worked_out_by_the_first_wave():
    spill = SpillForecast(thing=vessel((0.5, 0.5)), setting=0.4)
    shape = 1.8412
    frequency = math.sqrt(shape * 9.80665 / 0.035 * math.tanh(shape * 0.05 / 0.035))
    assert spill.margin.lower == pytest.approx(
        0.05 / (0.035 * frequency * 0.4 / 9.80665), rel=1e-4
    )


def test_it_never_says_that_something_spills():
    spill = SpillForecast(thing=vessel((0.9, 0.9)), setting=2.0)
    assert spill.margin.upper < 1 and spill.goes_well is NOT_KNOWN


def test_nothing_spills_from_an_empty_vessel_and_a_full_one_may_not_move():
    empty = SpillForecast(thing=vessel((0.0, 0.0)), setting=5.0)
    full = SpillForecast(thing=vessel((1.0, 1.0)), setting=5.0)
    assert empty.goes_well is True
    assert full.careful_setting(wanted_margin=1.5) == 0


def test_the_question_does_not_apply_to_what_is_no_vessel():
    knife = thing_with(inner_radius=DOES_NOT_APPLY, inner_height=DOES_NOT_APPLY)
    assert SpillForecast(thing=knife, setting=1.0).goes_well is DOES_NOT_APPLY


# %% what cannot be asked, and evidence


@pytest.mark.parametrize("setting", [0.0, -1.0])
def test_a_setting_has_to_be_positive(setting):
    with pytest.raises(NotPositive, match="press"):
        GripForecast(thing=thing_with(), setting=setting)


def test_a_wanted_margin_has_to_be_positive():
    with pytest.raises(NotPositive, match="margin"):
        GripForecast(thing=thing_with(), setting=1.0).careful_setting(wanted_margin=0)


def test_what_happened_is_evidence_for_or_against_it():
    thing = thing_with(friction_in_hand=(0.5, 0.5), measured_mass=(1.0, 1.0))
    grip = GripForecast(thing=thing, setting=20.0)
    assert grip.compare(went_well=True, source="robot").agrees
    assert not grip.compare(went_well=False, source="robot").agrees
    assert len(grip.evidence) == 2 and "margin" in str(grip)


def test_the_best_case_asks_for_less_and_bears_more():
    thing = thing_with(
        friction_in_hand=(0.4, 0.8), measured_mass=(0.5, 1.0), bearable_press=(20, 40)
    )
    grip = GripForecast(thing=thing, setting=1.0)
    crush = CrushForecast(thing=thing, setting=1.0)
    least = grip.favourable_setting(wanted_margin=1.0)
    assert least == pytest.approx(grip.careful_setting(wanted_margin=1.0) / 4)
    assert crush.favourable_setting(wanted_margin=1.0) == pytest.approx(40)


# %% whether there is a safe press


@pytest.mark.parametrize(
    "bearable, expected",
    [((200.0, 300.0), True), ((20.0, 30.0), NOT_KNOWN), ((1.0, 2.0), False)],
)
def test_no_press_is_safe_only_if_none_is_in_the_best_case(bearable, expected):
    """
    It takes 3.7 to 37 newtons to hold it with the usual margin.
    """
    held = thing_with(
        friction_in_hand=(0.1, 1.0), measured_mass=(0.5, 0.5), bearable_press=bearable
    )
    with PhysicsSystem.in_use.only(PhysicsSystem()):
        assert CanBeHeldSafely(thing=held).said is expected
