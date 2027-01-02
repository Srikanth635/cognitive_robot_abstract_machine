"""
What the physics system works out for an action of Coraplex.

No model is asked.
"""

import dataclasses

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
pytest.importorskip("kr_systems.knowledge_systems.physics.digital_twin")
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from coraplex.robot_plans.actions.core.placing import PlaceAction  # noqa: E402
from .. import trial_kitchen  # noqa: E402
from kr_systems.knowledge_systems.causal import Quantity  # noqa: E402
from kr_systems.knowledge_systems.physics.things import TraitName  # noqa: E402
from kr_systems.knowledge_systems.physics.digital_twin import PhysicsInWorld  # noqa: E402

from kr_systems.coordinator import By, Coordinator, Measured  # noqa: E402
from kr_systems.coordinator.cram import (  # noqa: E402
    CausesExpert,
    NumberName,
    OneAction,
    PhysicsGuard,
    PhysicsTopic,
    PuttingAway,
    SettingName,
    SpeedField,
    WayName,
    simulation_without_forces,
)
from kr_systems.coordinator.cram.action.measuring import (  # noqa: E402
    simulation_with_forces,
)


@pytest.fixture(scope="module")
def kitchen():
    return trial_kitchen.make("milk", "mug", "full_mug", "plate")


@pytest.fixture
def guard():
    return PhysicsGuard(switched_on=frozenset(PhysicsTopic))


@pytest.fixture
def one(kitchen, guard):
    """
    :return: Makes an action, and decides it with nobody but the guard.
    """

    def made(action, about, around=(), beside_the_places=()):
        coordinator = Coordinator(experts=[], guards=[guard])
        common = {
            "coordinator": coordinator,
            "context": kitchen.context,
            "arm": kitchen.arm,
            "intention": "Do it",
            "around": [kitchen.made[each] for each in around],
            "beside_the_places": [kitchen.made[each] for each in beside_the_places],
        }
        if action is PlaceAction:
            found = PuttingAway(graspable=kitchen.made[about], **common)
        else:
            thing = {"grasp_candidate": kitchen.made[about]}
            found = OneAction(action=action, things=thing, **common)
        found.step.ground()
        found.step.settle()
        return found

    return made


def seen(guard, kitchen, about, **traits):
    """
    Tells the physics system what was measured on a thing.
    """
    for name, observed in traits.items():
        guard.system.observe(
            thing=kitchen.made[about],
            trait_name=TraitName(name),
            observed=observed,
            source="a scale",
        )


@pytest.mark.parametrize("name", [*SpeedField])
def test_the_speeds_are_fields_of_coraplex(name):
    fields = {
        each.name
        for action in (PickUpAction, PlaceAction)
        for each in dataclasses.fields(action)
    }
    assert name in fields


# %% how hard it lands


def test_what_bears_little_is_lowered_slowly_and_let_go_only_on_contact(
    one, guard, kitchen
):
    seen(guard, kitchen, "mug", bearable_landing_speed=0.3)
    put = one(PlaceAction, "mug")
    decided = put.step.decisions
    assert put.numbers_decided[SpeedField.LOWER] == pytest.approx(0.2)
    assert put.adds(way=WayName.LET_GO_ONLY_ON_CONTACT)
    assert "2 mm" in decided[WayName.LET_GO_ONLY_ON_CONTACT].because


def test_what_bears_much_is_put_down_as_usual(one, guard, kitchen):
    seen(guard, kitchen, "mug", bearable_landing_speed=2.0)
    put = one(PlaceAction, "mug")
    assert SpeedField.LOWER not in put.numbers_decided
    assert not put.adds(way=WayName.LET_GO_ONLY_ON_CONTACT)


def test_with_everything_switched_off_nothing_changes(one, guard, kitchen):
    guard.switched_on = frozenset()
    seen(guard, kitchen, "mug", bearable_landing_speed=0.3)
    put = one(PlaceAction, "mug", around=["milk"])
    assert {each.settled_by for each in put.step.decisions.values()} <= {
        By.USUAL,
        By.WORLD,
        By.NOBODY,
    }
    assert put.step.decisions[SpeedField.LOWER].beside[0].most == pytest.approx(0.2)


# %% what would tip


def test_a_distance_is_kept_to_what_would_tip(one, guard, kitchen):
    seen(guard, kitchen, "milk", base_radius=0.03, friction_on_surface=0.5)
    pick = one(PickUpAction, "mug", around=["milk"])
    assert pick.adds(way=WayName.KEEP_AWAY_FROM_OTHERS)
    (bound,) = pick.step.decisions[WayName.KEEP_AWAY_FROM_OTHERS].beside
    assert "tips over" in bound.words
    distance = pick.step.decisions[NumberName.DISTANCE_TO_KEEP]
    assert distance.beside[0].least == distance.number


def test_what_stands_beside_the_places_that_come_into_question_counts_too(
    one, guard, kitchen
):
    seen(guard, kitchen, "milk", base_radius=0.03, friction_on_surface=0.5)
    put = one(PlaceAction, "mug", beside_the_places=["milk"])
    assert put.adds(way=WayName.KEEP_AWAY_FROM_OTHERS)


def test_what_slides_aside_asks_for_nothing(one, guard, kitchen):
    seen(guard, kitchen, "plate", friction_on_surface=0.3)
    pick = one(PickUpAction, "mug", around=["plate"])
    assert not pick.adds(way=WayName.KEEP_AWAY_FROM_OTHERS)
    (bound,) = pick.step.decisions[WayName.KEEP_AWAY_FROM_OTHERS].beside
    assert "slides aside" in bound.words


def test_what_may_tip_or_not_is_worth_measuring(one, guard, kitchen):
    pick = one(PickUpAction, "milk", around=["mug"])
    (bound,) = pick.step.decisions[WayName.KEEP_AWAY_FROM_OTHERS].beside
    assert "may tip over" in bound.words and not bound.counts
    assert bound.worth_measuring[0] == TraitName.FRICTION_ON_SURFACE


# %% what is in it


@pytest.fixture
def fill(kitchen):
    """
    :return: Fills the mug, which is empty again afterwards.
    """
    level = kitchen.made["mug"].fill_connection

    def filled(share):
        level.fill_level = share

    yield filled
    level.fill_level = 0.0


def test_a_full_mug_is_lifted_and_carried_slowly(one, guard, kitchen, fill):
    fill(0.8)
    seen(guard, kitchen, "mug", inner_radius=0.04, inner_height=0.1)
    lift = one(PickUpAction, "mug").numbers_decided[SpeedField.LIFT]
    carry = one(PlaceAction, "mug").numbers_decided[SpeedField.CARRY]
    assert lift == carry and guard.slowest <= carry < 0.2


@pytest.mark.parametrize(
    "filled, speed, spills",
    [(0.8, 0.4, "yes"), (0.8, 0.02, "no"), (1.0, 0.02, "yes"), (0.0, 0.4, "no")],
)
def test_the_causes_expect_a_spill_from_the_speed_that_the_physics_says(
    one, guard, kitchen, fill, filled, speed, spills
):
    fill(filled)
    seen(guard, kitchen, "mug", inner_radius=0.04, inner_height=0.1)
    step = one(PlaceAction, "mug").step
    causes = CausesExpert()
    carrying = causes.system.model_of("Carrying", object=kitchen.made["mug"])
    causes.tell_limits(model=carrying, step=step)
    carrying.tell(quantity=Quantity.CARRYING_SPEED, number=speed, source="a test")
    assert carrying.what_if().value_of("contents spilled") == spills


def test_a_brimful_mug_is_carried_at_the_lowest_speed_with_a_warning(
    one, guard, kitchen, fill
):
    fill(1.0)
    seen(guard, kitchen, "mug", inner_radius=0.04, inner_height=0.1)
    decision = one(PlaceAction, "mug").step.decisions[SpeedField.CARRY]
    assert decision.number == guard.slowest
    assert "too slow" in decision.rests_on[0].warning


def test_a_mug_that_is_filled_after_deciding_is_lifted_slowly(
    one, guard, kitchen, fill
):
    seen(guard, kitchen, "mug", inner_radius=0.04, inner_height=0.1)
    pick = one(PickUpAction, "mug")
    assert SpeedField.LIFT not in pick.numbers_decided
    fill(0.8)
    pick.step.recheck()
    anew = one(PickUpAction, "mug").numbers_decided[SpeedField.LIFT]
    assert pick.numbers_decided[SpeedField.LIFT] == pytest.approx(anew)


def test_an_empty_mug_can_go_at_any_speed(one, guard, kitchen):
    seen(guard, kitchen, "mug", inner_radius=0.04, inner_height=0.1)
    assert SpeedField.CARRY not in one(PlaceAction, "mug").numbers_decided


def test_nothing_is_said_of_a_carton_that_may_be_shut(one, guard, kitchen):
    seen(guard, kitchen, "milk", fill_level=0.9, inner_radius=0.04, inner_height=0.2)
    decision = one(PlaceAction, "milk").step.decisions[SpeedField.CARRY]
    assert decision.beside == []


def test_what_nobody_knows_is_worth_measuring(one, guard, fill):
    fill(0.8)
    guard.system = PhysicsInWorld(library_path=None)
    decision = one(PlaceAction, "mug").step.decisions[SpeedField.CARRY]
    (bound,) = decision.beside
    assert decision.settled_by is By.USUAL and not bound.counts
    assert bound.worth_measuring == ("inner_radius", "inner_height")


# %% how firmly it is held


def press_of(one, about="mug"):
    return one(PickUpAction, about).step.settings.get(SettingName.PRESS)


def test_it_is_held_as_firmly_as_it_needs(one, guard, kitchen):
    seen(guard, kitchen, "mug", measured_mass=0.4, friction_in_hand=0.6)
    seen(guard, kitchen, "mug", bearable_press=50.0)
    press = press_of(one)
    needed = 1.5 * 0.4 * 9.80665 / (2 * 0.6)
    of_the_finger = guard._weight_of_a_finger(arm=kitchen.arm)
    assert of_the_finger > 0
    assert press.number == pytest.approx(needed + of_the_finger)
    assert press.settled_by is By.BOUND


def test_between_slipping_and_breaking_it_takes_the_middle_and_warns(
    one, guard, kitchen
):
    seen(guard, kitchen, "mug", measured_mass=0.4, friction_in_hand=0.6)
    needed = press_of(one).number
    seen(guard, kitchen, "mug", bearable_press=0.8 * needed)
    press = press_of(one)
    assert 0.8 * needed < press.number < needed
    assert press.settled_by is By.NOBODY and "surely bears only" in press.because


def test_what_breaks_before_it_is_held_is_not_picked_up(one, guard, kitchen):
    seen(guard, kitchen, "mug", measured_mass=2.0, friction_in_hand=0.4)
    seen(guard, kitchen, "mug", bearable_press=2.0)
    pick = one(PickUpAction, "mug")
    assert not pick.step.settings[SettingName.PRESS].is_made
    assert not pick.step.is_ready


def test_no_press_is_made_up_for_what_nobody_knows(one, guard):
    guard.system = PhysicsInWorld(library_path=None)
    pick = one(PickUpAction, "mug")
    assert SettingName.PRESS not in pick.step.settings and pick.step.is_ready
    (bound,) = [each for each in pick.step.bounds if each.about == SettingName.PRESS]
    assert bound.worth_measuring == ("friction_in_hand", "mass")


def test_putting_down_asks_for_no_press(one):
    assert SettingName.PRESS not in one(PlaceAction, "mug").step.settings


# %% what it learns from a run


def weighed(mass):
    """
    :return: What is measured when the mug is carried.
    """
    return Measured(
        thing="mug",
        property_name=TraitName.MEASURED_MASS,
        value=mass,
        how="by what the hand had to push up to carry it",
    )


def test_what_the_hand_carried_says_how_firmly_to_hold_it_next_time(one, guard, kitchen):
    seen(guard, kitchen, "mug", friction_in_hand=0.6, bearable_press=50.0)
    pick = one(PickUpAction, "mug")
    pick.step.finish(
        done=True, source=simulation_with_forces(), measured=[weighed(0.9)]
    )
    mass = guard.system.look_up(thing=kitchen.made["mug"]).mass
    assert (mass.value.lower, mass.value.upper) == (0.9, 0.9)
    assert mass.evidence[0].source == simulation_with_forces().name
    assert mass.evidence[0].is_simulation
    needed = 1.5 * 0.9 * 9.80665 / (2 * 0.6)
    of_the_finger = guard._weight_of_a_finger(arm=kitchen.arm)
    assert press_of(one).number == pytest.approx(needed + of_the_finger)
    (lesson,) = pick.coordinator.lessons
    assert lesson.system == guard.name and lesson.is_learned


def test_nothing_is_learned_where_nothing_was_measured(one):
    pick = one(PickUpAction, "mug")
    pick.step.finish(done=True, source=simulation_without_forces())
    assert pick.coordinator.lessons == []


# %% if it breaks


@pytest.fixture
def breaks(guard, monkeypatch):
    """
    Has the physics system break at every question.
    """

    def broken(**_):
        raise RuntimeError("the file is gone")

    monkeypatch.setattr(guard.system, "forecast", broken)


@pytest.mark.parametrize(
    ("action", "careful"),
    [
        (PickUpAction, {SpeedField.LIFT: 0.05}),
        (PlaceAction, {SpeedField.CARRY: 0.05, SpeedField.LOWER: 0.02}),
    ],
)
def test_if_it_breaks_everything_that_it_bounds_is_careful(
    one, kitchen, breaks, action, careful
):
    found = one(action, "mug", around=["milk"])
    decided = found.step.decisions
    assert {name: decided[name].number for name in careful} == careful
    assert found.adds(way=WayName.KEEP_AWAY_FROM_OTHERS)
    assert not any(decided[name].is_risk_known for name in careful)
    assert (SettingName.PRESS in found.step.unsure_of) == (action is PickUpAction)
    assert not found.step.holds_still_because
