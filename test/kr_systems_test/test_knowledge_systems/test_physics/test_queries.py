"""
Queries, also together with CRAM's own predicates, and about things in the digital twin.
"""

import pytest
from kr_systems import NOT_KNOWN, Prepared
from krrood.entity_query_language.factories import entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from kr_systems.knowledge_systems.physics import (
    BearsPress,
    CanBeHeldSafely,
    Forecast,
    GoesWell,
    GripForecast,
    KeepsItsContents,
    LandingSpeedBorneOf,
    Origin,
    PhysicsOf,
    PhysicsSystem,
    PressBorneOf,
    PressNeededOf,
    SlidesWhenPushed,
    SpeedWithoutSpillingOf,
    StaysInGrip,
    SurvivesLanding,
    TraitName,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.knowledge_systems.physics.digital_twin import (
    BaseRadiusOf,
    KnownMassOf,
    MassByDensityOf,
    PhysicsInWorld,
    SlidingFrictionOf,
)
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    MassDensity,
    Quality,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection

from .answers import answer

WORDS = ["glass", "cracker", "hammer"]

# %% about sorts of things


@pytest.mark.parametrize(
    "predicate_type, conditions, expected",
    [
        (StaysInGrip, {"press": 8.0}, ["glass", "cracker", "hammer"]),
        (StaysInGrip, {"press": 5.0}, ["cracker"]),
        (StaysInGrip, {"press": 8.0, "acceleration": 9.0}, ["cracker"]),
        (BearsPress, {"press": 30.0}, ["glass", "hammer"]),
        (SlidesWhenPushed, {"push_height": 0.05}, WORDS),
        (SurvivesLanding, {"lowering_speed": 0.1}, WORDS),
        (SurvivesLanding, {"lowering_speed": 0.1, "drop_height": 0.1}, ["hammer"]),
        (CanBeHeldSafely, {}, ["glass", "hammer"]),
    ],
)
def test_predicates_choose_things(
    informed_physics, predicate_type, conditions, expected
):
    word = variable(str, WORDS)
    found = entity(word).where(predicate_type(thing=word, **conditions)).tolist()
    assert found == expected


def test_no_and_not_known_can_be_asked_for(informed_physics):
    word = variable(str, WORDS)
    grips = StaysInGrip(thing=word, press=0.9)
    assert entity(word).where(grips == False).tolist() == WORDS  # noqa: E712
    unsure = StaysInGrip(thing="glass", press=4.0)
    assert unsure.said is NOT_KNOWN
    assert KeepsItsContents(thing="glass", speed=0.1).said is NOT_KNOWN


def test_values_can_be_compared_and_reported(informed_physics):
    word = variable(str, WORDS)
    press = PressNeededOf(thing=word)
    rows = set_of(word, press).where(press < PressBorneOf(thing=word)).tolist()
    assert [row[word] for row in rows] == ["glass", "hammer"]
    assert LandingSpeedBorneOf(thing="glass")() == pytest.approx(0.5 / 1.5)
    assert SpeedWithoutSpillingOf(thing="glass")() is NOT_KNOWN
    assert PhysicsOf(thing="glass")().sort == "glass"


def test_nothing_is_said_of_what_nobody_knows(physics):
    assert CanBeHeldSafely(thing="glass").said is NOT_KNOWN


def test_forecasts_can_be_queried(informed_physics):
    for press in (1.0, 20.0):
        informed_physics.forecast(
            forecast_type=GripForecast, thing="glass", setting=press
        )
    forecast = variable(Forecast, informed_physics.stored)
    good = entity(forecast).where(GoesWell(forecast=forecast)).tolist()
    assert [each.setting for each in good] == [20.0]


def test_a_query_can_be_read_aloud(informed_physics):
    word = variable(str, WORDS)
    query = entity(word).where(
        StaysInGrip(thing=word, press=8.0), PressNeededOf(thing=word) < 20.0
    )
    assert "press needed" in str(verbalize_expression(query))


# %% about things in the digital twin


@pytest.fixture
def physics_in_world(small_world):
    system = PhysicsInWorld(library_path=None)
    answers = {
        "traits of MugWithLevel": answer(),
        "traits of Vase": answer(),
        "traits of steel Vase": answer(bearable_press=None),
    }
    with PhysicsSystem.in_use.only(system), system.asking(Prepared(answers=answers)):
        yield system


def test_physics_goes_with_the_predicates_of_cram(small_world, physics_in_world):
    small_world.mug.initialize_fill_level(initial_fill=0.5)
    thing = variable(HasRootBody, [small_world.mug, small_world.vase])
    query = entity(thing).where(
        SupportedBy(supported=thing.root, supporting=small_world.table.root),
        KeepsItsContents(thing=thing, speed=0.1),
        not_(SlidesWhenPushed(thing=thing, push_height=0.15)),
    )
    assert query.tolist() == [small_world.mug]


def test_what_the_world_says_counts_most(small_world, physics_in_world):
    mug = small_world.mug
    physics_in_world.observe(
        thing=mug, trait_name=TraitName.BASE_RADIUS, observed=0.01, source="test"
    )
    physics_in_world.observe(
        thing=mug, trait_name=TraitName.FRICTION_IN_HAND, observed=0.6, source="test"
    )
    known = physics_in_world.look_up(thing=mug)
    assert known.base_radius.origin is Origin.WORLD
    assert known.base_radius.value.lower == pytest.approx(0.035)
    assert known.friction_in_hand.origin is Origin.OBSERVED
    assert known.friction_in_hand.value.is_singleton()
    assert known.inner_radius.origin is Origin.ESTIMATED


def test_a_noted_material_makes_it_another_sort(small_world, physics_in_world):
    small_world.note(thing=small_world.vase, material="steel")
    assert physics_in_world.look_up(thing=small_world.vase).sort == "steel Vase"
    assert BearsPress(thing=small_world.vase, press=500.0).said is True


def test_words_can_still_be_asked_about(physics_in_world):
    assert physics_in_world.look_up(thing="Vase").sort == "Vase"


# %% what is read from the digital twin


def test_the_base_is_measured_from_the_middle_to_the_nearest_edge(small_world):
    assert BaseRadiusOf(thing=small_world.vase)() == pytest.approx(0.04)
    assert BaseRadiusOf(thing=small_world.fallen_vase)() is NOT_KNOWN


def test_the_mass_that_every_body_has_counts_as_not_said(small_world):
    vase = small_world.vase
    assert KnownMassOf(thing=vase)() is NOT_KNOWN
    with small_world.world.modify_world():
        vase.root.inertial = Inertial(mass=0.7)
    assert KnownMassOf(thing=vase)() == pytest.approx(0.7)


def test_the_density_tells_the_mass(small_world):
    vase = small_world.vase
    assert MassByDensityOf(thing=vase)() is NOT_KNOWN
    vase.mass_density = MassDensity(
        value=Quality.closed_range(lower=1000.0, upper=1000.0)
    )
    assert KnownMassOf(thing=vase)() is NOT_KNOWN
    masses = MassByDensityOf(thing=vase)()
    assert masses.lower == pytest.approx(1.6) and masses.upper == pytest.approx(1.6)


def test_a_hollow_shape_may_be_as_heavy_as_a_full_one(small_world, physics_in_world):
    """
    The density of a full carton counts for its walls and also for what is inside.
    """
    size, wall = 0.1, 0.01
    vase = small_world.vase
    vase.root.collision = ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=side * (size - wall) / 2, reference_frame=vase.root
                ),
                scale=Scale(x=wall, y=size, z=size),
            )
            for side in (-1, 1)
        ]
    )
    vase.mass_density = MassDensity(
        value=Quality.closed_range(lower=1000.0, upper=1000.0)
    )
    mass = physics_in_world.look_up(thing=vase).mass
    assert mass.value.lower == pytest.approx(0.2)
    assert mass.value.upper == pytest.approx(1.0)


def test_what_was_weighed_counts_more_than_the_density(small_world, physics_in_world):
    vase = small_world.vase
    vase.mass_density = MassDensity(
        value=Quality.closed_range(lower=1000.0, upper=1000.0)
    )
    physics_in_world.observe(
        thing=vase, trait_name=TraitName.MEASURED_MASS, observed=0.9, source="a scale"
    )
    mass = physics_in_world.look_up(thing=vase).mass
    assert (mass.value.lower, mass.value.upper) == (0.9, 0.9)


def test_friction_is_known_if_a_shape_states_it(small_world):
    vase = small_world.vase
    assert SlidingFrictionOf(thing=vase)() is NOT_KNOWN
    surface = ContactParameters.create_for_surface(sliding_friction=0.2)
    surface.apply_to(bodies=[vase.root])
    assert SlidingFrictionOf(thing=vase)() == 0.2
