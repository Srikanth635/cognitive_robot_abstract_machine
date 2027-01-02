"""
What a value is said to rest on, by the reasons of the decision.
"""

from dataclasses import replace
from types import SimpleNamespace as Some

from kr_systems.coordinator import Bound, By, Said, Says
from kr_systems.coordinator.cram import PhysicsTopic, SpeedField
from kr_systems.coordinator.parts import Decision, Reading
from kr_systems.knowledge_systems.physics import (
    LandingForecast,
    Origin,
    PhysicalThing,
    Trait,
    TraitName,
)
from kr_systems.language_model_backend import Basis


def test_a_system_can_say_something_in_words_alone():
    said = Said(expert=Some(name="properties"), words="It breaks if it falls.")
    reading = Reading(said=said, about="grasp", says=Says.AGAINST)
    decision = Some(settled_by=By.EXPERT, rests_on=[reading], said_by=None)
    assert Basis.from_decision(decision=decision) is Basis.KNOWN


def test_what_was_only_carried_over_is_a_hypothesis_although_no_model_said_it():
    borne = Trait(
        trait_name=TraitName.BEARABLE_LANDING_SPEED,
        value=Trait.closed_range(lower=1.0, upper=2.0),
        origin=Origin.WORLD,
    )
    for is_carried_over, basis in (
        (False, Basis.KNOWN),
        (True, Basis.OPEN_HYPOTHESIS),
    ):
        trait = replace(borne, is_carried_over=is_carried_over)
        thing = PhysicalThing(
            thing_name="mug", sort="Mug", bearable_landing_speed=trait
        )
        bound = Bound(
            guard=None,
            topic=PhysicsTopic.LANDING,
            about=SpeedField.LOWER,
            words="",
            original=LandingForecast(thing=thing, setting=0.2),
        )
        decision = Decision(
            step=None,
            field=SpeedField.LOWER,
            settled_by=By.BOUND,
            because="",
            rests_on=[bound],
        )
        assert Basis.from_decision(decision=decision) is basis
