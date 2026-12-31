"""
The systems behind the experts look up what the others know of sizes and weights.
"""

from kr_systems import coordinator_sdt
from kr_systems.coordinator_oo import Coordinator
from kr_systems.coordinator_sdt import PhysicsGuard
from kr_systems.knowledge_core import BasicFact, IsDisputed, SettledFact
from krrood.entity_query_language.factories import entity, variable

from . import small_scene


def test_the_mass_of_a_mug_is_the_same_for_all_and_can_be_asked_for():
    scene = small_scene.make()
    guard = PhysicsGuard.keeping_in()
    alone = guard.system.look_up(thing="Mug").empty_mass
    coordinator = Coordinator(
        experts=coordinator_sdt.all_five(scene.world, "kitchen"), guards=[guard]
    )
    fact = variable(SettledFact, coordinator.basic_facts.settled)
    mugs = entity(fact).where(
        fact.kind == "Mug", fact.fact == BasicFact.EMPTY_MASS, IsDisputed(fact=fact) == False  # noqa: E712
    )
    (mass,) = mugs.tolist()
    now = guard.system.look_up(thing="Mug").empty_mass
    assert alone.said_by is not None and now.said_by is None
    assert (now.value.lower, now.value.upper) == (mass.value.low, mass.value.high)
    assert len({each.told_by for each in mass.claims}) > 1
