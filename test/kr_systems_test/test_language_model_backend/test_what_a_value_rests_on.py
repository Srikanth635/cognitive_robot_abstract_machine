"""
What a value is said to rest on, by the reasons of the decision.
"""

from types import SimpleNamespace as Some

from kr_systems.coordinator_oo import By, Said, Says
from kr_systems.coordinator_oo.parts import Reading
from kr_systems.language_model_backend import Basis


def test_a_system_can_say_something_in_words_alone():
    said = Said(expert=Some(name="properties"), words="It breaks if it falls.")
    reading = Reading(said=said, about="grasp", says=Says.AGAINST)
    decision = Some(settled_by=By.EXPERT, rests_on=[reading], said_by=None)
    assert Basis.from_decision(decision=decision) is Basis.KNOWN
