"""The properties of the things in a world of the semantic digital twin.  It reads the world and never changes it."""

from kr_systems.properties_oo import Affords, CanHarm, HasDisposition, IsA, Matches, in_use, predicates, use
from kr_systems.properties_oo.predicates import *  # noqa: F403

from .annotations import SeenProperties
from .asking import Properties, PropertiesInWorld
from .reading import kind_of, said_of

__all__ = [
    "Affords", "CanHarm", "HasDisposition", "IsA", "Matches", "Properties", "PropertiesInWorld", "SeenProperties", "in_use", "kind_of",
    "said_of", "use", *predicates.__all__,
]  # fmt: skip
