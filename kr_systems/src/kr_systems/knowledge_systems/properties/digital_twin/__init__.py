"""The properties of the things in a world of the semantic digital twin.  It reads the world and never changes it."""

from kr_systems.knowledge_systems.properties import Affords, CanHarm, HasDisposition, IsA, Matches, in_use, predicates, use
from kr_systems.knowledge_systems.properties.predicates import *  # noqa: F403

from kr_systems.knowledge_systems.properties.digital_twin.annotations import SeenProperties
from kr_systems.knowledge_systems.properties.digital_twin.asking import Properties, PropertiesInWorld
from kr_systems.knowledge_systems.properties.digital_twin.reading import kind_of, said_of

__all__ = [
    "Affords", "CanHarm", "HasDisposition", "IsA", "Matches", "Properties", "PropertiesInWorld", "SeenProperties", "in_use", "kind_of",
    "said_of", "use", *predicates.__all__,
]  # fmt: skip
