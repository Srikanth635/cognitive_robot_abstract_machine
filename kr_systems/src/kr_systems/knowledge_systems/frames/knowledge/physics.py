"""
What materials are like, for the checks of what somebody says, and for nothing else.  That a steel mug of 20 grams or a glass lid that does
not break is a mistake can only be told by whoever knows how heavy steel is and that glass is brittle.

It is no knowledge of the frames: no frame has it, no query finds it, and no model is told of it.  A frame only says what a thing is usually
made of.  The numbers are hand-written estimates.
"""

from __future__ import annotations

from kr_systems.knowledge_systems.frames.frame_classes.materials import Material
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

PHYSICS: dict[str, dict[str, tuple[Value, float]]] = {
    "ceramic": {
        "density": (2.4, 0.8),
        "hard": (True, 0.95),
        "brittle": (True, 0.7),
        "transparent": (False, 0.95),
        "soaks_up_water": (False, 0.8),
        "conducts_heat": (False, 0.7),
        "burns": (False, 1.0),
    },  # fmt: skip
    "glass": {
        "density": (2.5, 0.9),
        "hard": (True, 0.95),
        "brittle": (True, 0.85),
        "transparent": (True, 0.9),
        "soaks_up_water": (False, 1.0),
        "conducts_heat": (False, 0.7),
        "burns": (False, 1.0),
    },  # fmt: skip
    "plastic": {
        "density": (1.0, 0.8),
        "hard": (True, 0.6),
        "brittle": (False, 0.95),
        "transparent": (False, 0.6),
        "soaks_up_water": (False, 0.95),
        "conducts_heat": (False, 0.9),
        "burns": (True, 0.7),
    },  # fmt: skip
    "steel": {
        "density": (7.8, 0.95),
        "hard": (True, 1.0),
        "brittle": (False, 0.99),
        "transparent": (False, 1.0),
        "soaks_up_water": (False, 1.0),
        "conducts_heat": (True, 1.0),
        "burns": (False, 1.0),
    },  # fmt: skip
    "aluminium": {
        "density": (2.7, 0.95),
        "hard": (True, 0.7),
        "brittle": (False, 0.98),
        "transparent": (False, 1.0),
        "soaks_up_water": (False, 1.0),
        "conducts_heat": (True, 1.0),
        "burns": (False, 0.95),
    },  # fmt: skip
    "wood": {
        "density": (0.65, 0.7),
        "hard": (True, 0.9),
        "brittle": (False, 0.97),
        "transparent": (False, 1.0),
        "soaks_up_water": (True, 0.6),
        "conducts_heat": (False, 0.95),
        "burns": (True, 1.0),
    },  # fmt: skip
    "cardboard": {
        "density": (0.7, 0.7),
        "hard": (False, 0.8),
        "brittle": (False, 0.97),
        "transparent": (False, 1.0),
        "soaks_up_water": (True, 0.7),
        "conducts_heat": (False, 0.95),
        "burns": (True, 1.0),
    },  # fmt: skip
    "paper": {
        "density": (0.8, 0.7),
        "hard": (False, 0.95),
        "brittle": (False, 0.97),
        "transparent": (False, 0.9),
        "soaks_up_water": (True, 0.9),
        "conducts_heat": (False, 0.9),
        "burns": (True, 1.0),
    },  # fmt: skip
    "wicker": {
        "density": (0.4, 0.5),
        "hard": (False, 0.6),
        "brittle": (False, 0.97),
        "transparent": (False, 0.9),
        "soaks_up_water": (True, 0.6),
        "conducts_heat": (False, 0.95),
        "burns": (True, 0.95),
    },  # fmt: skip
    "fabric": {
        "density": (0.3, 0.5),
        "hard": (False, 1.0),
        "brittle": (False, 0.97),
        "transparent": (False, 0.9),
        "soaks_up_water": (True, 0.9),
        "conducts_heat": (False, 0.9),
        "burns": (True, 0.8),
    },  # fmt: skip
    "foam": {
        "density": (0.04, 0.6),
        "hard": (False, 1.0),
        "brittle": (False, 0.97),
        "transparent": (False, 0.95),
        "soaks_up_water": (True, 0.9),
        "conducts_heat": (False, 0.95),
        "burns": (True, 0.8),
    },  # fmt: skip
}
"""By the word for the material: each property with its value, and how sure that is.  The density is in kg per litre."""


def physics_of(material: type[Material]) -> dict[str, tuple[Value, float]]:
    """What is known of a material, or else of the closest more general one: stainless steel is as heavy as steel."""
    words = (kind.word() for kind in material.lineage() if issubclass(kind, Material))
    return next((PHYSICS[word] for word in words if word in PHYSICS), {})
