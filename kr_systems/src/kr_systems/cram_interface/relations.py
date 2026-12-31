"""
The digital twin's own predicates about where things are.
"""

from semantic_digital_twin.reasoning import predicates
from semantic_digital_twin.reasoning.predicates import (
    Above,
    Behind,
    InContactWith,
    InFrontOf,
    InsideRegion,
    LeftOf,
    RightOf,
    SupportedBy,
    ViewDependentSpatialRelation,
)

__all__ = [
    "Above",
    "Behind",
    "InContactWith",
    "InFrontOf",
    "InsideRegion",
    "LeftOf",
    "RightOf",
    "SupportedBy",
    "ViewDependentSpatialRelation",
    "predicates",
]
