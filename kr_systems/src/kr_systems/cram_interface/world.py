"""
The world, its bodies and how they are connected.
"""

from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    RegionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    OmniDrive,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.fill_level_connection import (
    FillLevelConnection,
)
from semantic_digital_twin.world_description.geometry import (
    Scale,
    VolumetricBoundingBox,
)
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
    SemanticAnnotation,
    WorldEntity,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

__all__ = [
    "ActiveConnection1DOF",
    "Body",
    "Connection6DoF",
    "FillLevelConnection",
    "Inertial",
    "KinematicChain",
    "KinematicStructureEntity",
    "OmniDrive",
    "RegionSpecification",
    "Scale",
    "ScrewAxisConnection",
    "SemanticAnnotation",
    "SemanticAnnotationWithRootSpecification",
    "SpatialVariables",
    "VolumetricBoundingBox",
    "World",
    "WorldEntity",
    "synchronized_attribute_modification",
]
