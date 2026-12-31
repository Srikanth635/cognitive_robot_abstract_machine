"""
The tests beside the other backends of KRROOD read the tables of Coraplex.
"""

from __future__ import annotations

# %% ORM interfaces
from cognitive_robot_abstract_machine.orm_interfaces import (
    ObjectRelationalMappingPackage,
)

from ...orm_interface_build import regenerate_orm_interfaces

regenerate_orm_interfaces(ObjectRelationalMappingPackage.CORAPLEX)
