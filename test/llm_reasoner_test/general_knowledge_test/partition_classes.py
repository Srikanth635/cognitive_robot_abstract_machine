"""
The ontology classes of the open value partitions the profile tests look up in the
ontology files.
"""

from __future__ import annotations

from enum import StrEnum


# %% the partitions
class PartitionClass(StrEnum):
    """
    The ontology classes whose individuals a profile declares, each by its IRI.
    """

    PARAMETER_DEFINITION = (
        "http://aicor.knowledge/ontologies/action-description-core.owl"
        "#ParameterDefinition"
    )
    """
    The kind of a named quantity.
    """

    PHASE_KIND = "http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseKind"
    """
    The kind of a phase of an action.
    """
