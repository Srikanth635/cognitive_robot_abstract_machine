"""
The errors of the vocabulary generated from the ontologies.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% value partitions
@dataclass(kw_only=True)
class PartitionMemberWithoutDeclaringOntology(LLMReasonerError):
    """
    A member of an open value partition was asked which ontology declares it, and the
    partition does not say.
    """

    partition_name: str
    """
    The name of the partition's enumeration.
    """

    member_name: str
    """
    The name of the member.
    """

    def error_message(self) -> str:
        return (
            f"the open value partition {self.partition_name} does not say which "
            f"ontology declares its member {self.member_name}"
        )

    def suggest_correction(self) -> str:
        return "regenerate the vocabulary, which states it for every member"


# %% modules
@dataclass(kw_only=True)
class ModulesImportEachOther(LLMReasonerError):
    """
    Ontology modules import each other in a circle, so none of them can come first.
    """

    ontology_iris: list[str]
    """
    The IRIs of the ontologies that could not be put in order.
    """

    def error_message(self) -> str:
        return (
            "these ontologies import each other in a circle: "
            f"{', '.join(self.ontology_iris)}"
        )

    def suggest_correction(self) -> str:
        return "remove an import, so that one of them builds on none of the others"
