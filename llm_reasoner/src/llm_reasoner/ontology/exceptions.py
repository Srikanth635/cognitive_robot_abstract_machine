"""
The errors of reading the ontologies the package ships.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from llm_reasoner.exceptions import LLMReasonerError


# %% files
@dataclass(kw_only=True)
class OntologyNotRegistered(LLMReasonerError):
    """
    An ontology was asked for, or imported by another, that the registry names no file
    for.
    """

    ontology_iri: str
    """
    The IRI of the ontology.
    """

    def error_message(self) -> str:
        return f"the registry names no file for the ontology {self.ontology_iri}"

    def suggest_correction(self) -> str:
        return (
            "add the ontology's file to the shipped ontologies and its IRI to the "
            "registry, or ask for an ontology the registry names"
        )


@dataclass(kw_only=True)
class OntologyFormatUnknown(LLMReasonerError):
    """
    An ontology file has a suffix no format the package reads is written with.
    """

    path: Path
    """
    The file.
    """

    def error_message(self) -> str:
        return f"the ontology file {self.path} is in no format the package reads"

    def suggest_correction(self) -> str:
        return "store the ontology as Turtle (.ttl) or RDF/XML (.owl)"
