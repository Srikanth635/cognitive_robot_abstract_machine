"""
The ontology files the package ships: where they lie, the formats they are written in
and the registry naming the file of every ontology, so that imports resolve offline.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration

from llm_reasoner.ontology.exceptions import (
    OntologyFormatUnknown,
    OntologyNotRegistered,
)


# %% where the files lie
class OntologyLocation(PathEnumeration):
    """
    Where the shipped ontologies lie.
    """

    DIRECTORY = Path(__file__).parent / "ontologies"
    """
    The directory holding every ontology file, and nothing else.
    """

    REGISTRY = Path(__file__).parent / "ontologies" / "ontology-registry.json"
    """
    The file naming, for the IRI of every ontology, its file within the directory.
    """


class OntologyDirectoryName(StrEnum):
    """
    The names of the directories, beside a family's ontology files, holding what belongs
    to them.
    """

    SHAPES = "shapes"
    """
    The SHACL shapes stating the structural rules of the family's ontologies.
    """


class OntologyFormat(StrEnum):
    """
    The formats the shipped ontologies are written in, each by the name the reader
    knows it by.
    """

    TURTLE = "turtle"
    """
    Turtle.
    """

    RDF_XML = "xml"
    """
    RDF/XML.
    """

    @property
    def suffix(self) -> str:
        """
        The suffix of the files written in the format.
        """
        return {OntologyFormat.TURTLE: ".ttl", OntologyFormat.RDF_XML: ".owl"}[self]

    @classmethod
    def from_path(cls, *, path: Path) -> OntologyFormat:
        """
        :param path: An ontology file.
        :return: The format the file is written in, told by its suffix.
        :raises OntologyFormatUnknown: When no format is written with that suffix.
        """
        formats_by_suffix = {
            ontology_format.suffix: ontology_format for ontology_format in cls
        }
        if path.suffix not in formats_by_suffix:
            raise OntologyFormatUnknown(path=path)
        return formats_by_suffix[path.suffix]


# %% the ontologies the package names
class ShippedOntology(StrEnum):
    """
    The shipped ontologies the package itself refers to, each by its IRI.
    """

    DUL = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl"
    """
    DOLCE+DnS Ultralite, the foundational ontology every module is built on.
    """

    ACTION_DESCRIPTION_CORE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl"
    )
    """
    What the description of an action contains: roles, parameters, phases, conditions.
    """

    PARTICIPANTS_RELATIONS = (
        "http://aicor.knowledge/ontologies/participants-relations.owl"
    )
    """
    The participants of an action and the roles shared across kinds of action.
    """

    POURING_ACTION = "http://aicor.knowledge/ontologies/pouring-action.owl"
    """
    The profile of the pouring action.
    """

    COMPOSITE_ACTIONS = "http://aicor.knowledge/ontologies/composite-actions.owl"
    """
    The actions made of other actions, and the activities named in a caller's words.
    """


# %% the registry
@dataclass(frozen=True, kw_only=True)
class OntologyRegistry:
    """
    Names the file of every ontology by the ontology's IRI, so that an import is
    resolved to a shipped file and never fetched.
    """

    paths_by_iri: dict[str, Path]
    """
    The file of every registered ontology, by the ontology's IRI.
    """

    @classmethod
    def from_json(
        cls, *, stored: Mapping[str, str], directory: Path
    ) -> OntologyRegistry:
        """
        :param stored: The registry as stored: for every IRI the file's path within the
            directory.
        :param directory: The directory the stored paths lie in.
        :return: The registry.
        """
        return cls(
            paths_by_iri={
                iri: directory / relative_path for iri, relative_path in stored.items()
            }
        )

    @classmethod
    def from_shipped_files(cls) -> OntologyRegistry:
        """
        :return: The registry of the ontologies the package ships.
        """
        return cls.from_json(
            stored=json.loads(OntologyLocation.REGISTRY.read_text()),
            directory=OntologyLocation.DIRECTORY,
        )

    def path_of(self, *, ontology_iri: str) -> Path:
        """
        :param ontology_iri: The IRI of an ontology.
        :return: The file the ontology is stored in.
        :raises OntologyNotRegistered: When the registry names no file for it.
        """
        if ontology_iri not in self.paths_by_iri:
            raise OntologyNotRegistered(ontology_iri=ontology_iri)
        return self.paths_by_iri[ontology_iri]
