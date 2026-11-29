"""
The ontology modules the vocabulary is generated from: every shipped ontology of our own,
each with where its terms and its generated Python module lie.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from pathlib import Path
from types import ModuleType

from krrood.patterns.path_enumeration import PathEnumeration
from rdflib import OWL, Graph

from llm_reasoner.ontology.files import (
    OntologyDirectoryName,
    OntologyFormat,
    OntologyRegistry,
    ShippedOntology,
)
from llm_reasoner.ontology.vocabulary.exceptions import ModulesImportEachOther


# %% where the generated vocabulary lies
class GeneratedVocabularyLocation(PathEnumeration):
    """
    Where the generated vocabulary lies.
    """

    DIRECTORY = Path(__file__).parent / "generated"
    """
    The directory holding the generated modules, one package per family of ontologies.
    """


# %% a module
@dataclass(frozen=True, kw_only=True)
class OntologyModule:
    """
    One ontology of our own, and what is derived from its file: its namespace, its
    shapes and its generated vocabulary module.
    """

    ontology_iri: str
    """
    The IRI of the ontology.
    """

    path: Path
    """
    The file the ontology is stored in.
    """

    @property
    def namespace(self) -> str:
        """
        The namespace the ontology declares its terms in.
        """
        return f"{self.ontology_iri}#"

    @property
    def shapes_path(self) -> Path:
        """
        Where the SHACL shapes stating the ontology's structural rules lie; an ontology
        without such rules has no file there.
        """
        return self.path.parent / OntologyDirectoryName.SHAPES / self.path.name

    @property
    def vocabulary_module_name(self) -> str:
        """
        The name of the Python module generated from the ontology, such as
        ``material_transfer``; unique across the families.
        """
        return self.path.stem.replace("-", "_")

    @property
    def vocabulary_package_name(self) -> str:
        """
        The name of the Python package of the ontology's family, such as
        ``physics_control``: the name of the directory its file lies in.
        """
        return self.path.parent.name.replace("-", "_")

    @property
    def vocabulary_package(self) -> str:
        """
        The Python package the generated module is placed in.
        """
        generated = f"{__package__}.{GeneratedVocabularyLocation.DIRECTORY.name}"
        return f"{generated}.{self.vocabulary_package_name}"

    @property
    def vocabulary_path(self) -> Path:
        """
        Where the Python module generated from the ontology lies.
        """
        return (
            GeneratedVocabularyLocation.DIRECTORY
            / self.vocabulary_package_name
            / f"{self.vocabulary_module_name}.py"
        )

    @property
    def vocabulary_module(self) -> ModuleType:
        """
        The Python module generated from the ontology, imported.
        """
        return import_module(f"{self.vocabulary_package}.{self.vocabulary_module_name}")


# %% the modules shipped
@dataclass(kw_only=True)
class OntologyModules:
    """
    Every registered ontology of our own as a module: all but the foundational ontology,
    which the vocabulary links to and does not compile.
    """

    registry: OntologyRegistry
    """
    Names the file of every ontology.
    """

    @cached_property
    def in_dependency_order(self) -> list[OntologyModule]:
        """
        The modules, each after every module it imports; among modules that may come
        next, in the order of their IRIs.

        :raises ModulesImportEachOther: When modules import each other in a circle.
        """
        imports = self._imports_by_iri()
        ordered: list[str] = []
        while len(ordered) < len(imports):
            ready = sorted(
                iri
                for iri, imported in imports.items()
                if iri not in ordered and imported <= set(ordered)
            )
            if not ready:
                raise ModulesImportEachOther(
                    ontology_iris=sorted(set(imports) - set(ordered))
                )
            ordered.append(ready[0])
        return [
            OntologyModule(
                ontology_iri=iri, path=self.registry.path_of(ontology_iri=iri)
            )
            for iri in ordered
        ]

    @cached_property
    def graph(self) -> Graph:
        """
        What the files of all the modules state, read into one graph; the foundational
        ontology is not part of it.
        """
        graph = Graph()
        for module in self.in_dependency_order:
            graph.parse(module.path, format=OntologyFormat.from_path(path=module.path))
        return graph

    def module_declaring(self, *, iri: str) -> OntologyModule | None:
        """
        :param iri: The IRI of a term.
        :return: The module in whose namespace the term lies, or ``None`` when it lies
            in none, as a term of a linked ontology does.
        """
        return next(
            (
                module
                for module in self.in_dependency_order
                if iri.startswith(module.namespace)
            ),
            None,
        )

    def _imports_by_iri(self) -> dict[str, set[str]]:
        """
        :return: For the IRI of every module, the IRIs of the modules it imports.
        """
        own = set(self.registry.paths_by_iri) - {ShippedOntology.DUL}
        imports: dict[str, set[str]] = {}
        for iri in own:
            path = self.registry.path_of(ontology_iri=iri)
            stated = Graph()
            stated.parse(path, format=OntologyFormat.from_path(path=path))
            imports[iri] = {
                str(imported) for imported in stated.objects(None, OWL.imports)
            } & own
        return imports
