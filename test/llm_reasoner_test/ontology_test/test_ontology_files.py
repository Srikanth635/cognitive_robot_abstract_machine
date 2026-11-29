"""
Tests of the ontology files the package ships: the registry naming them, the imports
between them, and the graph an ontology is read into with everything it imports.
"""

from __future__ import annotations

import pytest
from rdflib import OWL, RDF, BNode, Graph, URIRef

from llm_reasoner.ontology.exceptions import OntologyNotRegistered
from llm_reasoner.ontology.files import (
    OntologyDirectoryName,
    OntologyFormat,
    OntologyLocation,
    OntologyRegistry,
    ShippedOntology,
)
from llm_reasoner.ontology.graph import OntologyGraph


# %% fixtures
@pytest.fixture(scope="module")
def registry() -> OntologyRegistry:
    return OntologyRegistry.from_shipped_files()


def stated_in(path) -> Graph:
    """
    :return: What the one file states, read on its own.
    """
    graph = Graph()
    graph.parse(path, format=OntologyFormat.from_path(path=path))
    return graph


def named_statements(graph: Graph) -> set:
    """
    :return: The statements of the graph that involve no anonymous node, whose
        identifiers differ from one reading to the next.
    """
    return {
        statement
        for statement in graph
        if not any(isinstance(term, BNode) for term in statement)
    }


# %% the registry
class TestRegistry:
    def test_every_registered_file_exists(self, registry):
        assert all(path.is_file() for path in registry.paths_by_iri.values())

    def test_every_ontology_file_shipped_is_registered(self, registry):
        shipped = {
            path
            for path in OntologyLocation.DIRECTORY.rglob("*")
            if path.suffix
            in {ontology_format.suffix for ontology_format in OntologyFormat}
            and OntologyDirectoryName.SHAPES not in path.parts
        }
        assert set(registry.paths_by_iri.values()) == shipped

    def test_a_file_declares_the_ontology_it_is_registered_as(self, registry):
        for iri, path in registry.paths_by_iri.items():
            declared = set(stated_in(path).subjects(RDF.type, OWL.Ontology))
            assert declared == {URIRef(iri)}

    def test_every_import_of_a_registered_ontology_is_registered(self, registry):
        for path in registry.paths_by_iri.values():
            imported = {str(iri) for iri in stated_in(path).objects(None, OWL.imports)}
            assert imported <= set(registry.paths_by_iri)

    def test_an_ontology_that_is_not_registered_has_no_file(self, registry):
        unknown = "http://aicor.knowledge/ontologies/teleporting-action.owl"
        with pytest.raises(OntologyNotRegistered) as raised:
            registry.path_of(ontology_iri=unknown)
        assert raised.value.ontology_iri == unknown

    def test_the_ontologies_named_by_the_package_are_registered(self, registry):
        assert all(ontology in registry.paths_by_iri for ontology in ShippedOntology)


# %% imports
def read(registry: OntologyRegistry, ontology_iri: str) -> OntologyGraph:
    """
    :return: The ontology read with everything it imports.
    """
    return OntologyGraph.from_ontology(registry=registry, ontology_iri=ontology_iri)


class TestImports:
    def test_an_ontology_is_read_with_everything_it_imports(self, registry):
        read_iris = read(registry, ShippedOntology.POURING_ACTION).ontology_iris
        assert read_iris[0] == ShippedOntology.POURING_ACTION
        assert {
            ShippedOntology.DUL,
            ShippedOntology.ACTION_DESCRIPTION_CORE,
        } <= set(read_iris)
        assert len(read_iris) == len(set(read_iris))

    def test_what_is_read_holds_the_imports_of_each_ontology_read(self, registry):
        read_iris = set(read(registry, ShippedOntology.POURING_ACTION).ontology_iris)
        for iri in read_iris:
            path = registry.path_of(ontology_iri=iri)
            imported = {
                str(found) for found in stated_in(path).objects(None, OWL.imports)
            }
            assert imported <= read_iris

    def test_an_ontology_importing_nothing_is_read_alone(self, registry):
        assert read(registry, ShippedOntology.DUL).ontology_iris == [
            ShippedOntology.DUL
        ]

    def test_an_import_without_a_registered_file_is_refused(self, registry):
        alone = OntologyRegistry(
            paths_by_iri={
                ShippedOntology.POURING_ACTION: registry.path_of(
                    ontology_iri=ShippedOntology.POURING_ACTION
                )
            }
        )
        with pytest.raises(OntologyNotRegistered):
            read(alone, ShippedOntology.POURING_ACTION)


# %% the graph
class TestGraph:
    def test_the_graph_states_what_every_file_of_the_closure_states(self, registry):
        loaded = OntologyGraph.from_ontology(
            registry=registry, ontology_iri=ShippedOntology.POURING_ACTION
        )
        stated = Graph()
        for iri in loaded.ontology_iris:
            stated += stated_in(registry.path_of(ontology_iri=iri))
        assert named_statements(loaded.graph) == named_statements(stated)
        assert len(loaded.graph) == len(stated)

    def test_the_graph_states_nothing_of_an_ontology_outside_the_closure(
        self, registry
    ):
        loaded = OntologyGraph.from_ontology(
            registry=registry, ontology_iri=ShippedOntology.DUL
        )
        declared = set(loaded.graph.subjects(RDF.type, OWL.Ontology))
        assert declared == {URIRef(ShippedOntology.DUL)}

    def test_the_version_is_the_same_for_the_same_files(self, registry):
        versions = {
            OntologyGraph.from_ontology(
                registry=registry, ontology_iri=ShippedOntology.POURING_ACTION
            ).version
            for _ in range(2)
        }
        assert len(versions) == 1

    def test_the_version_differs_between_ontologies(self, registry):
        versions = {
            OntologyGraph.from_ontology(registry=registry, ontology_iri=iri).version
            for iri in (ShippedOntology.DUL, ShippedOntology.POURING_ACTION)
        }
        assert len(versions) == 2

    def test_the_version_changes_when_a_file_does(self, registry, tmp_path):
        copied = tmp_path / "DUL.owl"
        copied.write_bytes(
            registry.path_of(ontology_iri=ShippedOntology.DUL).read_bytes()
        )
        changed = OntologyRegistry(paths_by_iri={ShippedOntology.DUL: copied})
        before = OntologyGraph.from_ontology(
            registry=changed, ontology_iri=ShippedOntology.DUL
        ).version
        copied.write_bytes(copied.read_bytes() + b"\n<!-- changed -->\n")
        after = OntologyGraph.from_ontology(
            registry=changed, ontology_iri=ShippedOntology.DUL
        ).version
        assert before != after
