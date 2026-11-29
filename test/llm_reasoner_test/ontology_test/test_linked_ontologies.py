"""
Tests of what the vocabulary reads from the ontologies it is linked to: the classes they
declare, and the hierarchy the classes are told to form.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import OWL, Graph

from llm_reasoner.ontology.files import OntologyRegistry, ShippedOntology
from llm_reasoner.ontology.vocabulary.linked import (
    LinkedClassHierarchy,
    LinkedOntologyTerms,
)
from llm_reasoner.ontology.vocabulary.modules import OntologyModules


# %% fixtures
def example(name: str) -> str:
    """
    :return: The IRI of a class of the hierarchy the tests are told.
    """
    return f"http://example.org/hierarchy#{name}"


@pytest.fixture(scope="module")
def told() -> LinkedClassHierarchy:
    graph = Graph()
    graph.parse(Path(__file__).parent / "cases" / "told_hierarchy.ttl", format="turtle")
    return LinkedClassHierarchy.from_graph(graph=graph)


@pytest.fixture(scope="module")
def modules() -> OntologyModules:
    return OntologyModules(registry=OntologyRegistry.from_shipped_files())


# %% the told hierarchy
class TestToldHierarchy:
    def test_a_class_specialises_itself_and_what_it_is_told_to_through_others(
        self, told
    ):
        assert told.is_subclass(specific=example("Cup"), general=example("Cup"))
        assert told.is_subclass(specific=example("Cup"), general=example("Vessel"))
        assert not told.is_subclass(specific=example("Vessel"), general=example("Cup"))

    def test_equivalent_classes_specialise_each_other(self, told):
        assert told.is_subclass(specific=example("Mug"), general=example("Beaker"))
        assert told.is_subclass(specific=example("Beaker"), general=example("Mug"))
        assert told.is_subclass(specific=example("Mug"), general=example("Vessel"))

    def test_a_class_specialises_the_named_operands_of_an_intersection(self, told):
        assert told.superclasses[example("Tumbler")] == {
            example(name)
            for name in ("Tumbler", "Cup", "Graspable", "Container", "Vessel")
        }

    def test_every_class_specialises_the_top_class(self, told):
        assert told.is_subclass(specific=example("Stone"), general=str(OWL.Thing))
        assert told.is_subclass(specific=example("Unheard"), general=str(OWL.Thing))

    def test_a_class_the_hierarchy_never_heard_of_specialises_only_itself(self, told):
        assert not told.declares(iri=example("Unheard"))
        assert told.is_subclass(specific=example("Unheard"), general=example("Unheard"))
        assert not told.is_subclass(
            specific=example("Unheard"), general=example("Vessel")
        )

    def test_the_shipped_modules_tell_a_pouring_role_to_be_a_role(self, modules):
        hierarchy = LinkedClassHierarchy.from_graph(graph=modules.graph)
        assert hierarchy.is_subclass(
            specific=f"{ShippedOntology.POURING_ACTION}#PouringSourceRole",
            general="http://aicor.knowledge/ontologies/participants-relations.owl"
            "#SourceRole",
        )


# %% the classes linked ontologies declare
class TestLinkedTerms:
    @pytest.fixture
    def linked(self) -> LinkedOntologyTerms:
        return LinkedOntologyTerms(
            terms=frozenset(example(name) for name in ("Cup", "Container", "Stone")),
            namespaces=("http://example.org/hierarchy#",),
        )

    def test_a_term_in_a_linked_namespace_concerns_the_linked_ontologies(self, linked):
        assert linked.concerns(iri=example("Anything"))
        assert not linked.concerns(iri="http://example.org/other#Cup")

    def test_only_a_declared_class_is_declared(self, linked):
        assert linked.declares(iri=example("Cup"))
        assert not linked.declares(iri=example("Cap"))

    def test_the_closest_declared_classes_are_those_named_most_alike(self, linked):
        assert linked.closest(iri=example("Cap"))[0] == example("Cup")
        assert linked.closest(iri=example("Zzz")) == []

    def test_the_foundational_ontology_declares_its_classes(self, modules):
        linked = LinkedOntologyTerms.from_registry(
            registry=modules.registry, ontology_iris=[ShippedOntology.DUL]
        )
        role = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Role"
        assert linked.declares(iri=role) and linked.concerns(iri=role)
        assert not linked.concerns(
            iri=f"{ShippedOntology.POURING_ACTION}#PouringSourceRole"
        )
