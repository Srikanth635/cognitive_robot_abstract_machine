"""
What the vocabulary reads from the ontologies it is linked to: the classes they declare,
and the hierarchy the classes are told to form.
"""

from __future__ import annotations

import difflib
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from rdflib import OWL, RDF, RDFS, Graph, URIRef
from rdflib.collection import Collection
from rdflib.term import Node

from llm_reasoner.ontology.files import OntologyFormat, OntologyRegistry


# %% the classes linked ontologies declare
@dataclass(frozen=True, kw_only=True)
class LinkedOntologyTerms:
    """
    The classes the linked ontologies declare, which a concept naming one of them must
    be among.
    """

    terms: frozenset[str] = frozenset()
    """
    The IRIs of every class the linked ontologies declare.
    """

    namespaces: tuple[str, ...] = ()
    """
    The namespaces of the linked ontologies, whose terms they have to declare.
    """

    @classmethod
    def from_registry(
        cls, *, registry: OntologyRegistry, ontology_iris: Sequence[str]
    ) -> LinkedOntologyTerms:
        """
        :param registry: Names the file of every ontology.
        :param ontology_iris: The IRIs of the linked ontologies.
        :return: The named classes those ontologies declare, each ontology's namespace
            being its IRI followed by ``#``.
        """
        graph = Graph()
        for ontology_iri in ontology_iris:
            path = registry.path_of(ontology_iri=ontology_iri)
            graph.parse(path, format=OntologyFormat.from_path(path=path))
        return cls(
            terms=frozenset(
                str(declared)
                for declared in graph.subjects(RDF.type, OWL.Class)
                if isinstance(declared, URIRef)
            ),
            namespaces=tuple(f"{ontology_iri}#" for ontology_iri in ontology_iris),
        )

    def concerns(self, *, iri: str) -> bool:
        """
        :param iri: The IRI of a term.
        :return: Whether the term is in the namespace of a linked ontology, so a linked
            ontology has to declare it.
        """
        return iri.startswith(self.namespaces)

    def declares(self, *, iri: str) -> bool:
        """
        :param iri: The IRI of a term.
        :return: Whether a linked ontology declares the term as a class.
        """
        return iri in self.terms

    def closest(self, *, iri: str, count: int = 3) -> list[str]:
        """
        :param iri: The IRI of a term no linked ontology declares.
        :param count: The most classes to return.
        :return: The declared classes of the same namespace whose names read most like
            the term's, the most alike first.
        """
        namespace, separator, name = iri.rpartition("#")
        candidates = {
            term.rpartition("#")[2]: term
            for term in self.terms
            if term.startswith(namespace + separator)
        }
        return [
            candidates[match]
            for match in difflib.get_close_matches(name, list(candidates), n=count)
        ]


# %% the class hierarchy
@dataclass(frozen=True, kw_only=True)
class LinkedClassHierarchy:
    """
    The named superclasses every class is told to have, directly or through others: by
    being a subclass, by being equivalent, and by the named operands of the
    intersections these state.

    Nothing is inferred beyond following those statements.
    """

    superclasses: Mapping[str, frozenset[str]]
    """
    The IRIs of every class's told superclasses, the class itself included, by the
    class's IRI.
    """

    @classmethod
    def from_graph(cls, *, graph: Graph) -> LinkedClassHierarchy:
        """
        :param graph: What ontologies state.
        :return: The hierarchy the graph's classes are told to form.
        """
        parents: dict[Node, set[URIRef]] = {}
        for subject, value in graph.subject_objects(RDFS.subClassOf):
            parents.setdefault(subject, set()).update(
                cls._named_classes(graph=graph, expression=value)
            )
        for first, second in graph.subject_objects(OWL.equivalentClass):
            parents.setdefault(first, set()).update(
                cls._named_classes(graph=graph, expression=second)
            )
            parents.setdefault(second, set()).update(
                cls._named_classes(graph=graph, expression=first)
            )
        classes = {
            subject
            for subject in graph.subjects(RDF.type, OWL.Class)
            if isinstance(subject, URIRef)
        } | {subject for subject in parents if isinstance(subject, URIRef)}
        return cls(
            superclasses={
                str(named): frozenset(
                    str(superclass)
                    for superclass in cls._reached(start=named, parents=parents)
                )
                for named in classes
            }
        )

    def declares(self, *, iri: str) -> bool:
        """
        :param iri: The IRI of a class.
        :return: Whether the class is in the hierarchy.
        """
        return iri in self.superclasses

    def is_subclass(self, *, specific: str, general: str) -> bool:
        """
        :param specific: The IRI of a class.
        :param general: The IRI of a class.
        :return: Whether the specific class is told to specialise the general one, or is
            it; every class specialises ``owl:Thing``.
        """
        return general == str(OWL.Thing) or general in self.superclasses.get(
            specific, frozenset((specific,))
        )

    @staticmethod
    def _named_classes(*, graph: Graph, expression: Node) -> Iterator[URIRef]:
        """
        :param graph: What ontologies state.
        :param expression: A class expression.
        :return: The named classes the expression is, or intersects at any depth.
        """
        if isinstance(expression, URIRef):
            yield expression
            return
        operands = graph.value(expression, OWL.intersectionOf)
        if operands is None:
            return
        for operand in Collection(graph, operands):
            yield from LinkedClassHierarchy._named_classes(
                graph=graph, expression=operand
            )

    @staticmethod
    def _reached(*, start: URIRef, parents: Mapping[Node, set[URIRef]]) -> set[URIRef]:
        """
        :param start: A class.
        :param parents: The named classes each class is told to specialise directly.
        :return: The class and every class reached from it through its parents.
        """
        reached, pending = {start}, deque([start])
        while pending:
            for parent in parents.get(pending.popleft(), set()):
                if parent not in reached:
                    reached.add(parent)
                    pending.append(parent)
        return reached
