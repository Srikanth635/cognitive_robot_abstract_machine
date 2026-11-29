"""
The structural rules the SHACL shapes beside the ontologies state: relationships between
several fragments, such as the transitions of a structure connecting all its phases.

A description is written as RDF and validated against the shapes closed-world.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from functools import cached_property
from operator import attrgetter

import pyshacl
from krrood.patterns.classproperty import classproperty
from rdflib import OWL, RDF, RDFS, SH, Graph, URIRef
from rdflib.term import Node
from typing_extensions import Any, Iterable, Sequence

from llm_reasoner.ontology.acceptance.derived import DerivedRule
from llm_reasoner.ontology.acceptance.rules import AcceptanceRule, Severity, Violation
from llm_reasoner.ontology.files import OntologyFormat, ShippedOntology
from llm_reasoner.ontology.representation.rdf import GraphWriter, HypothesisNamespace
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    PropertyTerm,
    TermName,
)


# %% shapes
@dataclass(frozen=True, kw_only=True)
class StructureShape:
    """
    One structural rule: a shape about the fragments of one class.
    """

    iri: URIRef
    """
    The IRI of the shape.
    """

    target: type[DescriptionEntity] | None
    """
    The vocabulary class whose fragments the shape constrains; ``None`` for a shape that
    targets by something other than a class, such as the subjects of a property.
    """

    description: str | None
    """
    What the rule requires, in plain words; ``None`` when the shape does not say.
    """


@dataclass(kw_only=True)
class StructureShapes:
    """
    The SHACL shapes of every ontology module that states structural rules, with what
    they read of the ontologies while they are checked.
    """

    graph: Graph
    """
    Every shape.
    """

    ontology: Graph
    """
    What the shapes read of the modules and the ontology they link to: the named class
    and property hierarchy, the restrictions the modules state on named classes, what
    they state about the vocabulary's individuals, and their annotations.
    """

    vocabulary: Vocabulary
    """
    The generated vocabulary the shapes' target classes are looked up in.
    """

    @classproperty
    def hierarchy_properties(cls) -> tuple[URIRef, ...]:
        """
        The statements saying which classes and properties specialise which, by which a
        shape about a class covers its subclasses.
        """
        return (RDFS.subClassOf, RDFS.subPropertyOf)

    @classmethod
    def from_vocabulary(cls, *, vocabulary: Vocabulary) -> StructureShapes:
        """
        :param vocabulary: The generated vocabulary with the modules it stands for.
        :return: The shapes lying beside those modules.
        """
        graph = Graph()
        for module in vocabulary.modules.in_dependency_order:
            if module.shapes_path.exists():
                graph.parse(
                    module.shapes_path,
                    format=OntologyFormat.from_path(path=module.shapes_path),
                )
        modules = vocabulary.modules.graph
        linked_path = vocabulary.modules.registry.path_of(
            ontology_iri=ShippedOntology.DUL
        )
        linked = Graph()
        linked.parse(linked_path, format=OntologyFormat.from_path(path=linked_path))
        ontology = (
            cls._hierarchy(source=modules)
            + cls._hierarchy(source=linked)
            + cls._class_restrictions(modules=modules)
            + cls._individual_statements(modules=modules)
            + cls._annotations(modules=modules)
        )
        return cls(graph=graph, ontology=ontology, vocabulary=vocabulary)

    @classmethod
    def _hierarchy(cls, *, source: Graph) -> Graph:
        """
        :param source: What some ontologies state.
        :return: Which named classes and properties of the source specialise which.
        """
        hierarchy = Graph()
        for statement in cls.hierarchy_properties:
            for subject, _, superior in source.triples((None, statement, None)):
                if isinstance(superior, URIRef):
                    hierarchy.add((subject, statement, superior))
        return hierarchy

    @staticmethod
    def _class_restrictions(*, modules: Graph) -> Graph:
        """
        :param modules: What the modules state.
        :return: The restrictions by which the modules fix the value a property has for
            every member of a named class, or state the class of something every member
            is related to by it, each with the class it restricts.
        """
        restrictions = Graph()
        for subject, restriction in modules.subject_objects(RDFS.subClassOf):
            if not isinstance(subject, URIRef):
                continue
            for filler_property in (OWL.hasValue, OWL.someValuesFrom):
                filler = modules.value(restriction, filler_property)
                if filler is None:
                    continue
                restrictions.add((subject, RDFS.subClassOf, restriction))
                restrictions.add((restriction, RDF.type, OWL.Restriction))
                restrictions.add(
                    (
                        restriction,
                        OWL.onProperty,
                        modules.value(restriction, OWL.onProperty),
                    )
                )
                restrictions.add((restriction, filler_property, filler))
        return restrictions

    @staticmethod
    def _individual_statements(*, modules: Graph) -> Graph:
        """
        :param modules: What the modules state.
        :return: What the modules state about their named individuals, other than
            literal values.
        """
        statements = Graph()
        for individual in modules.subjects(RDF.type, OWL.NamedIndividual):
            for _, predicate, value in modules.triples((individual, None, None)):
                if isinstance(value, URIRef):
                    statements.add((individual, predicate, value))
        return statements

    @staticmethod
    def _annotations(*, modules: Graph) -> Graph:
        """
        :param modules: What the modules state.
        :return: Every statement of the modules by one of their annotation properties.
        """
        annotations = Graph()
        for annotation in modules.subjects(RDF.type, OWL.AnnotationProperty):
            for statement in modules.triples((None, annotation, None)):
                annotations.add(statement)
        return annotations

    @cached_property
    def shapes(self) -> list[StructureShape]:
        """
        Every shape, in the order of its IRI.
        """
        return [
            self._shape(iri=shape)
            for shape in sorted(self.graph.subjects(RDF.type, SH.NodeShape))
            if isinstance(shape, URIRef)
        ]

    def _shape(self, *, iri: URIRef) -> StructureShape:
        """
        :param iri: The IRI of a shape.
        :return: The shape as the shapes graph states it.
        """
        target_class = self.graph.value(iri, SH.targetClass)
        described = self.graph.value(iri, RDFS.comment)
        return StructureShape(
            iri=iri,
            target=(
                None
                if target_class is None
                else self.vocabulary.definition_named(iri=str(target_class))
            ),
            description=None if described is None else str(described),
        )

    def shapes_constraining(
        self, *, classes: Iterable[type[DescriptionEntity]]
    ) -> list[StructureShape]:
        """
        :param classes: Generated classes.
        :return: The shapes constraining fragments of any of the classes, and the
            shapes that target by something other than a class.
        """
        constrained = list(classes)
        return [
            shape
            for shape in self.shapes
            if shape.target is None
            or any(issubclass(generated, shape.target) for generated in constrained)
        ]

    def shape_stating(self, *, constraint: Node) -> StructureShape | None:
        """
        :param constraint: A shape or a part of one, such as one of its property
            constraints, as a validation result names its source.
        :return: The shape the constraint belongs to, ``None`` when it belongs to none.
        """
        named = {shape.iri: shape for shape in self.shapes}
        seen: set[Node] = set()
        pending = [constraint]
        while pending:
            node = pending.pop()
            if node in named:
                return named[node]
            if node in seen:
                continue
            seen.add(node)
            pending.extend(self.graph.subjects(None, node))
        return None

    def validation_report(self, *, data: Graph) -> Graph:
        """
        :param data: A description written as RDF.
        :return: The SHACL validation report of the data, read together with
            :attr:`ontology`, against every shape; warnings do not make it fail.
        """
        _, report, _ = pyshacl.validate(
            data + self.ontology,
            shacl_graph=self.graph,
            advanced=True,
            allow_warnings=True,
        )
        return report


# %% checking
@dataclass(frozen=True, kw_only=True)
class ShapeViolation(Violation):
    """
    A fragment failing the structural rule of one shape.
    """

    shape: URIRef
    """
    The shape stating the rule.
    """


@dataclass(kw_only=True)
class ShapesHold(AcceptanceRule):
    """
    Checks the fragments against the structural rules the shapes state.
    """

    shapes: StructureShapes
    """
    The shapes the fragments are validated against.
    """

    checked_shapes: frozenset[URIRef] | None = None
    """
    The shapes whose violations are reported, or ``None`` for every shape.
    """

    @property
    def name(self) -> DerivedRule:
        return DerivedRule.SHAPES_HOLD

    @classproperty
    def severity_by_result(cls) -> dict[Node, Severity]:
        """
        How each severity of a SHACL result bears on keeping the description.
        """
        return {
            SH.Violation: Severity.ERROR,
            SH.Warning: Severity.WARNING,
            SH.Info: Severity.WARNING,
        }

    @staticmethod
    def reachable_fragments(
        *, fragments: Sequence[DescriptionEntity]
    ) -> list[DescriptionEntity]:
        """
        :param fragments: Fragments of a description.
        :return: Those fragments and every fragment their ontology properties reach,
            each once, the given ones first.
        """
        seen: dict[int, DescriptionEntity] = {}
        queue = deque(fragments)
        while queue:
            fragment = queue.popleft()
            if id(fragment) in seen:
                continue
            seen[id(fragment)] = fragment
            for declared in fields(fragment):
                if (
                    PropertyTerm.of_field(
                        clazz=type(fragment), field_name=declared.name
                    )
                    is None
                ):
                    continue
                value: Any = attrgetter(declared.name)(fragment)
                queue.extend(
                    held
                    for held in (value if isinstance(value, list) else [value])
                    if isinstance(held, DescriptionEntity)
                )
        return list(seen.values())

    def violations(self, *, fragments: Sequence[DescriptionEntity]) -> list[Violation]:
        """
        A result about a term of the ontologies themselves, not about a fragment, is
        left out.
        """
        written = self.reachable_fragments(fragments=fragments)
        names = {
            id(fragment): URIRef(f"{HypothesisNamespace.CHECKED}fragment_{position}")
            for position, fragment in enumerate(written)
        }
        fragment_named = {names[id(fragment)]: fragment for fragment in written}
        checked = {id(fragment) for fragment in fragments}
        results = self.shapes.validation_report(
            data=GraphWriter(namespace=HypothesisNamespace.CHECKED).write_fragments(
                fragments=written, names=names
            )
        )
        violations = [
            self.violation(
                results=results, result=result, fragment_named=fragment_named
            )
            for result in results.subjects(RDF.type, SH.ValidationResult)
            if results.value(result, SH.focusNode) in fragment_named
        ]
        position = {identity: index for index, identity in enumerate(names)}
        return sorted(
            (
                violation
                for violation in violations
                if id(violation.fragment) in checked
                and (
                    self.checked_shapes is None
                    or violation.shape in self.checked_shapes
                )
            ),
            key=lambda violation: (
                violation.rule,
                position[id(violation.fragment)],
                [position[id(involved)] for involved in violation.involved],
            ),
        )

    def violation(
        self,
        *,
        results: Graph,
        result: Node,
        fragment_named: dict[Node, DescriptionEntity],
    ) -> ShapeViolation:
        """
        :param results: A validation report.
        :param result: One result of the report.
        :param fragment_named: The fragment each IRI of the validated data names.
        :return: The violation the result reports, under the shape its source belongs
            to and beginning with what that shape says it requires.
        """
        source = results.value(result, SH.sourceShape)
        stating = self.shapes.shape_stating(constraint=source)
        focus = results.value(result, SH.focusNode)
        value = results.value(result, SH.value)
        message = str(results.value(result, SH.resultMessage))
        described = stating is not None and stating.description is not None
        shape_iri = URIRef(source) if stating is None else stating.iri
        return ShapeViolation(
            rule=TermName(iri=str(shape_iri)).local_name,
            fragment=fragment_named[focus],
            reason=f"{stating.description} ({message})" if described else message,
            severity=self.severity_by_result[results.value(result, SH.resultSeverity)],
            involved=(
                (fragment_named[value],)
                if value in fragment_named and value != focus
                else ()
            ),
            shape=shape_iri,
        )
