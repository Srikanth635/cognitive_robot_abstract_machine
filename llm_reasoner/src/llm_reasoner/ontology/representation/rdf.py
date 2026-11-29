"""
Writing hypotheses as RDF in the ontology's own terms, and reading RDF back into
vocabulary instances. Every class, property and enumeration member of the vocabulary
carries the IRI of the term it stands for, so a hypothesis written as RDF can be checked
with the ontology, stored as Turtle, and read back.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from decimal import Decimal
from enum import StrEnum
from operator import attrgetter

from krrood.patterns.classproperty import classproperty
from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef
from rdflib.term import Node
from typing_extensions import Any, Mapping, Sequence

from llm_reasoner.ontology.representation.exceptions import (
    AmbiguousConceptType,
    AmbiguousIndividualType,
    ConceptWrittenAsIndividual,
    SeveralValuesOfFunctionalProperty,
)
from llm_reasoner.ontology.representation.hypothesis import DecodedHypothesis
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    ConceptReference,
    DescriptionEntity,
    ExternalIndividual,
    PropertyTerm,
)


# %% namespaces
class HypothesisNamespace(StrEnum):
    """
    The namespaces hypotheses write their own terms in.
    """

    ROOT = "http://www.ease-crc.org/ont/llm_reasoner/hypothesis/"
    """
    The IRI prefix of the namespaces stored hypotheses write their fragments in.
    """

    CONCEPTS = "http://www.ease-crc.org/ont/llm_reasoner/hypothesis/concept#"
    """
    The namespace of the concepts hypotheses introduce because no linked ontology
    declares them; kept apart so they never pass for linked terms.
    """

    CHECKED = "http://www.ease-crc.org/ont/llm_reasoner/checked#"
    """
    The namespace fragments are named in while they are validated against shapes.
    """


# %% writing
@dataclass(kw_only=True)
class GraphWriter:
    """
    Writes a hypothesis as RDF.
    """

    namespace: str
    """
    The namespace the fragments are named in.
    """

    def write(self, *, hypothesis: DecodedHypothesis) -> Graph:
        """
        :return: Every fragment as an individual of its ontology class, with its
            property values, leaving out properties the ontology infers from
            sub-properties.
        """
        return self.write_fragments(
            fragments=hypothesis.fragments, names=self.names(hypothesis=hypothesis)
        )

    def write_with_given(self, *, hypothesis: DecodedHypothesis) -> Graph:
        """
        :return: The hypothesis together with the stored fragments it builds on, under
            the IRIs they are stored under, so the two can be checked together.
        """
        return self.write_fragments(
            fragments=[*hypothesis.fragments, *hypothesis.given.fragments],
            names=self.names(hypothesis=hypothesis),
        )

    def names(self, *, hypothesis: DecodedHypothesis) -> dict[int, URIRef]:
        """
        :return: The IRI of every fragment of the hypothesis, in this writer's
            namespace, and of every fragment it builds on, as it is stored, keyed by the
            fragment's identity.
        """
        return {
            **{
                identity: URIRef(iri) for identity, iri in hypothesis.given.iris.items()
            },
            **{
                id(fragment): URIRef(
                    self.namespace
                    + (
                        hypothesis.identifiers.get(id(fragment))
                        or f"fragment_{position}"
                    )
                )
                for position, fragment in enumerate(hypothesis.fragments)
            },
        }

    def write_fragments(
        self, *, fragments: Sequence[DescriptionEntity], names: dict[int, URIRef]
    ) -> Graph:
        """
        :param fragments: The fragments to write.
        :param names: The IRI of every fragment, keyed by its identity; a value naming a
            fragment without one is left out.
        :return: Every fragment as an individual of its ontology class, with its
            property values, leaving out properties the ontology infers from
            sub-properties.
        """
        graph = Graph()
        for fragment in fragments:
            subject = names[id(fragment)]
            graph.add((subject, RDF.type, OWL.NamedIndividual))
            graph.add((subject, RDF.type, URIRef(type(fragment).term.iri)))
            if fragment.label:
                graph.add((subject, RDFS.label, Literal(fragment.label)))
            for declared in fields(fragment):
                term = PropertyTerm.of_field(
                    clazz=type(fragment), field_name=declared.name
                )
                if term is None or type(fragment).infers(field_name=declared.name):
                    continue
                value = attrgetter(declared.name)(fragment)
                for held in value if isinstance(value, list) else [value]:
                    for statement in self.statements(
                        subject=subject, term=term, value=held, names=names
                    ):
                        graph.add(statement)
        return graph

    @staticmethod
    def statements(
        *, subject: URIRef, term: PropertyTerm, value: Any, names: dict[int, URIRef]
    ) -> list[tuple[Node, Node, Node]]:
        """
        :return: The statements giving the subject a value of the property: a concept
            as an anonymous instance of its class, with a class of the hypothesis's own
            declared a subclass of the property's range; none for an absent value or a
            fragment outside the hypothesis.
        """
        if isinstance(value, ConceptReference):
            instance, concept = BNode(), URIRef(value.iri)
            written = [
                (subject, URIRef(term.iri), instance),
                (instance, RDF.type, concept),
            ]
            if value.iri.startswith(HypothesisNamespace.CONCEPTS):
                written.append((concept, RDF.type, OWL.Class))
                if term.linked_range_iri:
                    written.append(
                        (concept, RDFS.subClassOf, URIRef(term.linked_range_iri))
                    )
            return written
        node = GraphWriter.node(value=value, names=names, datatype=term.datatype_iri)
        return [] if node is None else [(subject, URIRef(term.iri), node)]

    @staticmethod
    def node(*, value: Any, names: dict[int, URIRef], datatype: str) -> Node | None:
        """
        :param datatype: The IRI of the datatype the property ranges over, if any.
        :return: The RDF node standing for a value other than a concept, or ``None`` for
            an absent value or a fragment outside the hypothesis.
        """
        if value is None:
            return None
        if isinstance(value, DescriptionEntity):
            return names.get(id(value))
        if isinstance(value, ExternalIndividual):
            return URIRef(value.iri)
        if isinstance(value, StrEnum):
            return URIRef(value.value)
        if datatype and datatype != str(XSD.string):
            return Literal(value, datatype=URIRef(datatype))
        if isinstance(value, bool):
            return Literal(value)
        if isinstance(value, (int, float)):
            return Literal(float(value), datatype=XSD.double)
        return Literal(value)


# %% reading
@dataclass(frozen=True, kw_only=True)
class Statement:
    """
    One statement about an individual that was not read into a field.
    """

    subject: Node
    """
    The individual the statement is about.
    """

    predicate: Node
    """
    The property the statement uses.
    """

    value: Node
    """
    The value the statement states.
    """


@dataclass(kw_only=True)
class ReadHypothesis:
    """
    The vocabulary instances an RDF graph describes.
    """

    fragments: list[DescriptionEntity]
    """
    Every individual typed with a vocabulary class, as an instance of it.
    """

    identifiers: dict[int, str] = field(default_factory=dict)
    """
    The IRI of each fragment, keyed by the fragment's identity.
    """

    unread_statements: list[Statement] = field(default_factory=list)
    """
    The statements about the fragments that no field of theirs stands for.
    """

    def by_iri(self) -> dict[str, DescriptionEntity]:
        """
        :return: Every fragment, by the IRI it is stored under.
        """
        return {self.identifiers[id(fragment)]: fragment for fragment in self.fragments}

    def root(self, *, root_type: type[DescriptionEntity]) -> DescriptionEntity:
        """
        :return: The one fragment of the given type, which a stored hypothesis was
            generated for.
        """
        (root,) = [
            fragment for fragment in self.fragments if isinstance(fragment, root_type)
        ]
        return root


@dataclass(kw_only=True)
class GraphReader:
    """
    Reads RDF typed with ontology classes into vocabulary instances.
    """

    vocabulary: Vocabulary = field(default_factory=Vocabulary.from_shipped_ontologies)
    """
    The generated vocabulary the IRIs are looked up in.
    """

    @classproperty
    def annotation_properties(cls) -> tuple[URIRef, ...]:
        """
        The properties that annotate an individual without describing it, and are not
        read.
        """
        return (RDFS.comment,)

    def read(
        self,
        *,
        graph: Graph,
        known: Mapping[str, DescriptionEntity] | None = None,
    ) -> ReadHypothesis:
        """
        :param graph: The hypothesis.
        :param known: Fragments of other stored hypotheses the graph refers to, by the
            IRI they are stored under; a reference to one is that fragment itself.
        :return: Every individual typed with a vocabulary class as an instance of its
            most specific class, linked by its property values.
        """
        instances: dict[Node, DescriptionEntity] = {
            URIRef(iri): fragment for iri, fragment in (known or {}).items()
        }
        own: list[Node] = []
        # Ordered by length before text, so fragments numbered in their names keep the
        # order of their numbers.
        for subject in sorted(
            set(graph.subjects(RDF.type, None)),
            key=lambda typed: (len(str(typed)), str(typed)),
        ):
            generated = self.most_specific_class(graph=graph, subject=subject)
            if generated is not None and subject not in instances:
                instances[subject] = generated()
                own.append(subject)
        unread: list[Statement] = []
        for subject in own:
            instance = instances[subject]
            unread.extend(
                self.fill(
                    graph=graph,
                    subject=subject,
                    instance=instance,
                    instances=instances,
                )
            )
            self.vocabulary.fill_entailed_values(instance=instance)
        return ReadHypothesis(
            fragments=[instances[subject] for subject in own],
            identifiers={id(instances[subject]): str(subject) for subject in own},
            unread_statements=unread,
        )

    def most_specific_class(
        self, *, graph: Graph, subject: Node
    ) -> type[DescriptionEntity] | None:
        """
        :return: The most specific generated class among an individual's types, or
            ``None`` when none of its types is a vocabulary class. Defined classes only
            classify, so they are passed over when another class is stated.
        """
        stated = [
            definition
            for type_iri in graph.objects(subject, RDF.type)
            if self.vocabulary.python_module_declaring(iri=str(type_iri)) is not None
            for definition in [self.vocabulary.definition_named(iri=str(type_iri))]
            if isinstance(definition, type)
            and issubclass(definition, DescriptionEntity)
        ]
        primitive = [
            definition for definition in stated if definition.term.definition is None
        ]
        candidates = primitive or stated
        most_specific = [
            candidate
            for candidate in candidates
            if all(issubclass(candidate, other) for other in candidates)
        ]
        if not candidates:
            return None
        if not most_specific:
            raise AmbiguousIndividualType(
                individual=str(subject),
                classes=sorted(candidate.__name__ for candidate in candidates),
            )
        return most_specific[0]

    def fill(
        self,
        *,
        graph: Graph,
        subject: Node,
        instance: DescriptionEntity,
        instances: dict[Node, DescriptionEntity],
    ) -> list[Statement]:
        """
        Set an instance's fields from the statements about its individual.

        :param graph: The statements.
        :param subject: The individual.
        :param instance: The instance read from it.
        :param instances: Every instance read, by its individual.
        :return: The statements no field of the instance stands for.
        """
        fields_by_property = {
            term.iri: declared.name
            for declared in fields(instance)
            for term in [
                PropertyTerm.of_field(clazz=type(instance), field_name=declared.name)
            ]
            if term is not None
        }
        value_types = self.vocabulary.declared_value_types(owner=type(instance))
        values: dict[str, list[Any]] = {}
        unread = []
        for predicate, value in graph.predicate_objects(subject):
            if predicate == RDF.type or predicate in self.annotation_properties:
                continue
            if predicate == RDFS.label:
                instance.label = str(value)
                continue
            if str(predicate) not in fields_by_property:
                unread.append(
                    Statement(subject=subject, predicate=predicate, value=value)
                )
                continue
            name = fields_by_property[str(predicate)]
            value_type = value_types[name]
            names_a_concept = str(value) not in self.vocabulary.members and (
                value_type is ConceptReference
                or (
                    Vocabulary.admits_concepts(value_type=value_type)
                    and value not in instances
                )
            )
            if self.names_an_individual(
                node=value, instances=instances, value_type=value_type
            ):
                read = ExternalIndividual(iri=str(value))
            elif names_a_concept:
                read = self.concept(
                    graph=graph, subject=subject, predicate=predicate, node=value
                )
            else:
                read = self.value(node=value, instances=instances, held_type=value_type)
            values.setdefault(str(predicate), []).append(read)
        for property_iri, read_values in values.items():
            name = fields_by_property[property_iri]
            functional = PropertyTerm.of_field(
                clazz=type(instance), field_name=name
            ).functional
            held_values = [
                self.vocabulary.held_by_field(
                    owner=type(instance), name=name, value=read
                )
                for read in read_values
            ]
            if functional and len(held_values) > 1:
                raise SeveralValuesOfFunctionalProperty(
                    individual=str(subject), property_iri=property_iri
                )
            setattr(instance, name, held_values[0] if functional else held_values)
        return unread

    def names_an_individual(
        self,
        *,
        node: Node,
        instances: dict[Node, DescriptionEntity],
        value_type: type,
    ) -> bool:
        """
        :param value_type: The type one value of the field the node is read into is
            declared to hold.
        :return: Whether the node is the IRI of a named individual outside the knowledge
            that the field may hold: no fragment, and no term of the vocabulary or class
            it links to.
        """
        return (
            isinstance(node, URIRef)
            and node not in instances
            and Vocabulary.admits_individuals(value_type=value_type)
            and not str(node).startswith(HypothesisNamespace.ROOT)
            and self.vocabulary.python_module_declaring(iri=str(node)) is None
            and str(node) not in self.vocabulary.members
            and not self.vocabulary.hierarchy.declares(iri=str(node))
        )

    @staticmethod
    def literal_value(*, literal: Literal, held_type: type) -> Any:
        """
        :param held_type: The type of one value of the field the literal is read into.
        :return: The literal as the field holds it: its text for a text field, a number
            of the field's type for a numeric field, and its own Python value otherwise.
        """
        if held_type is str:
            return str(literal)
        value = literal.toPython()
        if held_type in (float, int) and isinstance(value, (int, float, Decimal)):
            return held_type(value)
        return value

    @staticmethod
    def concept(
        *, graph: Graph, subject: Node, predicate: Node, node: Node
    ) -> ConceptReference:
        """
        :return: The concept an anonymous instance of a class stands for.
        :raises ConceptWrittenAsIndividual: When the value is the IRI of a term.
        :raises AmbiguousConceptType: When the instance is of several classes or of
            none.
        """
        if not isinstance(node, BNode):
            raise ConceptWrittenAsIndividual(
                individual=str(subject), property_iri=str(predicate), term=str(node)
            )
        classes = sorted(str(named) for named in graph.objects(node, RDF.type))
        if len(classes) != 1:
            raise AmbiguousConceptType(
                individual=str(subject), property_iri=str(predicate), classes=classes
            )
        return ConceptReference(iri=classes[0])

    def value(
        self, *, node: Node, instances: dict[Node, DescriptionEntity], held_type: type
    ) -> Any:
        """
        :param held_type: The type of one value of the field the node is read into.
        :return: The Python value an RDF node stands for: a fragment, an enumeration
            member or a literal, and a concept reference for any other IRI.
        """
        if node in instances:
            return instances[node]
        if isinstance(node, Literal):
            return self.literal_value(literal=node, held_type=held_type)
        if str(node) in self.vocabulary.members:
            return self.vocabulary.members[str(node)]
        return ConceptReference(iri=str(node))
