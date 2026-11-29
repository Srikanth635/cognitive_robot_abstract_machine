"""
Reading the ontology modules into declarations of the Python vocabulary.

An OWL property belongs to no class, while a dataclass field must belong to one: a
property's field is placed on the class of its ``rdfs:domain``, or else on the most
specific class subsuming every class that restricts it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, URIRef
from rdflib.term import Node
from typing_extensions import Iterable

from llm_reasoner.ontology.files import OntologyFormat, ShippedOntology
from llm_reasoner.ontology.vocabulary.modules import OntologyModule, OntologyModules
from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ComplementOf,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExecutedActionTerm,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    PropertyRestriction,
    Quantifier,
    TermName,
    UnionOf,
)
from llm_reasoner.ontology.vocabulary.translation.declarations import (
    AttachmentDeclaration,
    ClassDeclaration,
    DescriptorDeclaration,
    FieldDeclaration,
    MemberDeclaration,
    MemberExecutingClasses,
    MemberFieldLinks,
    MemberPropertyDeclaration,
    MemberValue,
    ModuleDeclaration,
    PythonName,
    ValueKind,
    ValuePartitionDeclaration,
)
from llm_reasoner.ontology.vocabulary.translation.exceptions import (
    ConflictingPythonNames,
    MemberWithoutLabel,
    MissingPropertyRange,
    UnsupportedRestriction,
)


# %% ranges of the foundational ontology
class UnrestrictedRange(StrEnum):
    """
    The classes a property ranges over when its values may be anything.
    """

    FOUNDATIONAL_ENTITY = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity"
    """
    The top class of the foundational ontology.
    """


class IndividualRange(StrEnum):
    """
    The classes a property ranges over when its values are individuals outside the
    knowledge.
    """

    FOUNDATIONAL_ACTION = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Action"
    """
    The actions of the foundational ontology, such as an action executed in a world.
    """


class WorldRange(StrEnum):
    """
    The classes of the foundational ontology whose instances are facts of a world, never
    knowledge a model writes: a field ranging only over their subclasses holds
    individuals outside the knowledge.
    """

    PHYSICAL_OBJECT = (
        "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#PhysicalObject"
    )
    """
    Things with a place in space, such as a cup, its opening or the liquid in it.
    """

    QUALITY = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality"
    """
    Aspects a thing has, such as its capacity or its ability to hold material.
    """

    REGION = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Region"
    """
    Values a quality takes, such as a number in a unit.
    """


# %% what the reader finds on the way
@dataclass(frozen=True, kw_only=True)
class StatedRestriction:
    """
    A restriction a class is directly declared a subclass of.
    """

    restricting_class: URIRef
    """
    The class declared a subclass of the restriction.
    """

    restricted_property: URIRef
    """
    The property the restriction is on.
    """

    filler: URIRef | None
    """
    The named class the restriction's values belong to, when it names one.
    """


@dataclass(frozen=True, kw_only=True)
class FieldValue:
    """
    What the field standing for a property holds.
    """

    kind: ValueKind
    """
    The kind of value.
    """

    value_type: PythonName | None = None
    """
    The class or enumeration of the values, when they are fragments or members.
    """

    literal_type: str = ""
    """
    The Python type of a literal value, such as ``float``.
    """


# %% reader
@dataclass(kw_only=True)
class OntologyReader:
    """
    Reads the ontology modules into one declaration per generated module.
    """

    module_graphs: dict[OntologyModule, Graph]
    """
    Every module file parsed on its own, in dependency order.
    """

    foundational_graph: Graph
    """
    What the foundational ontology states, which the modules' classes specialise.
    """

    graph: Graph = field(init=False)
    """
    Every module in one graph.
    """

    def __post_init__(self) -> None:
        """
        Joins the modules' graphs into one.
        """
        self.graph = Graph()
        for module_graph in self.module_graphs.values():
            self.graph += module_graph

    @classmethod
    def from_modules(cls, *, modules: OntologyModules) -> OntologyReader:
        """
        :param modules: The modules to read, with the registry naming their files.
        :return: A reader over every module and the foundational ontology.
        """
        return cls(
            module_graphs={
                module: cls._stated_in(path=module.path)
                for module in modules.in_dependency_order
            },
            foundational_graph=cls._stated_in(
                path=modules.registry.path_of(ontology_iri=ShippedOntology.DUL)
            ),
        )

    @staticmethod
    def _stated_in(*, path: Path) -> Graph:
        """
        :param path: An ontology file.
        :return: What the file states, read on its own.
        """
        graph = Graph()
        graph.parse(path, format=OntologyFormat.from_path(path=path))
        return graph

    @classproperty
    def description_entity_name(cls) -> PythonName:
        """
        The base every generated class shares, imported directly by every generated
        module.
        """
        return PythonName(module="", name=DescriptionEntity.__name__)

    @classproperty
    def literal_types(cls) -> dict[URIRef, str]:
        """
        The Python type of each datatype the ontologies use; a literal of any datatype
        is held as it is written.
        """
        return {
            XSD.double: "float",
            XSD.decimal: "float",
            XSD.boolean: "bool",
            XSD.integer: "int",
            XSD.positiveInteger: "int",
            XSD.nonNegativeInteger: "int",
            XSD.string: "str",
            XSD.anyURI: "str",
            XSD.dateTime: "str",
            RDFS.Literal: "str",
        }

    @classproperty
    def quantified_restrictions(cls) -> dict[URIRef, Quantifier]:
        """
        The restriction predicates that name a filler class, with their quantifier.
        """
        return {
            OWL.someValuesFrom: Quantifier.SOME,
            OWL.allValuesFrom: Quantifier.ONLY,
        }

    @classproperty
    def cardinality_restrictions(cls) -> dict[URIRef, Quantifier]:
        """
        The restriction predicates that count values, with their quantifier.
        """
        return {
            OWL.minCardinality: Quantifier.MINIMUM,
            OWL.minQualifiedCardinality: Quantifier.MINIMUM,
            OWL.maxCardinality: Quantifier.MAXIMUM,
            OWL.maxQualifiedCardinality: Quantifier.MAXIMUM,
            OWL.cardinality: Quantifier.EXACTLY,
            OWL.qualifiedCardinality: Quantifier.EXACTLY,
        }

    @staticmethod
    def _local_name(*, term: Node) -> str:
        """
        :param term: A term of an ontology.
        :return: The part of its IRI after its namespace.
        """
        return TermName(iri=str(term)).local_name

    @staticmethod
    def _attribute_name(*, term: Node) -> str:
        """
        :param term: A property of an ontology.
        :return: The name of the field or enumeration property standing for it.
        """
        return TermName(iri=str(term)).python_attribute_name

    def _property_comment(self, *, prop: URIRef) -> str:
        """
        :param prop: A property written as a field.
        :return: The property's definition, or for a property of a linked ontology
            that states none, a sentence naming it.
        """
        return self.comment(term=prop) or f"The linked ontology property {prop}."

    @cached_property
    def modules(self) -> list[OntologyModule]:
        """
        Every module read, in dependency order.
        """
        return list(self.module_graphs)

    # %% terms
    def is_microworld_term(self, *, node: Node) -> bool:
        """
        :return: Whether the node is a term one of the modules read declares.
        """
        return isinstance(node, URIRef) and any(
            str(node).startswith(module_file.namespace) for module_file in self.modules
        )

    def module_of(self, *, term: URIRef) -> OntologyModule:
        """
        :return: The module whose namespace the microworld term is declared in.
        """
        (module_file,) = [
            module_file
            for module_file in self.modules
            if str(term).startswith(module_file.namespace)
        ]
        return module_file

    def python_name(self, *, term: URIRef) -> PythonName:
        """
        :return: Where the class or enumeration for a microworld class is defined.
        """
        return PythonName(
            module=self.module_of(term=term).vocabulary_module_name,
            name=self._local_name(term=term),
        )

    def comment(self, *, term: URIRef) -> str:
        """
        :return: The term's definition, its label when it has none, or an empty string
            when it has neither. Several definitions are joined, the shortest first.
        """
        definitions = sorted(
            {str(definition) for definition in self.graph.objects(term, RDFS.comment)},
            key=lambda definition: (len(definition), definition),
        )
        return " ".join(definitions) or str(self.graph.value(term, RDFS.label) or "")

    @cached_property
    def value_partitions(self) -> dict[URIRef, list[URIRef]]:
        """
        Every microworld class whose members are named individuals, with its members.

        A closed partition's members are those its enumeration lists, an open
        partition's those the modules declare, in the order the modules are read.
        """
        return {
            **self.closed_partitions,
            **{
                partition: [
                    member
                    for members in self.declared_members[partition].values()
                    for member in members
                ]
                for partition in self.open_partitions
            },
        }

    @cached_property
    def closed_partitions(self) -> dict[URIRef, list[URIRef]]:
        """
        Every microworld class defined by enumerating its members, with its members in
        the order the enumeration lists them.
        """
        return {
            cls: list(self.graph.items(self.graph.value(equivalent, OWL.oneOf)))
            for cls, equivalent in self.graph.subject_objects(OWL.equivalentClass)
            if self.is_microworld_term(node=cls)
            and self.graph.value(equivalent, OWL.oneOf) is not None
        }

    @cached_property
    def open_partitions(self) -> list[URIRef]:
        """
        Every microworld class a module states a named individual of, without the class
        being defined by an enumeration, in IRI order.
        """
        return sorted(
            {
                cls
                for individual in self.graph.subjects(RDF.type, OWL.NamedIndividual)
                for cls in self.graph.objects(individual, RDF.type)
                if self.is_microworld_term(node=cls)
                and cls not in self.closed_partitions
            }
        )

    @cached_property
    def declared_members(
        self,
    ) -> dict[URIRef, dict[OntologyModule, list[URIRef]]]:
        """
        Every open value partition's members, by the module declaring them, in the order
        the modules are read; a member several modules state belongs to the first.
        """
        return {
            partition: self.members_by_module(partition=partition)
            for partition in self.open_partitions
        }

    def members_by_module(
        self, *, partition: URIRef
    ) -> dict[OntologyModule, list[URIRef]]:
        """
        :return: The members of an open value partition by the module declaring them,
            each module's in IRI order.
        """
        declared: dict[OntologyModule, list[URIRef]] = {}
        for module_file in self.modules:
            earlier = {member for members in declared.values() for member in members}
            typed = {
                member
                for member in self.module_graphs[module_file].subjects(
                    RDF.type, partition
                )
                if isinstance(member, URIRef) and member not in earlier
            }
            if typed:
                declared[module_file] = sorted(typed)
        return declared

    def ontology_of(self, *, module_file: OntologyModule) -> URIRef:
        """
        :return: The IRI of the ontology the module declares.
        """
        (ontology,) = self.module_graphs[module_file].subjects(RDF.type, OWL.Ontology)
        return ontology

    def imported_modules(self, *, module_file: OntologyModule) -> set[OntologyModule]:
        """
        :return: The modules read that the module imports, directly or through others.
        """
        read = {self.ontology_of(module_file=other): other for other in self.modules}
        imported: set[OntologyModule] = set()
        pending = [module_file]
        while pending:
            for iri in self.module_graphs[pending.pop()].objects(None, OWL.imports):
                if iri in read and read[iri] not in imported:
                    imported.add(read[iri])
                    pending.append(read[iri])
        return imported

    @cached_property
    def description_classes(self) -> list[URIRef]:
        """
        Every microworld class that is not a value partition, in IRI order.
        """
        return sorted(
            cls
            for cls in self.graph.subjects(RDF.type, OWL.Class)
            if self.is_microworld_term(node=cls) and cls not in self.value_partitions
        )

    # %% class hierarchy
    @cached_property
    def hierarchy_with_foundations(self) -> Graph:
        """
        The subclass statements of the modules and of the foundational ontology.
        """
        hierarchy = Graph()
        for graph in (self.graph, self.foundational_graph):
            for statement in graph.triples((None, RDFS.subClassOf, None)):
                hierarchy.add(statement)
        return hierarchy

    def is_world_class(self, *, cls: URIRef) -> bool:
        """
        :return: Whether the class's instances are facts of a world: physical objects,
            qualities or regions.
        """
        ancestors = set(
            self.hierarchy_with_foundations.transitive_objects(cls, RDFS.subClassOf)
        )
        return any(URIRef(root) in ancestors for root in WorldRange)

    def named_superclasses(self, *, cls: URIRef) -> set[URIRef]:
        """
        :return: The named classes the class is declared a subclass of, directly or as
            an operand of the intersection it is defined by.
        """
        superclasses = {
            superclass
            for superclass in self.graph.objects(cls, RDFS.subClassOf)
            if isinstance(superclass, URIRef)
        }
        for equivalent in self.graph.objects(cls, OWL.equivalentClass):
            operands = self.graph.value(equivalent, OWL.intersectionOf)
            if operands is not None:
                superclasses |= {
                    operand
                    for operand in self.graph.items(operands)
                    if isinstance(operand, URIRef)
                }
        return superclasses

    @cached_property
    def direct_bases(self) -> dict[URIRef, set[URIRef]]:
        """
        Every description class's microworld superclasses, with redundant ones removed.
        """
        declared = {
            cls: {
                superclass
                for superclass in self.named_superclasses(cls=cls)
                if superclass in self.description_classes
            }
            for cls in self.description_classes
        }
        ancestors: dict[URIRef, set[URIRef]] = {}

        def ancestors_of(cls: URIRef) -> set[URIRef]:
            """
            :return: Every class reached from the class through its declared bases.
            """
            if cls not in ancestors:
                ancestors[cls] = set()
                for base in declared[cls]:
                    ancestors[cls] |= {base} | ancestors_of(base)
            return ancestors[cls]

        return {
            cls: {
                base
                for base in bases
                if not any(base in ancestors_of(other) for other in bases)
            }
            for cls, bases in declared.items()
        }

    @cached_property
    def ancestors(self) -> dict[URIRef, set[URIRef]]:
        """
        Every description class's microworld superclasses, including itself.
        """
        result: dict[URIRef, set[URIRef]] = {}

        def ancestors_of(cls: URIRef) -> set[URIRef]:
            """
            :return: The class and every class reached from it through its bases.
            """
            if cls not in result:
                result[cls] = {cls}
                for base in self.direct_bases[cls]:
                    result[cls] |= ancestors_of(base)
            return result[cls]

        for cls in self.description_classes:
            ancestors_of(cls)
        return result

    def most_general(self, *, classes: Iterable[URIRef]) -> list[URIRef]:
        """
        :return: The classes that no other given class subsumes, in IRI order.
        """
        classes = set(classes)
        return sorted(
            cls
            for cls in classes
            if not any(
                other != cls and other in self.ancestors[cls] for other in classes
            )
        )

    def lowest_common_ancestor(self, *, classes: Iterable[URIRef]) -> URIRef | None:
        """
        :return: The single most specific class subsuming every given class, or
            ``None`` when there is no such single class.
        """
        classes = list(classes)
        if not classes:
            return None
        common = set.intersection(*(self.ancestors[cls] for cls in classes))
        most_specific = [
            cls
            for cls in common
            if not any(
                other != cls and cls in self.ancestors[other] for other in common
            )
        ]
        return most_specific[0] if len(most_specific) == 1 else None

    # %% properties
    @cached_property
    def restrictions(self) -> list[StatedRestriction]:
        """
        Every restriction a description class or a value partition is directly declared
        a subclass of.
        """
        result = []
        for cls in [*self.description_classes, *sorted(self.value_partitions)]:
            for restriction in self.graph.objects(cls, RDFS.subClassOf):
                prop = self.graph.value(restriction, OWL.onProperty)
                if prop is None:
                    continue
                filler = next(
                    (
                        value
                        for predicate in (OWL.someValuesFrom, OWL.allValuesFrom)
                        for value in self.graph.objects(restriction, predicate)
                        if isinstance(value, URIRef)
                    ),
                    None,
                )
                result.append(
                    StatedRestriction(
                        restricting_class=cls, restricted_property=prop, filler=filler
                    )
                )
        return result

    @cached_property
    def microworld_properties(self) -> list[URIRef]:
        """
        Every object and datatype property the microworld declares, in IRI order.
        """
        return sorted(
            prop
            for property_type in (OWL.ObjectProperty, OWL.DatatypeProperty)
            for prop in self.graph.subjects(RDF.type, property_type)
            if self.is_microworld_term(node=prop)
        )

    @cached_property
    def linked_properties(self) -> list[URIRef]:
        """
        Every property of a linked ontology that a description class restricts with a
        microworld filler, in IRI order.
        """
        return sorted(
            {
                stated.restricted_property
                for stated in self.restrictions
                if not self.is_microworld_term(node=stated.restricted_property)
                and stated.filler in self.description_classes
            }
        )

    @cached_property
    def field_hosts(self) -> dict[URIRef, list[URIRef]]:
        """
        The classes each described property's field is declared on.
        """
        return {prop: self.hosts(prop=prop) for prop in self.described_properties}

    def hosts(self, *, prop: URIRef) -> list[URIRef]:
        """
        :return: The classes a property's field is declared on.
        """
        domain = self.graph.value(prop, RDFS.domain)
        united = None if domain is None else self.graph.value(domain, OWL.unionOf)
        if united is not None:
            return sorted(self.graph.items(united))
        if domain is not None and self.is_microworld_term(node=domain):
            return [domain]
        if domain is not None:
            return self.most_general(
                classes=[
                    cls
                    for cls in self.description_classes
                    if domain in self.named_superclasses(cls=cls)
                ]
            )
        restricting = {
            stated.restricting_class
            for stated in self.restrictions
            if stated.restricted_property == prop
            and (
                self.is_microworld_term(node=prop)
                or stated.filler in self.description_classes
            )
        }
        if restricting & set(self.value_partitions):
            return sorted(restricting)
        if self.is_microworld_term(node=prop):
            return self.most_general(classes=restricting)
        common = self.lowest_common_ancestor(classes=restricting)
        return (
            [common] if common is not None else self.most_general(classes=restricting)
        )

    def sub_properties(self, *, prop: URIRef) -> list[URIRef]:
        """
        :return: The microworld properties declared sub-properties of the property.
        """
        return sorted(self.graph.subjects(RDFS.subPropertyOf, prop))

    def value_of(self, *, prop: URIRef) -> FieldValue:
        """
        :return: What the property's field holds: its kind, its class or enumeration,
            and its literal type.
        """
        if not self.is_microworld_term(node=prop):
            return self._linked_property_value(prop=prop)
        range_ = self.graph.value(prop, RDFS.range)
        if range_ in self.literal_types:
            return FieldValue(
                kind=ValueKind.LITERAL, literal_type=self.literal_types[range_]
            )
        if range_ in self.value_partitions:
            return FieldValue(
                kind=ValueKind.ENUMERATION, value_type=self.python_name(term=range_)
            )
        if range_ in self.description_classes and self.is_world_class(cls=range_):
            return FieldValue(kind=ValueKind.INDIVIDUAL)
        if range_ in self.description_classes:
            return FieldValue(
                kind=ValueKind.DESCRIPTION, value_type=self.python_name(term=range_)
            )
        if str(range_) in list(UnrestrictedRange):
            return FieldValue(kind=ValueKind.ENTITY)
        if str(range_) in list(IndividualRange):
            return FieldValue(kind=ValueKind.INDIVIDUAL)
        if self.sub_properties(prop=prop) and all(
            self.value_of(prop=sub_property).kind == ValueKind.DESCRIPTION
            for sub_property in self.sub_properties(prop=prop)
        ):
            return FieldValue(
                kind=ValueKind.DESCRIPTION, value_type=self.description_entity_name
            )
        return FieldValue(kind=ValueKind.CONCEPT_REFERENCE)

    def _linked_property_value(self, *, prop: URIRef) -> FieldValue:
        """
        :param prop: A property of a linked ontology that classes of our modules
            restrict.
        :return: What its field holds: individuals of a world when every filler is a
            class of world facts, else fragments of the fillers' most specific common
            class.
        """
        fillers = {
            stated.filler
            for stated in self.restrictions
            if stated.restricted_property == prop
            and stated.filler in self.description_classes
        }
        if fillers and all(self.is_world_class(cls=filler) for filler in fillers):
            return FieldValue(kind=ValueKind.INDIVIDUAL)
        common = self.lowest_common_ancestor(classes=fillers)
        return FieldValue(
            kind=ValueKind.DESCRIPTION,
            value_type=(
                self.python_name(term=common)
                if common is not None
                else self.description_entity_name
            ),
        )

    def is_functional(self, *, prop: URIRef) -> bool:
        """
        :return: Whether the microworld declares the property functional.
        """
        return (prop, RDF.type, OWL.FunctionalProperty) in self.graph

    def holds_one_value(self, *, prop: URIRef, host: URIRef) -> bool:
        """
        :return: Whether a class holds at most one value of the property: the property
            is functional, or the class or one of its ancestors allows it one value.
        """
        if self.is_functional(prop=prop):
            return True
        return any(
            self.graph.value(restriction, OWL.onProperty) == prop
            and quantifier in (Quantifier.MAXIMUM, Quantifier.EXACTLY)
            and int(count) == 1
            for cls in self.ancestors.get(host, {host})
            for restriction in self.graph.objects(cls, RDFS.subClassOf)
            if isinstance(restriction, BNode)
            for predicate, quantifier in self.cardinality_restrictions.items()
            for count in self.graph.objects(restriction, predicate)
        )

    def descriptor_module(self, *, prop: URIRef) -> OntologyModule:
        """
        :return: The module defining the property's descriptor: its own module, or for
            a linked property the earliest module declaring one of its fields.
        """
        if self.is_microworld_term(node=prop):
            return self.module_of(term=prop)
        modules = self.modules
        return min(
            (self.module_of(term=host) for host in self.field_hosts[prop]),
            key=modules.index,
        )

    def descriptor_name(self, *, prop: URIRef) -> PythonName:
        """
        :return: Where the property's descriptor class is defined.
        """
        return PythonName(
            module=self.descriptor_module(prop=prop).vocabulary_module_name,
            name=self._descriptor_class_name(prop=prop),
        )

    def _descriptor_class_name(self, *, prop: URIRef) -> str:
        """
        :param prop: A property written as a field.
        :return: The name of the descriptor class managing the property's fields: the
            property's own name with its first letter in upper case, and ``Property``.
        """
        local_name = self._local_name(term=prop)
        return f"{local_name[0].upper()}{local_name[1:]}Property"

    @cached_property
    def described_properties(self) -> list[URIRef]:
        """
        Every property written as a field, microworld properties first.
        """
        return [
            prop
            for prop in self.microworld_properties + self.linked_properties
            if prop not in self.member_properties
        ]

    @cached_property
    def member_properties(self) -> list[URIRef]:
        """
        Every microworld property stated of the members of value partitions.
        """
        return [
            prop
            for prop in self.microworld_properties
            if set(self.hosts(prop=prop)) <= set(self.value_partitions)
            and self.hosts(prop=prop)
        ]

    # %% the executed action
    @cached_property
    def field_links(self) -> dict[Node, tuple[FieldLink, ...]]:
        """
        The fields of the executed action each role or quantity is tied to, in the
        order of the kinds of tie and of the fields' IRIs.
        """
        stated = sorted(
            (
                (tied, order, str(field), kind, module_file.ontology_iri)
                for order, kind in enumerate(FieldLinkKind)
                for module_file, module_graph in self.module_graphs.items()
                for tied, field in module_graph.subject_objects(URIRef(kind))
            ),
            key=lambda entry: entry[1:3],
        )
        links: dict[Node, tuple[FieldLink, ...]] = {}
        for tied, _, field_iri, kind, ontology_iri in stated:
            links[tied] = (
                *links.get(tied, ()),
                FieldLink(
                    kind=kind,
                    field=ExecutedActionField(iri=field_iri),
                    stating_ontology_iri=ontology_iri,
                ),
            )
        return links

    @cached_property
    def excluded_fields(self) -> dict[Node, tuple[FieldExclusion, ...]]:
        """
        The fields of the executed action no description of each class describes, in
        the order of the fields' IRIs.
        """
        stated = sorted(
            (
                (described, str(field), module_file.ontology_iri)
                for module_file, module_graph in self.module_graphs.items()
                for described, field in module_graph.subject_objects(
                    URIRef(ExecutedActionTerm.EXCLUDES_FIELD)
                )
            ),
            key=lambda entry: entry[1],
        )
        exclusions: dict[Node, tuple[FieldExclusion, ...]] = {}
        for described, field_iri, ontology_iri in stated:
            exclusions[described] = (
                *exclusions.get(described, ()),
                FieldExclusion(
                    field=ExecutedActionField(iri=field_iri),
                    stating_ontology_iri=ontology_iri,
                ),
            )
        return exclusions

    @cached_property
    def executing_classes(self) -> dict[Node, tuple[ExecutedActionClass, ...]]:
        """
        The classes outside the modules stated to carry out each task, in the order
        of their IRIs.
        """
        stated = sorted(
            (
                (task, str(executing), module_file.ontology_iri)
                for module_file, module_graph in self.module_graphs.items()
                for restriction in module_graph.subjects(
                    OWL.onProperty, URIRef(ExecutedActionTerm.DEFINES_TASK)
                )
                for task in module_graph.objects(restriction, OWL.hasValue)
                for executing in module_graph.subjects(RDFS.subClassOf, restriction)
                if isinstance(executing, URIRef)
                and not self.is_microworld_term(node=executing)
            ),
            key=lambda entry: entry[1],
        )
        classes: dict[Node, tuple[ExecutedActionClass, ...]] = {}
        for task, class_iri, ontology_iri in stated:
            classes[task] = (
                *classes.get(task, ()),
                ExecutedActionClass(iri=class_iri, stating_ontology_iri=ontology_iri),
            )
        return classes

    def class_named(self, *, value_type: PythonName) -> URIRef | None:
        """
        :return: The microworld class a generated class name stands for, or ``None``
            for the vocabulary's base class.
        """
        named = [
            cls
            for cls in self.description_classes
            if self.python_name(term=cls) == value_type
        ]
        return named[0] if named else None

    def field_declaration(self, *, prop: URIRef, host: URIRef) -> FieldDeclaration:
        """
        :return: The field standing for a property on one of its host classes.
        """
        held = self.value_of(prop=prop)
        kind, value_type = held.kind, held.value_type
        if kind == ValueKind.CONCEPT_REFERENCE and any(
            stated.restricted_property == prop
            and stated.filler in self.description_classes
            for stated in self.restrictions
        ):
            raise MissingPropertyRange(property_iri=str(prop))
        range_class = (
            self.class_named(value_type=value_type)
            if kind == ValueKind.DESCRIPTION
            else None
        )
        stated_range = self.graph.value(prop, RDFS.range)
        modules = self.modules
        if kind == ValueKind.ENUMERATION and modules.index(
            self.module_of(term=stated_range)
        ) > modules.index(self.module_of(term=host)):
            range_class = stated_range
        return FieldDeclaration(
            name=self._attribute_name(term=prop),
            property_iri=str(prop),
            comment=self._property_comment(prop=prop),
            functional=self.holds_one_value(prop=prop, host=host),
            value_kind=kind,
            value_type=value_type,
            literal_type=held.literal_type,
            range_iri=str(range_class) if range_class is not None else "",
            linked_range_iri=(
                str(stated_range)
                if kind
                in (ValueKind.CONCEPT_REFERENCE, ValueKind.ENTITY, ValueKind.INDIVIDUAL)
                and stated_range is not None
                else ""
            ),
            datatype_iri=(
                str(stated_range)
                if kind == ValueKind.LITERAL and stated_range != RDFS.Literal
                else ""
            ),
        )

    def descriptor_declaration(self, *, prop: URIRef) -> DescriptorDeclaration:
        """
        :return: The descriptor class managing a property's fields.
        """
        return DescriptorDeclaration(
            property_iri=str(prop),
            python_name=self.descriptor_name(prop=prop),
            comment=self._property_comment(prop=prop),
            super_descriptors=tuple(
                self.descriptor_name(prop=superproperty)
                for superproperty in sorted(
                    self.graph.objects(prop, RDFS.subPropertyOf)
                )
                if superproperty in self.microworld_properties
                and self.value_of(prop=superproperty).kind == ValueKind.DESCRIPTION
            ),
            symmetric=(prop, RDF.type, OWL.SymmetricProperty) in self.graph,
        )

    # %% declarations
    def expression(self, *, node: Node) -> ClassExpression:
        """
        :return: The class expression an RDF node states.
        """
        if isinstance(node, URIRef):
            return NamedClass(iri=str(node))
        members = self.graph.value(node, OWL.oneOf)
        if members is not None:
            return EnumeratedClass(
                members=tuple(str(member) for member in self.graph.items(members))
            )
        operands = self.graph.value(node, OWL.intersectionOf)
        if operands is not None:
            return IntersectionOf(
                operands=tuple(
                    self.expression(node=operand)
                    for operand in self.graph.items(operands)
                )
            )
        operands = self.graph.value(node, OWL.unionOf)
        if operands is not None:
            return UnionOf(
                operands=tuple(
                    self.expression(node=operand)
                    for operand in self.graph.items(operands)
                )
            )
        complemented = self.graph.value(node, OWL.complementOf)
        if complemented is not None:
            return ComplementOf(operand=self.expression(node=complemented))
        return self.restriction(node=node)

    def restriction(self, *, node: BNode) -> PropertyRestriction:
        """
        :return: The property restriction an RDF node states.
        """
        prop = str(self.graph.value(node, OWL.onProperty))
        for predicate, quantifier in self.quantified_restrictions.items():
            filler = self.graph.value(node, predicate)
            if filler is not None:
                return PropertyRestriction(
                    property_iri=prop,
                    quantifier=quantifier,
                    filler=self.expression(node=filler),
                )
        value = self.graph.value(node, OWL.hasValue)
        if value is not None:
            return PropertyRestriction(
                property_iri=prop,
                quantifier=Quantifier.VALUE,
                value=str(value) if isinstance(value, URIRef) else value.toPython(),
            )
        on_class = self.graph.value(node, OWL.onClass)
        for predicate, quantifier in self.cardinality_restrictions.items():
            count = self.graph.value(node, predicate)
            if count is not None:
                return PropertyRestriction(
                    property_iri=prop,
                    quantifier=quantifier,
                    filler=self.expression(node=on_class)
                    if on_class is not None
                    else None,
                    cardinality=int(count),
                )
        raise UnsupportedRestriction(node=str(node))

    def class_restrictions(self, *, cls: URIRef) -> tuple[ClassExpression, ...]:
        """
        :return: The anonymous class expressions a class is declared a subclass of, in a
            stable order.
        """
        return tuple(
            sorted(
                (
                    self.expression(node=superclass)
                    for superclass in self.graph.objects(cls, RDFS.subClassOf)
                    if isinstance(superclass, BNode)
                ),
                key=repr,
            )
        )

    def definition(self, *, cls: URIRef) -> ClassExpression | None:
        """
        :return: The class expression a class is declared equivalent to, if any.
        """
        equivalent = self.graph.value(cls, OWL.equivalentClass)
        return self.expression(node=equivalent) if equivalent is not None else None

    def class_declaration(self, *, cls: URIRef) -> ClassDeclaration:
        """
        :return: The dataclass standing for a description class.
        """
        return ClassDeclaration(
            iri=str(cls),
            python_name=self.python_name(term=cls),
            comment=self.comment(term=cls),
            bases=tuple(
                self.python_name(term=base)
                for base in sorted(
                    self.direct_bases[cls],
                    key=lambda base: self._local_name(term=base),
                )
            ),
            linked_terms=tuple(
                sorted(
                    str(superclass)
                    for superclass in self.named_superclasses(cls=cls)
                    if not self.is_microworld_term(node=superclass)
                )
            ),
            restrictions=self.class_restrictions(cls=cls),
            definition=self.definition(cls=cls),
            fields=tuple(
                self.field_declaration(prop=prop, host=cls)
                for prop in self.described_properties
                if cls in self.field_hosts[prop]
            ),
            field_links=self.field_links.get(cls, ()),
            excluded_fields=self.excluded_fields.get(cls, ()),
        )

    def member_name(self, *, member: URIRef, partition: URIRef) -> str:
        """
        :return: The Python name of a value partition's member: its local name, or its
            label for a member named outside the modules.
        :raises MemberWithoutLabel: When a member named outside the modules has no
            label.
        """
        if self.is_microworld_term(node=member):
            return self._attribute_name(term=member).upper()
        label = self.graph.value(member, RDFS.label)
        if label is None:
            raise MemberWithoutLabel(member=str(member), partition=str(partition))
        return "_".join(str(label).split()).upper()

    def partition_declaration(self, *, partition: URIRef) -> ValuePartitionDeclaration:
        """
        :return: The enumeration standing for a value partition.
        """
        declaring = {
            member: module_file
            for module_file, members in self.declared_members.get(partition, {}).items()
            for member in members
        }
        return ValuePartitionDeclaration(
            iri=str(partition),
            python_name=self.python_name(term=partition),
            comment=self.comment(term=partition),
            members=tuple(
                MemberDeclaration(
                    iri=str(member),
                    name=self.member_name(member=member, partition=partition),
                    comment=self.comment(term=member),
                    declaring_ontology_iri=(
                        declaring[member].ontology_iri if member in declaring else None
                    ),
                )
                for member in self.value_partitions[partition]
            ),
            member_properties=tuple(
                self.member_property_declaration(prop=prop, partition=partition)
                for prop in self.member_properties
                if partition in self.hosts(prop=prop)
            ),
            is_open=partition in self.open_partitions,
            field_links=tuple(
                MemberFieldLinks(
                    member=self.member_name(member=member, partition=partition),
                    field_links=self.field_links[member],
                )
                for member in self.value_partitions[partition]
                if member in self.field_links
            ),
            executing_classes=tuple(
                MemberExecutingClasses(
                    member=self.member_name(member=member, partition=partition),
                    executing_classes=self.executing_classes[member],
                )
                for member in self.value_partitions[partition]
                if member in self.executing_classes
            ),
        )

    def member_property_declaration(
        self, *, prop: URIRef, partition: URIRef
    ) -> MemberPropertyDeclaration:
        """
        :return: The enumeration property standing for a property of a partition's
            members.
        """
        return MemberPropertyDeclaration(
            name=self._attribute_name(term=prop),
            property_iri=str(prop),
            comment=self.comment(term=prop),
            value_type=self.member_value_type(prop=prop),
            values=tuple(
                MemberValue(
                    member=self.member_name(member=member, partition=partition),
                    values=self.member_values(member=member, prop=prop),
                )
                for member in self.value_partitions[partition]
            ),
            functional=(prop, RDF.type, OWL.FunctionalProperty) in self.graph,
        )

    def member_value_type(self, *, prop: URIRef) -> PythonName:
        """
        :return: The Python type of one value of a property of a partition's members:
            a literal type, or the enumeration of the partition the property ranges
            over.
        """
        range_ = self.graph.value(prop, RDFS.range)
        if range_ in self.literal_types:
            return PythonName(module="", name=self.literal_types[range_])
        return self.python_name(term=range_)

    def member_values(self, *, member: URIRef, prop: URIRef) -> tuple[PythonName, ...]:
        """
        :return: The values the ontology states of a member for a property, each as it
            is written in Python: literals in their own order, members of another
            partition in that partition's order.
        """
        range_ = self.graph.value(prop, RDFS.range)
        if range_ in self.literal_types:
            return tuple(
                PythonName(module="", name=repr(value.toPython()))
                for value in sorted(self.graph.objects(member, prop))
            )
        enumeration = self.python_name(term=range_)
        return tuple(
            PythonName(
                module=enumeration.module,
                name=f"{enumeration.name}.{self.member_name(member=value, partition=range_)}",
            )
            for value in self.value_partitions[range_]
            if (member, prop, value) in self.graph
        )

    def ordered_classes(self, *, module_file: OntologyModule) -> list[URIRef]:
        """
        :return: The module's description classes, every class after its bases.
        """
        in_module = [
            cls
            for cls in self.description_classes
            if self.module_of(term=cls) == module_file
        ]
        ordered: list[URIRef] = []

        def place(cls: URIRef) -> None:
            """
            Places the class after the bases it has in the module.
            """
            if cls in ordered:
                return
            for base in sorted(self.direct_bases[cls]):
                if base in in_module:
                    place(base)
            ordered.append(cls)

        for cls in in_module:
            place(cls)
        return ordered

    def ordered_descriptors(self, *, module_file: OntologyModule) -> list[URIRef]:
        """
        :return: The properties whose descriptors the module defines, every property
            after its super-properties.
        """
        in_module = [
            prop
            for prop in self.described_properties
            if self.value_of(prop=prop).kind == ValueKind.DESCRIPTION
            and self.descriptor_module(prop=prop) == module_file
        ]
        ordered: list[URIRef] = []

        def place(prop: URIRef) -> None:
            """
            Places the property after the super-properties it has in the module.
            """
            if prop in ordered:
                return
            for superproperty in sorted(self.graph.objects(prop, RDFS.subPropertyOf)):
                if superproperty in in_module:
                    place(superproperty)
            ordered.append(prop)

        for prop in in_module:
            place(prop)
        return ordered

    def module_declaration(self, *, module_file: OntologyModule) -> ModuleDeclaration:
        """
        :return: Everything the module's generated vocabulary module defines.
        """
        self.verify_unique_names()
        graph = self.module_graphs[module_file]
        return ModuleDeclaration(
            name=module_file.vocabulary_module_name,
            source_file=module_file.path.name,
            comment=str(
                graph.value(self.ontology_of(module_file=module_file), RDFS.comment)
                or ""
            ),
            value_partitions=[
                self.partition_declaration(partition=cls)
                for cls in sorted(self.value_partitions)
                if self.module_of(term=cls) == module_file
            ],
            classes=[
                self.class_declaration(cls=cls)
                for cls in self.ordered_classes(module_file=module_file)
            ],
            descriptors=[
                self.descriptor_declaration(prop=prop)
                for prop in self.ordered_descriptors(module_file=module_file)
            ],
            attachments=self.attachments(module_file=module_file),
            later_modules=tuple(
                later.vocabulary_module_name
                for later in self.modules[self.modules.index(module_file) + 1 :]
            ),
        )

    def attachments(
        self, *, module_file: OntologyModule
    ) -> list[AttachmentDeclaration]:
        """
        :return: The descriptor attachments the module makes: those whose field's
            class and descriptor are both visible first from this module.
        """
        modules = self.modules
        return [
            AttachmentDeclaration(
                host=self.python_name(term=host),
                field_name=self._attribute_name(term=prop),
                descriptor=self.descriptor_name(prop=prop),
            )
            for prop in self.described_properties
            if self.value_of(prop=prop).kind == ValueKind.DESCRIPTION
            for host in self.field_hosts[prop]
            if max(
                modules.index(self.module_of(term=host)),
                modules.index(self.descriptor_module(prop=prop)),
            )
            == modules.index(module_file)
        ]

    def verify_unique_names(self) -> None:
        """
        Refuse ontology terms that would be written as Python definitions of the same
        name in one module, since the later one would silently replace the earlier.
        """
        terms_by_name: dict[PythonName, list[str]] = {}
        for cls in [*self.description_classes, *sorted(self.value_partitions)]:
            terms_by_name.setdefault(self.python_name(term=cls), []).append(str(cls))
        for prop in self.described_properties:
            if self.value_of(prop=prop).kind == ValueKind.DESCRIPTION:
                terms_by_name.setdefault(self.descriptor_name(prop=prop), []).append(
                    str(prop)
                )
        conflicts = {
            f"{name.module}.{name.name}": iris
            for name, iris in terms_by_name.items()
            if len(iris) > 1
        }
        if conflicts:
            raise ConflictingPythonNames(conflicts=conflicts)
