"""
What a generated vocabulary class records about the ontology term it stands for: a class
carries its ontology class, and a field its ontology property, so every value can be
written back as the ontology term it instantiates.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_field_descriptor import DataclassFieldDescriptorOwner
from krrood.patterns.field_metadata import FieldMetadata

from llm_reasoner.ontology.vocabulary.exceptions import (
    PartitionMemberWithoutDeclaringOntology,
)
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor


# %% naming
@dataclass(frozen=True, kw_only=True)
class TermName:
    """
    The names a term of an ontology goes by, read off its IRI.
    """

    iri: str
    """
    The IRI of the term.
    """

    @classproperty
    def word_boundary(cls) -> re.Pattern[str]:
        """
        Matches the position between two words of a name written in mixed case.
        """
        return re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

    @property
    def local_name(self) -> str:
        """
        The part of the IRI after its namespace.
        """
        return re.split(r"[#/]", self.iri)[-1]

    @property
    def python_attribute_name(self) -> str:
        """
        The name of the field or enumeration property standing for the term: its local
        name in lower case with underscores between words.
        """
        return self.word_boundary.sub("_", self.local_name).lower()


# %% class expressions
@dataclass(frozen=True, kw_only=True)
class ClassExpression(ABC):
    """
    An OWL class expression, kept as data so it can be checked against instances.
    """


@dataclass(frozen=True, kw_only=True)
class NamedClass(ClassExpression):
    """
    A class named by its IRI, in our modules or in a linked ontology.
    """

    iri: str
    """
    The IRI of the class.
    """


@dataclass(frozen=True, kw_only=True)
class EnumeratedClass(ClassExpression):
    """
    The class whose members are exactly the listed individuals.
    """

    members: tuple[str, ...]
    """
    The IRIs of the members.
    """


@dataclass(frozen=True, kw_only=True)
class IntersectionOf(ClassExpression):
    """
    The class of what belongs to every operand.
    """

    operands: tuple[ClassExpression, ...]
    """
    The intersected class expressions.
    """


@dataclass(frozen=True, kw_only=True)
class UnionOf(ClassExpression):
    """
    The class of what belongs to at least one operand.
    """

    operands: tuple[ClassExpression, ...]
    """
    The united class expressions.
    """


@dataclass(frozen=True, kw_only=True)
class ComplementOf(ClassExpression):
    """
    The class of what does not belong to the operand.
    """

    operand: ClassExpression
    """
    The complemented class expression.
    """


class Quantifier(StrEnum):
    """
    How a property restriction constrains the values of its property.
    """

    SOME = "some"
    """
    At least one value belongs to the filler.
    """

    ONLY = "only"
    """
    Every value belongs to the filler.
    """

    VALUE = "value"
    """
    The given value is among the values.
    """

    MINIMUM = "minimum"
    """
    At least the given number of values belong to the filler.
    """

    MAXIMUM = "maximum"
    """
    At most the given number of values belong to the filler.
    """

    EXACTLY = "exactly"
    """
    Exactly the given number of values belong to the filler.
    """

    @property
    def holds_without_values(self) -> bool:
        """
        Whether a restriction with this quantifier holds of what has no value of its
        property, whatever its filler and cardinality.
        """
        return self in (Quantifier.ONLY, Quantifier.MAXIMUM)


@dataclass(frozen=True, kw_only=True)
class PropertyRestriction(ClassExpression):
    """
    The class of what has values of one property that meet a condition.
    """

    property_iri: str
    """
    The IRI of the restricted property.
    """

    quantifier: Quantifier
    """
    How the values are constrained.
    """

    filler: ClassExpression | None = None
    """
    The class the values must belong to, when the restriction names one.
    """

    value: str | bool | float | int | None = None
    """
    The required value of a value restriction: an IRI or a literal.
    """

    cardinality: int | None = None
    """
    The number of values of a cardinality restriction.
    """


# %% the executed action
class FieldLinkKind(StrEnum):
    """
    The ways a profile ties a role or a quantity to a field of the executed action, each
    by the IRI of the property stating it.
    """

    GIVES_VALUE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#givesValueFor"
    )
    """
    The field takes the quantity's value.
    """

    FILLED_BY_VALUE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#filledByValueOf"
    )
    """
    The field's value fills the role.
    """

    FILLED_BY_OBJECT = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#filledByObjectOf"
    )
    """
    The field's value is a grasp, and the object offering that grasp fills the role.
    """


class ExecutedActionTerm(StrEnum):
    """
    The properties stating what a class of executed action carries out and which of
    its fields a description leaves aside, each by its IRI.
    """

    EXCLUDES_FIELD = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#excludesField"
    )
    """
    A field of the executed action no description of the kind describes.
    """

    DEFINES_TASK = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask"
    """
    The task an action of a class carries out.
    """


@dataclass(frozen=True, kw_only=True)
class ExecutedActionField:
    """
    A field of a class of executed action, named by the IRI of its property.
    """

    iri: str
    """
    The IRI of the field's property.
    """

    @property
    def local_name(self) -> str:
        """
        The last part of the IRI, which names the field within its ontology.
        """
        return TermName(iri=self.iri).local_name

    @property
    def python_field_name(self) -> str:
        """
        The name of the field on the class of the executed action, by the rule the
        ontologies of the Python classes are written with: ``hasTiltAngle`` names
        ``tilt_angle``.
        """
        return TermName(iri=self.iri).python_attribute_name.removeprefix("has_")


@dataclass(frozen=True, kw_only=True)
class FieldLink:
    """
    A tie between a role or a quantity and a field of the executed action.
    """

    kind: FieldLinkKind
    """
    How the field and the role or quantity belong together.
    """

    field: ExecutedActionField
    """
    The field of the executed action.
    """

    stating_ontology_iri: str
    """
    The IRI of the ontology stating the tie.
    """


@dataclass(frozen=True, kw_only=True)
class FieldExclusion:
    """
    A field of the executed action that no description of a class describes, because
    the executing system chooses its value.
    """

    field: ExecutedActionField
    """
    The field left aside.
    """

    stating_ontology_iri: str
    """
    The IRI of the ontology stating that the field is left aside.
    """


@dataclass(frozen=True, kw_only=True)
class ExecutedActionClass:
    """
    A class of executed action outside the vocabulary that carries out a task.
    """

    iri: str
    """
    The IRI of the class.
    """

    stating_ontology_iri: str
    """
    The IRI of the ontology stating which task the class carries out.
    """

    @property
    def local_name(self) -> str:
        """
        The last part of the IRI, which is the name of the Python class.
        """
        return TermName(iri=self.iri).local_name


# %% ontology terms
@dataclass(frozen=True, kw_only=True)
class ClassTerm:
    """
    The ontology class a generated class stands for.
    """

    iri: str
    """
    The IRI of the ontology class.
    """

    linked_terms: tuple[str, ...] = ()
    """
    The IRIs of the classes of linked ontologies the ontology class specialises.
    """

    restrictions: tuple[ClassExpression, ...] = ()
    """
    The class expressions every instance must belong to, besides its named
    superclasses.
    """

    definition: ClassExpression | None = None
    """
    The class expression the class is equivalent to, when the ontology defines it.
    """

    field_links: tuple[FieldLink, ...] = ()
    """
    The fields of the executed action the class, when it is a role, is filled through.
    """

    excluded_fields: tuple[FieldExclusion, ...] = ()
    """
    The fields of the executed action no description of the class describes.
    """


@dataclass(kw_only=True)
class PropertyTerm(FieldMetadata):
    """
    The ontology property a generated field stands for.
    """

    iri: str = ""
    """
    The IRI of the ontology property.
    """

    functional: bool = False
    """
    Whether the field's class allows the property at most one value, so the field holds
    one value.
    """

    range_iri: str = ""
    """
    The IRI of the vocabulary class the property's values belong to, when they are
    fragments, or members of an enumeration generated in a later module than the field.
    """

    linked_range_iri: str = ""
    """
    The IRI of the class of a linked ontology the property's values are instances of,
    when they are concepts.
    """

    datatype_iri: str = ""
    """
    The IRI of the XML Schema datatype of the property's values, when they are
    literals.
    """


class OpenValuePartition(StrEnum):
    """
    Base of every enumeration standing for an open value partition, a class whose
    members any ontology module may declare.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        The IRI of the ontology stating that the member belongs to the partition.

        :raises PartitionMemberWithoutDeclaringOntology: When the partition does not
            say, which no generated partition does.
        """
        raise PartitionMemberWithoutDeclaringOntology(
            partition_name=type(self).__name__, member_name=self._name_
        )


@dataclass(frozen=True, kw_only=True)
class ConceptReference:
    """
    An instance of a class the vocabulary does not compile, such as a class of a linked
    ontology, named by its class.
    """

    iri: str
    """
    The IRI of the class.
    """


@dataclass(frozen=True, kw_only=True)
class ExternalIndividual:
    """
    A named individual outside the knowledge, such as an individual of a world, named by
    the IRI its own ontology gives it.
    """

    iri: str
    """
    The IRI of the individual.
    """


# %% description entities
@dataclass(eq=False, kw_only=True)
class DescriptionEntity(DataclassFieldDescriptorOwner, ABC):
    """
    Base of every generated vocabulary class: a description-level entity, such as a
    phase concept or an event type, never an occurrence.
    """

    label: str = ""
    """
    A human-readable name for the entity.
    """

    @classproperty
    @abstractmethod
    def term(cls) -> ClassTerm:
        """
        The ontology class the class stands for.
        """

    @classmethod
    def infers(cls, *, field_name: str) -> bool:
        """
        :param field_name: The name of a field of the class.
        :return: Whether the field takes its values from its sub-properties, so that it
            is never stated: the class also holds a field standing for a property
            specialising the field's property.
        """
        descriptor = ObjectPropertyDescriptor.descriptor_managing(
            owner=cls, field_name=field_name
        )
        return descriptor is not None and bool(
            descriptor.sub_property_descriptors(owner=cls)
        )
