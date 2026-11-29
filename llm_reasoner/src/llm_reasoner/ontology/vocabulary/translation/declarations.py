"""
What the reader finds in the ontology, in the form the vocabulary modules are written
from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ExecutedActionClass,
    FieldExclusion,
    FieldLink,
)


# %% value kinds
class ValueKind(StrEnum):
    """
    What a field holds, which decides how it is typed and whether krrood manages it.
    """

    DESCRIPTION = "description"
    """
    An instance of a generated vocabulary class, managed by a property descriptor.
    """

    ENUMERATION = "enumeration"
    """
    A member of a generated value-partition enumeration.
    """

    CONCEPT_REFERENCE = "concept_reference"
    """
    A term of an ontology the vocabulary does not compile, such as a DUL concept.
    """

    LITERAL = "literal"
    """
    A number, a truth value or a text.
    """

    ENTITY = "entity"
    """
    Anything: a fragment of the description, or a term of an ontology the vocabulary
    does not compile.
    """

    INDIVIDUAL = "individual"
    """
    A named individual outside the knowledge, such as an action executed in a world.
    """


# %% names
@dataclass(frozen=True, kw_only=True)
class PythonName:
    """
    Where a generated class or enumeration is defined.
    """

    module: str
    """
    The name of the generated module that defines it, such as ``core``, or an empty
    string for a name every generated module imports directly.
    """

    name: str
    """
    The name of the class or enumeration.
    """

    def reference_from(self, *, module: str) -> str:
        """
        :return: How code in the given generated module refers to it.
        """
        if self.module in ("", module):
            return self.name
        return f"{self.module}.{self.name}"


# %% value partitions
@dataclass(frozen=True, kw_only=True)
class MemberDeclaration:
    """
    One member of a value partition.
    """

    iri: str
    """
    The IRI of the member individual.
    """

    name: str
    """
    The enumeration member name.
    """

    comment: str
    """
    The member's definition.
    """

    declaring_ontology_iri: str | None = None
    """
    The IRI of the ontology stating that the member belongs to an open value partition,
    or ``None`` for a member of a partition defined by enumerating its members.
    """


@dataclass(frozen=True, kw_only=True)
class MemberValue:
    """
    The values a member property takes for one member.
    """

    member: str
    """
    The enumeration member name.
    """

    values: tuple[PythonName, ...]
    """
    The values the property takes, each as it is written in Python: a literal, or a
    member of another enumeration as its enumeration and member name.
    """


@dataclass(frozen=True, kw_only=True)
class MemberPropertyDeclaration:
    """
    A property stated of the members of a value partition, written as a property of the
    enumeration: the one value of a functional property, every value of any other.
    """

    name: str
    """
    The property name.
    """

    property_iri: str
    """
    The IRI of the ontology property.
    """

    comment: str
    """
    The property's definition.
    """

    value_type: PythonName
    """
    The enumeration of the values.
    """

    values: tuple[MemberValue, ...]
    """
    The values of every member, in member order.
    """

    functional: bool = True
    """
    Whether every member takes at most one value.
    """

    @property
    def is_stated_of_every_member(self) -> bool:
        """
        Whether every member takes a value of the property.
        """
        return all(value.values for value in self.values)


@dataclass(frozen=True, kw_only=True)
class MemberFieldLinks:
    """
    The fields of the executed action one member of a value partition is tied to.
    """

    member: str
    """
    The enumeration member name.
    """

    field_links: tuple[FieldLink, ...]
    """
    The ties, in the order of their kinds and of the fields' IRIs.
    """


@dataclass(frozen=True, kw_only=True)
class MemberExecutingClasses:
    """
    The classes of executed action that carry out one member of a value partition.
    """

    member: str
    """
    The enumeration member name.
    """

    executing_classes: tuple[ExecutedActionClass, ...]
    """
    The classes, in the order of their IRIs.
    """


@dataclass(frozen=True, kw_only=True)
class ValuePartitionDeclaration:
    """
    A class whose members are named individuals, written as an enumeration.
    """

    iri: str
    """
    The IRI of the value-partition class.
    """

    python_name: PythonName
    """
    Where the enumeration is defined.
    """

    comment: str
    """
    The partition's definition.
    """

    members: tuple[MemberDeclaration, ...]
    """
    The members, in the order the ontology lists them.
    """

    member_properties: tuple[MemberPropertyDeclaration, ...] = ()
    """
    The properties stated of every member.
    """

    is_open: bool = False
    """
    Whether any module may declare members, rather than an enumeration listing them.
    """

    field_links: tuple[MemberFieldLinks, ...] = ()
    """
    The ties to fields of the executed action, of every member that has one.
    """

    executing_classes: tuple[MemberExecutingClasses, ...] = ()
    """
    The classes of executed action carrying out a member, of every member one does.
    """


# %% properties
@dataclass(frozen=True, kw_only=True)
class DescriptorDeclaration:
    """
    The krrood property descriptor class written for one ontology property.
    """

    property_iri: str
    """
    The IRI of the ontology property.
    """

    python_name: PythonName
    """
    Where the descriptor class is defined.
    """

    comment: str
    """
    The property's definition.
    """

    super_descriptors: tuple[PythonName, ...] = ()
    """
    The descriptor classes of the microworld super-properties it specialises.
    """

    symmetric: bool = False
    """
    Whether the property is symmetric, so each relation holds in the other
    direction as well.
    """


@dataclass(frozen=True, kw_only=True)
class FieldDeclaration:
    """
    One field of a generated class, standing for an ontology property.
    """

    name: str
    """
    The field name.
    """

    property_iri: str
    """
    The IRI of the ontology property.
    """

    comment: str
    """
    The property's definition.
    """

    functional: bool
    """
    Whether the field holds one value rather than a list.
    """

    value_kind: ValueKind
    """
    What the field holds.
    """

    value_type: PythonName | None = None
    """
    The class or enumeration of the values, when they are not concept references or
    literals.
    """

    literal_type: str = ""
    """
    The Python type of a literal value, such as ``float``.
    """

    range_iri: str = ""
    """
    The IRI of the class the values belong to, when they are fragments of a class of
    the microworld; ``value_type`` names a superclass of it when the class is generated
    in a later module.
    """

    linked_range_iri: str = ""
    """
    The IRI of the class of a linked ontology the values are instances of, when they
    may be concepts and the property states a range.
    """

    datatype_iri: str = ""
    """
    The IRI of the XML Schema datatype of the values, when they are literals of one
    datatype.
    """


@dataclass(frozen=True, kw_only=True)
class AttachmentDeclaration:
    """
    The attachment of a property descriptor to the field it manages.
    """

    host: PythonName
    """
    The class declaring the field.
    """

    field_name: str
    """
    The name of the field.
    """

    descriptor: PythonName
    """
    The descriptor class managing the field.
    """


# %% classes
@dataclass(frozen=True, kw_only=True)
class ClassDeclaration:
    """
    One ontology class, written as a dataclass.
    """

    iri: str
    """
    The IRI of the ontology class.
    """

    python_name: PythonName
    """
    Where the class is defined.
    """

    comment: str
    """
    The class's definition.
    """

    bases: tuple[PythonName, ...]
    """
    The microworld superclasses, or none when the class has no microworld superclass.
    """

    linked_terms: tuple[str, ...]
    """
    The IRIs of the classes of linked ontologies the class specialises.
    """

    restrictions: tuple[ClassExpression, ...] = ()
    """
    The anonymous class expressions the class is declared a subclass of.
    """

    definition: ClassExpression | None = None
    """
    The class expression the class is declared equivalent to, if any.
    """

    fields: tuple[FieldDeclaration, ...] = ()
    """
    The fields the class introduces; inherited fields are declared on its bases.
    """

    field_links: tuple[FieldLink, ...] = ()
    """
    The fields of the executed action the class is filled through, when it is a role.
    """

    excluded_fields: tuple[FieldExclusion, ...] = ()
    """
    The fields of the executed action no description of the class describes.
    """


# %% modules
@dataclass(kw_only=True)
class ModuleDeclaration:
    """
    Everything one generated module defines.
    """

    name: str
    """
    The module name, such as ``object_dynamics``.
    """

    source_file: str
    """
    The name of the ontology file the module is generated from.
    """

    comment: str
    """
    The ontology module's description.
    """

    value_partitions: list[ValuePartitionDeclaration] = field(default_factory=list)
    """
    The enumerations, in ontology order.
    """

    classes: list[ClassDeclaration] = field(default_factory=list)
    """
    The dataclasses, every class after its bases.
    """

    descriptors: list[DescriptorDeclaration] = field(default_factory=list)
    """
    The property descriptor classes, every class after its super-properties.
    """

    attachments: list[AttachmentDeclaration] = field(default_factory=list)
    """
    The descriptors attached to fields, once the module sees both the field's class and
    the descriptor.
    """

    later_modules: tuple[str, ...] = ()
    """
    The generated modules read after this one. They import this module, so it names
    their classes in annotations only.
    """

    @property
    def referenced_modules(self) -> list[str]:
        """
        :return: The other generated modules whose classes, enumerations or descriptors
            this module refers to, in name order.
        """
        names = [
            *(base for cls in self.classes for base in cls.bases),
            *(
                name
                for cls in self.classes
                for declared in cls.fields
                for name in (declared.value_type,)
                if name is not None
            ),
            *(
                superclass
                for descriptor in self.descriptors
                for superclass in descriptor.super_descriptors
            ),
            *(
                member_property.value_type
                for partition in self.value_partitions
                for member_property in partition.member_properties
            ),
            *(
                name
                for attachment in self.attachments
                for name in (attachment.host, attachment.descriptor)
            ),
        ]
        return sorted({name.module for name in names} - {self.name, ""})

    @property
    def imported_modules(self) -> list[str]:
        """
        :return: The referenced modules read before this one, in name order.
        """
        return [
            name for name in self.referenced_modules if name not in self.later_modules
        ]

    @property
    def annotation_only_modules(self) -> list[str]:
        """
        :return: The referenced modules read after this one, in name order.
        """
        return [name for name in self.referenced_modules if name in self.later_modules]
