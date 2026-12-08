"""
Finding the generated Python counterparts of the IRIs the ontologies name: the class or
enumeration of a term, the member of an individual, and the values a class entails.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import StrEnum
from functools import cached_property
from operator import attrgetter
from types import ModuleType

from krrood.class_diagrams.class_diagram import WrappedClass
from typing_extensions import Any, Sequence, get_args

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.ontology.files import OntologyRegistry, ShippedOntology
from llm_reasoner.ontology.vocabulary.linked import LinkedClassHierarchy
from llm_reasoner.ontology.vocabulary.modules import OntologyModule, OntologyModules
from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ConceptReference,
    DescriptionEntity,
    ExternalIndividual,
    IntersectionOf,
    NamedClass,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    TermName,
)


# %% the vocabulary
@dataclass(kw_only=True)
class Vocabulary:
    """
    The generated classes, enumerations and fields, looked up by the IRIs they stand
    for.
    """

    modules: OntologyModules
    """
    The ontology modules the vocabulary was generated from.
    """

    value_types_by_class: dict[type, dict[str, type]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The type each field of a generated class is declared to hold, by the class and the
    field's name, for the classes asked about so far.
    """

    @classmethod
    def from_shipped_ontologies(cls) -> Vocabulary:
        """
        :return: The vocabulary generated from the ontologies the package ships.
        """
        return cls(
            modules=OntologyModules(registry=OntologyRegistry.from_shipped_files())
        )

    @cached_property
    def python_modules(self) -> dict[OntologyModule, ModuleType]:
        """
        The generated Python module of every ontology module, in dependency order.
        """
        return {
            module: module.vocabulary_module
            for module in self.modules.in_dependency_order
        }

    @cached_property
    def hierarchy(self) -> LinkedClassHierarchy:
        """
        The told class hierarchy a concept's class is placed in.
        """
        return LinkedClassHierarchy.from_graph(graph=self.modules.graph)

    # %% classes, enumerations and members
    def python_module_declaring(self, *, iri: str) -> ModuleType | None:
        """
        :param iri: The IRI of a term.
        :return: The generated module of the ontology module declaring the term, or
            ``None`` for a term of a linked ontology.
        """
        module = self.modules.module_declaring(iri=iri)
        return None if module is None else self.python_modules[module]

    def module_defining(self, *, python_type: type) -> OntologyModule | None:
        """
        :param python_type: A class or an enumeration.
        :return: The ontology module the type was generated from, ``None`` for a type
            generated from no module.
        """
        return next(
            (
                module
                for module, python_module in self.python_modules.items()
                if python_type.__module__ == python_module.__name__
            ),
            None,
        )

    def definition_named(self, *, iri: str) -> type | None:
        """
        :param iri: The IRI of a class.
        :return: The generated class or enumeration standing for a class of our
            modules, or ``None`` for a class of a linked ontology.
        """
        python_module = self.python_module_declaring(iri=iri)
        if python_module is None:
            return None
        return vars(python_module)[TermName(iri=iri).local_name]

    @cached_property
    def members(self) -> dict[str, StrEnum]:
        """
        Every generated enumeration member, by the IRI of the individual it stands for.
        """
        return {
            member.value: member
            for python_module in self.python_modules.values()
            for definition in vars(python_module).values()
            if isinstance(definition, type) and issubclass(definition, StrEnum)
            for member in definition
        }

    @cached_property
    def classes(self) -> list[type[DescriptionEntity]]:
        """
        Every generated class, in the order the modules define them.
        """
        return [
            definition
            for python_module in self.python_modules.values()
            for definition in vars(python_module).values()
            if isinstance(definition, type)
            and issubclass(definition, DescriptionEntity)
            and definition.__module__ == python_module.__name__
        ]

    @cached_property
    def defined_classes(self) -> list[type[DescriptionEntity]]:
        """
        Every generated class whose ontology class is defined by a class expression.
        """
        return [
            generated
            for generated in self.classes
            if generated.term.definition is not None
        ]

    @cached_property
    def shared_class_names(self) -> frozenset[str]:
        """
        The names more than one generated class has, each in a module of its own.
        """
        names = [generated.__name__ for generated in self.classes]
        return frozenset(name for name in names if names.count(name) > 1)

    def written_name(self, *, python_type: type[DescriptionEntity]) -> str:
        """
        :param python_type: A generated class.
        :return: The name the class is written by where classes are named without their
            modules: its own name, preceded by its module's name and a dot when another
            generated class shares it.
        """
        name = python_type.__name__
        if name not in self.shared_class_names:
            return name
        return f"{python_type.__module__.rsplit('.', 1)[-1]}.{name}"

    def shared_role_name(self, *, role: DescriptionEntity) -> str:
        """
        :param role: A role of a kind of action.
        :return: The name of the role shared across kinds of action that the role is,
            which participants are looked up by; the name of the role's own class when
            it is no shared role.
        """
        shared = next(
            (
                cls
                for cls in type(role).__mro__
                if self._is_declared_by(
                    python_type=cls, ontology_iri=ShippedOntology.PARTICIPANTS_RELATIONS
                )
            ),
            type(role),
        )
        return self.written_name(python_type=shared)

    def class_named(self, *, name: str) -> type[DescriptionEntity] | None:
        """
        :param name: The name of a generated class.
        :return: The generated class of that name, ``None`` when there is none.
        """
        return next(
            (generated for generated in self.classes if generated.__name__ == name),
            None,
        )

    def partition_named(self, *, name: str) -> type[OpenValuePartition] | None:
        """
        :param name: The name of a generated open value partition.
        :return: The value partition of that name, ``None`` when there is none.
        """
        return next(
            (
                type(member)
                for member in self.members.values()
                if isinstance(member, OpenValuePartition)
                and type(member).__name__ == name
            ),
            None,
        )

    @staticmethod
    def field_meanings(*, python_type: type[DescriptionEntity]) -> dict[str, str]:
        """
        :param python_type: A generated class.
        :return: The docstrings of the class's fields, by field name, a more specific
            class's docstring replacing a more general one's.
        """
        meanings: dict[str, str] = {}
        for owner in reversed(python_type.__mro__):
            if isinstance(owner, type) and issubclass(owner, DescriptionEntity):
                meanings.update(
                    AttributeDocstrings(described_class=owner).by_attribute_name()
                )
        return meanings

    # %% the values of fields
    def declared_value_types(
        self, *, owner: type[DescriptionEntity]
    ) -> dict[str, type]:
        """
        :param owner: A generated class.
        :return: The type each field of the class is declared to hold, by field name.
        """
        if owner not in self.value_types_by_class:
            # A field typed by a class of another generated module is resolved among
            # the modules loaded, so every generated module is loaded first.
            _ = self.python_modules
            self.value_types_by_class[owner] = {
                wrapped.field.name: wrapped.type_endpoint
                for wrapped in WrappedClass(clazz=owner).fields
            }
        return self.value_types_by_class[owner]

    @staticmethod
    def admits_concepts(*, value_type: Any) -> bool:
        """
        :param value_type: The type one value of a field is declared to hold.
        :return: Whether the field may hold a concept of an ontology the vocabulary
            does not compile, alone or beside fragments of the description.
        """
        return value_type is ConceptReference or ConceptReference in get_args(
            value_type
        )

    @staticmethod
    def admits_individuals(*, value_type: Any) -> bool:
        """
        :param value_type: The type one value of a field is declared to hold.
        :return: Whether the field may hold a named individual outside the knowledge,
            such as an individual of a world.
        """
        return value_type is ExternalIndividual or ExternalIndividual in get_args(
            value_type
        )

    def field_value_type(
        self, *, owner: type[DescriptionEntity], name: str, annotated: type
    ) -> type:
        """
        :param owner: A generated class.
        :param name: The name of one of its fields.
        :param annotated: The type the field is annotated with.
        :return: The class the field's values belong to: the range its ontology
            property records, or else the annotated type.
        """
        term = PropertyTerm.of_field(clazz=owner, field_name=name)
        if term is None or not term.range_iri:
            return annotated
        return self.definition_named(iri=term.range_iri)

    def held_by_field(
        self, *, owner: type[DescriptionEntity], name: str, value: Any
    ) -> Any:
        """
        :param owner: A generated class.
        :param name: The name of one of its fields.
        :param value: A value for the field.
        :return: The value as the field holds it: an enumeration member becomes the
            member of the field's own enumeration standing for the same individual, since
            several enumerations may list one individual; any other value is unchanged.
        """
        enumeration = self.declared_value_types(owner=owner).get(name)
        if not (
            isinstance(value, StrEnum)
            and isinstance(enumeration, type)
            and issubclass(enumeration, StrEnum)
        ):
            return value
        return next(
            (member for member in enumeration if member.value == value.value), value
        )

    # %% what a class entails
    def entailed_values(
        self, *, python_type: type[DescriptionEntity]
    ) -> dict[str, Any]:
        """
        :param python_type: A generated class.
        :return: The values every instance of the class has because its classes say so,
            through restrictions they state or are defined by, by field name. A more
            specific class decides a field before a more general one.
        """
        value_types = self.declared_value_types(owner=python_type)
        entailed: dict[str, Any] = {}
        for owner in python_type.__mro__:
            if not (isinstance(owner, type) and issubclass(owner, DescriptionEntity)):
                continue
            if owner is DescriptionEntity:
                continue
            for name, value in self._values_stated_by(
                owner=owner, value_types=value_types
            ).items():
                entailed.setdefault(name, value)
        return entailed

    def own_entailed_value(
        self, *, python_type: type[DescriptionEntity], field_name: str
    ) -> Any:
        """
        :param python_type: A generated class.
        :param field_name: The name of one of its fields.
        :return: The value the class's own ontology class gives the field of every
            instance; ``None`` when only its more general classes state one, or none.
        """
        return self._values_stated_by(
            owner=python_type,
            value_types=self.declared_value_types(owner=python_type),
        ).get(field_name)

    def _values_stated_by(
        self, *, owner: type[DescriptionEntity], value_types: dict[str, Any]
    ) -> dict[str, Any]:
        """
        :param owner: A generated class.
        :param value_types: The type each field asked about is declared to hold.
        :return: The values the restrictions of the class's own ontology class give
            those fields, by field name; the first restriction decides a field.
        """
        stated: dict[str, Any] = {}
        for restriction in self._stated_restrictions(owner=owner):
            name = TermName(iri=restriction.property_iri).python_attribute_name
            if name not in value_types:
                continue
            value = self.restricted_value(
                restriction=restriction, value_type=value_types[name]
            )
            if value is not None:
                stated.setdefault(name, value)
        return stated

    def restricted_value(
        self, *, restriction: PropertyRestriction, value_type: type
    ) -> Any:
        """
        :param restriction: A restriction a class states.
        :param value_type: The type the restricted field is declared to hold.
        :return: The value the restriction gives every instance: the value of a value
            restriction, or a concept of the class outside the vocabulary an existential
            restriction on a concept field requires; ``None`` for any other restriction.
        """
        if restriction.quantifier == Quantifier.VALUE:
            return self.python_value(stated=restriction.value)
        if (
            restriction.quantifier == Quantifier.SOME
            and self.admits_concepts(value_type=value_type)
            and isinstance(restriction.filler, NamedClass)
            and self.definition_named(iri=restriction.filler.iri) is None
        ):
            return ConceptReference(iri=restriction.filler.iri)
        return None

    def fill_entailed_values(self, *, instance: DescriptionEntity) -> None:
        """
        Gives a fragment the enumeration members, concepts and literals its classes
        entail, where nothing else is stated; values that would be fragments are left to
        be stated.

        :param instance: The fragment to fill.
        """
        owner = type(instance)
        annotated = self.declared_value_types(owner=owner)
        for name, entailed in self.entailed_values(python_type=owner).items():
            value = self.held_by_field(owner=owner, name=name, value=entailed)
            value_type = self.field_value_type(
                owner=owner, name=name, annotated=annotated[name]
            )
            if isinstance(value_type, type) and issubclass(
                value_type, DescriptionEntity
            ):
                continue
            stated = attrgetter(name)(instance)
            if PropertyTerm.of_field(clazz=owner, field_name=name).functional:
                if stated is None:
                    setattr(instance, name, value)
            elif not self.holds(stated=stated, value=value):
                setattr(instance, name, [*stated, value])

    def holds(self, *, stated: Sequence[Any], value: Any) -> bool:
        """
        :param stated: The values a field holds.
        :param value: An entailed value.
        :return: Whether the stated values hold the entailed one: a concept by one of
            its class or of a subclass, any other value by itself.
        """
        if not isinstance(value, ConceptReference):
            return value in stated
        return any(
            isinstance(held, ConceptReference)
            and self.hierarchy.is_subclass(specific=held.iri, general=value.iri)
            for held in stated
        )

    def python_value(self, *, stated: Any) -> Any:
        """
        :param stated: The value a value restriction names: an IRI or a literal.
        :return: The Python value it stands for: an enumeration member, a concept
            reference for a linked term, or the literal itself.
        """
        if not isinstance(stated, str):
            return stated
        if stated in self.members:
            return self.members[stated]
        return ConceptReference(iri=stated)

    # %% property values
    @staticmethod
    def property_term(
        *, entities: Sequence[Any], property_iri: str
    ) -> PropertyTerm | None:
        """
        :param entities: Fragments of a description.
        :param property_iri: The IRI of a property.
        :return: The term of the property a field of the fragments' classes stands
            for, or ``None`` when none of them has a field for it.
        """
        return next(
            (
                term
                for entity in entities
                if isinstance(entity, DescriptionEntity)
                for declared in fields(entity)
                for term in [
                    PropertyTerm.of_field(clazz=type(entity), field_name=declared.name)
                ]
                if term is not None and term.iri == property_iri
            ),
            None,
        )

    def is_functional(self, *, entity: Any, property_iri: str) -> bool | None:
        """
        :param entity: A fragment or an enumeration member.
        :param property_iri: The IRI of a property.
        :return: Whether the entity's attribute for the property holds one value, or
            ``None`` when the entity has no attribute for the property.
        """
        if isinstance(entity, StrEnum):
            name = TermName(iri=property_iri).python_attribute_name
            if not isinstance(vars(type(entity)).get(name), property):
                return None
            return not isinstance(attrgetter(name)(entity), tuple)
        term = self.property_term(entities=[entity], property_iri=property_iri)
        return None if term is None else term.functional

    def property_values(self, *, entity: Any, property_iri: str) -> list[Any]:
        """
        :param entity: A fragment or an enumeration member.
        :param property_iri: The IRI of a property.
        :return: The values the entity has for the property, none when it has no
            attribute for the property.
        """
        functional = self.is_functional(entity=entity, property_iri=property_iri)
        if functional is None:
            return []
        name = TermName(iri=property_iri).python_attribute_name
        value = attrgetter(name)(entity)
        if functional:
            return [] if value is None else [value]
        return list(value)

    # %% helpers
    def _is_declared_by(self, *, python_type: type, ontology_iri: str) -> bool:
        """
        :param python_type: A class.
        :param ontology_iri: The IRI of an ontology.
        :return: Whether the class was generated from that ontology.
        """
        module = self.module_defining(python_type=python_type)
        return module is not None and module.ontology_iri == ontology_iri

    @staticmethod
    def _stated_restrictions(
        *, owner: type[DescriptionEntity]
    ) -> list[PropertyRestriction]:
        """
        :param owner: A generated class.
        :return: The property restrictions the class's own ontology class states or is
            defined by.
        """
        definition = owner.term.definition
        expressions: list[ClassExpression] = list(owner.term.restrictions)
        if isinstance(definition, IntersectionOf):
            expressions.extend(definition.operands)
        elif definition is not None:
            expressions.append(definition)
        return [
            expression
            for expression in expressions
            if isinstance(expression, PropertyRestriction)
        ]
