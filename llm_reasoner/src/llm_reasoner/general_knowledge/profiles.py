"""
The profile of an action as the ontologies state it: the action's roles, its named
quantities, its kinds of phase, and the fields of the executed action they are tied to.
Everything is read as stated; nothing is inferred and no model is asked.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

from rdflib import OWL, RDFS, Graph, URIRef
from rdflib.term import Node

from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.profile_queries import ProfileQueries
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.graph import OntologyGraph
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.modules import OntologyModules
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    ExecutedActionField,
    FieldLink,
    NamedClass,
    PropertyRestriction,
    Quantifier,
    TermName,
)


# %% the terms a profile is written with
class ProfileTerm(StrEnum):
    """
    The terms of the core ontologies a profile is read by, each by its IRI.
    """

    ROLE = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Role"
    """
    The foundational kind of every role.
    """

    CLASSIFIES = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies"
    """
    What a role may be filled by.
    """


# %% what a profile holds
@dataclass(frozen=True, kw_only=True)
class StatedTerm:
    """
    A term of the ontologies, with what they state to name and explain it.
    """

    iri: str
    """
    The IRI of the term.
    """

    label: str | None = None
    """
    The name the ontologies give the term, when they give one.
    """

    definition: str | None = None
    """
    What the ontologies say the term means, when they say.
    """

    @property
    def local_name(self) -> str:
        """
        The last part of the IRI, which names the term within its ontology.
        """
        return TermName(iri=self.iri).local_name


@dataclass(frozen=True, kw_only=True)
class RoleDefinition(StatedTerm):
    """
    A role of an action: a part a thing plays in it.
    """

    specialised_roles: list[StatedTerm]
    """
    The more general roles the role is stated to specialise.
    """

    classified_kinds: list[StatedTerm]
    """
    The kinds of thing the role is stated to be filled by only.
    """

    field_links: list[FieldLink]
    """
    The fields of the executed action the role's filler is given through.
    """


@dataclass(frozen=True, kw_only=True)
class QuantityDefinition(StatedTerm):
    """
    A named quantity of an action: something a description of it gives a value for.
    """

    required_origin: StatedTerm
    """
    Where the value has to come from, such as a measurement of geometry or a published
    source.
    """

    canonical_unit_iri: str | None
    """
    The IRI of the unit the value is given in; ``None`` for a quantity without one.
    """

    field_links: list[FieldLink]
    """
    The fields of the executed action that take the quantity's value.
    """


@dataclass(frozen=True, kw_only=True)
class ExecutedAction:
    """
    A class of executed action with the task an action of the class carries out.
    """

    action_class: StatedTerm
    """
    The class of the executed action.
    """

    task: StatedTerm
    """
    The task an action of that class carries out.
    """


@dataclass(frozen=True, kw_only=True)
class ActionProfile:
    """
    What the ontologies state of one kind of action.
    """

    ontology_iri: str
    """
    The IRI of the ontology stating the profile.
    """

    version: str | None
    """
    The version the ontology states of itself.
    """

    action_class: StatedTerm
    """
    The class of the executed action the profile describes.
    """

    task: StatedTerm
    """
    The task an action of that class carries out.
    """

    roles: list[RoleDefinition]
    """
    The roles the profile declares, in the order of their IRIs.
    """

    quantities: list[QuantityDefinition]
    """
    The named quantities the profile declares, in the order of their IRIs.
    """

    phase_kinds: list[StatedTerm]
    """
    The kinds of phase the profile declares, in the order of their IRIs.
    """

    excluded_fields: list[ExecutedActionField]
    """
    The fields of the executed action no description of the kind describes.
    """


# %% reading a profile
@dataclass(frozen=True, kw_only=True)
class ProfileReading:
    """
    One profile being read: its terms and their ties to the executed action from the
    generated vocabulary, and from the ontology files the texts explaining them and
    the profile's version.
    """

    ontology_iri: str
    """
    The IRI of the ontology stating the profile.
    """

    queries: ProfileQueries
    """
    The queries answering which terms the profile declares.
    """

    everything: Graph
    """
    What the profile's file and every ontology it imports state.
    """

    @classmethod
    def from_registry(
        cls, *, registry: OntologyRegistry, queries: ProfileQueries, ontology_iri: str
    ) -> ProfileReading:
        """
        :param registry: Names the file of every ontology.
        :param queries: The queries answering which terms the profile declares.
        :param ontology_iri: The IRI of the ontology stating the profile.
        :return: The profile, with what its file and its imports state.
        """
        return cls(
            ontology_iri=ontology_iri,
            queries=queries,
            everything=OntologyGraph.from_ontology(
                registry=registry, ontology_iri=ontology_iri
            ).graph,
        )

    def profile(self, *, executed: ExecutedAction) -> ActionProfile:
        """
        :param executed: The executed action the profile describes, with its task.
        :return: The profile as its ontology states it.
        """
        versions = sorted(
            str(version)
            for version in self.everything.objects(
                URIRef(self.ontology_iri), OWL.versionInfo
            )
        )
        return ActionProfile(
            ontology_iri=self.ontology_iri,
            version=versions[0] if versions else None,
            action_class=executed.action_class,
            task=executed.task,
            roles=[
                self._role(role_class=role_class)
                for role_class in self.queries.declared_specialisations(
                    general_iri=ProfileTerm.ROLE, ontology_iri=self.ontology_iri
                )
            ],
            quantities=[
                self._quantity(quantity=quantity)
                for quantity in self.queries.declared_members(
                    partition=ParameterDefinition, ontology_iri=self.ontology_iri
                )
            ],
            phase_kinds=[
                self.term(node=URIRef(phase_kind.value))
                for phase_kind in self.queries.declared_members(
                    partition=PhaseKind, ontology_iri=self.ontology_iri
                )
            ],
            excluded_fields=self.queries.excluded_fields(
                ontology_iri=self.ontology_iri
            ),
        )

    def executed_actions(self) -> list[ExecutedAction]:
        """
        :return: Each class of executed action the profile's ontology states to carry
            out a task, with the task, in the order of the classes' IRIs.
        """
        return [
            ExecutedAction(
                action_class=self.term(node=URIRef(executing.iri)),
                task=self.term(
                    node=URIRef(
                        self.queries.task_carried_out(executing_class=executing).value
                    )
                ),
            )
            for executing in self.queries.executing_classes(
                ontology_iri=self.ontology_iri
            )
        ]

    def term(self, *, node: Node) -> StatedTerm:
        """
        :param node: A term of the ontologies.
        :return: The term with the label and the definition the ontologies state.
        """
        return StatedTerm(
            iri=str(node),
            label=self._text(node=node, stated_by=RDFS.label),
            definition=self._text(node=node, stated_by=RDFS.comment),
        )

    # %% what the profile declares
    def _role(self, *, role_class: type[DescriptionEntity]) -> RoleDefinition:
        """
        :param role_class: The generated class of a role the profile declares.
        :return: The role with what the profile states of it.
        """
        stated = self.term(node=URIRef(role_class.term.iri))
        general_iris = [
            *role_class.term.linked_terms,
            *(
                general.term.iri
                for general in role_class.__bases__
                if general is not DescriptionEntity
            ),
        ]
        return RoleDefinition(
            iri=stated.iri,
            label=stated.label,
            definition=stated.definition,
            specialised_roles=[
                self.term(node=URIRef(iri)) for iri in sorted(general_iris)
            ],
            classified_kinds=sorted(
                (
                    self.term(node=URIRef(restriction.filler.iri))
                    for restriction in role_class.term.restrictions
                    if isinstance(restriction, PropertyRestriction)
                    and restriction.property_iri == ProfileTerm.CLASSIFIES
                    and restriction.quantifier == Quantifier.ONLY
                    and isinstance(restriction.filler, NamedClass)
                ),
                key=lambda kind: kind.iri,
            ),
            field_links=self.queries.stated_field_links(
                field_links=role_class.term.field_links,
                ontology_iri=self.ontology_iri,
            ),
        )

    def _quantity(self, *, quantity: ParameterDefinition) -> QuantityDefinition:
        """
        :param quantity: A quantity the profile declares.
        :return: The quantity with what the profile states of it.
        """
        stated = self.term(node=URIRef(quantity.value))
        unit = quantity.canonical_unit
        return QuantityDefinition(
            iri=stated.iri,
            label=stated.label,
            definition=stated.definition,
            required_origin=self.term(node=URIRef(quantity.required_origin.value)),
            canonical_unit_iri=None if unit is None else unit.value,
            field_links=self.queries.stated_field_links(
                field_links=quantity.field_links, ontology_iri=self.ontology_iri
            ),
        )

    def _text(self, *, node: Node, stated_by: URIRef) -> str | None:
        """
        :param node: A term of the ontologies.
        :param stated_by: The property stating a text of the term.
        :return: The text the ontologies state of the term by that property, the first
            in the order of the texts; ``None`` when they state none.
        """
        texts = sorted(str(text) for text in self.everything.objects(node, stated_by))
        return texts[0] if texts else None


# %% the profiles shipped
@dataclass(kw_only=True)
class ActionProfiles:
    """
    The profiles of the actions the shipped ontologies describe, found by the name of the
    class of the executed action.
    """

    registry: OntologyRegistry
    """
    Names the file of every ontology.
    """

    @cached_property
    def queries(self) -> ProfileQueries:
        """
        The queries over the vocabulary generated from the registry's ontologies.
        """
        return ProfileQueries(
            vocabulary=Vocabulary(modules=OntologyModules(registry=self.registry))
        )

    @cached_property
    def ontology_iris_by_action_class_name(self) -> dict[str, str]:
        """
        The IRI of the ontology stating the profile of each described action, by the
        name of the action's class.
        """
        return {
            executing.local_name: executing.stating_ontology_iri
            for executing in self.queries.described_executing_classes()
        }

    def reading(self, *, ontology_iri: str) -> ProfileReading:
        """
        :param ontology_iri: The IRI of the ontology stating a profile.
        :return: The profile's statements, ready to be read.
        """
        return ProfileReading.from_registry(
            registry=self.registry, queries=self.queries, ontology_iri=ontology_iri
        )

    def profile_of(self, *, action_class_name: str) -> ActionProfile:
        """
        :param action_class_name: The name of the class of an executed action.
        :return: The profile the ontologies state of that action.
        :raises ActionWithoutProfile: When no shipped profile describes the action.
        """
        profiled = self.ontology_iris_by_action_class_name
        if action_class_name not in profiled:
            raise ActionWithoutProfile(
                action_class_name=action_class_name,
                described_action_class_names=sorted(profiled),
            )
        reading = self.reading(ontology_iri=profiled[action_class_name])
        (described,) = [
            executed
            for executed in reading.executed_actions()
            if executed.action_class.local_name == action_class_name
        ]
        return reading.profile(executed=described)
