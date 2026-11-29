"""
The predefined queries a profile is read with: each asks the generated vocabulary, in
the entity query language, for the terms one ontology declares.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from krrood.entity_query_language.factories import (
    an,
    entity,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import symbolic_function

from llm_reasoner.general_knowledge.exceptions import TaskWithoutDescriptionClass
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionDescription,
    ActionKind,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    ExecutedActionClass,
    ExecutedActionField,
    FieldLink,
    OpenValuePartition,
)


# %% names
class DescriptionFieldName(StrEnum):
    """
    The fields of a description the queries read by name.
    """

    ACTION_KIND = "has_action_kind"
    """
    The task the described actions carry out.
    """


# %% the queries
@dataclass(kw_only=True)
class ProfileQueries:
    """
    The questions a profile is read by, each a query over the generated vocabulary.
    """

    vocabulary: Vocabulary
    """
    The generated classes and enumerations the queries range over.
    """

    def declared_members(
        self, *, partition: type[OpenValuePartition], ontology_iri: str
    ) -> list[OpenValuePartition]:
        """
        :param partition: An open value partition, such as the named quantities.
        :param ontology_iri: The IRI of an ontology.
        :return: The members of the partition the ontology declares, in the order of
            their IRIs.
        """
        member = variable(partition, domain=list(partition))
        return sorted(
            an(
                entity(member).where(member.declaring_ontology_iri == ontology_iri)
            ).evaluate()
        )

    def declared_specialisations(
        self, *, general_iri: str, ontology_iri: str
    ) -> list[type[DescriptionEntity]]:
        """
        :param general_iri: The IRI of a class, of our ontologies or a linked one.
        :param ontology_iri: The IRI of an ontology.
        :return: The generated classes the ontology declares that specialise the class,
            in the order of their IRIs.
        """
        specific = variable(type, domain=self.vocabulary.classes)
        return sorted(
            an(
                entity(specific).where(
                    symbolic_function(self.vocabulary.module_defining)(
                        python_type=specific
                    ).ontology_iri
                    == ontology_iri,
                    symbolic_function(self.vocabulary.hierarchy.is_subclass)(
                        specific=specific.term.iri, general=general_iri
                    ),
                )
            ).evaluate(),
            key=lambda generated: generated.term.iri,
        )

    # %% the executed action
    def described_executing_classes(self) -> list[ExecutedActionClass]:
        """
        :return: Every class of executed action stated to carry out a task, in the
            order of their IRIs.
        """
        task = variable(ActionKind, domain=list(ActionKind))
        executing = variable_from(task.executing_classes)
        return sorted(an(entity(executing)).evaluate(), key=lambda found: found.iri)

    def executing_classes(self, *, ontology_iri: str) -> list[ExecutedActionClass]:
        """
        :param ontology_iri: The IRI of an ontology.
        :return: The classes of executed action the ontology states to carry out a
            task, in the order of their IRIs.
        """
        task = variable(ActionKind, domain=list(ActionKind))
        executing = variable_from(task.executing_classes)
        return sorted(
            an(
                entity(executing).where(executing.stating_ontology_iri == ontology_iri)
            ).evaluate(),
            key=lambda found: found.iri,
        )

    def task_carried_out(self, *, executing_class: ExecutedActionClass) -> ActionKind:
        """
        :param executing_class: A class of executed action stated to carry out a task.
        :return: The task an action of the class carries out.
        """
        task = variable(ActionKind, domain=list(ActionKind))
        executing = variable_from(task.executing_classes)
        (carried_out,) = an(entity(task).where(executing == executing_class)).evaluate()
        return carried_out

    def description_class(self, *, task: ActionKind) -> type[ActionDescription]:
        """
        :param task: A task.
        :return: The generated class whose instances describe the actions carrying
            out the task: the one whose own ontology class fixes that task.
        :raises TaskWithoutDescriptionClass: When no class, or more than one, fixes it.
        """
        described = variable(type, domain=self.vocabulary.classes)
        found = list(
            an(
                entity(described).where(
                    symbolic_function(self.vocabulary.own_entailed_value)(
                        python_type=described,
                        field_name=DescriptionFieldName.ACTION_KIND,
                    )
                    == task
                )
            ).evaluate()
        )
        if len(found) != 1:
            raise TaskWithoutDescriptionClass(
                task_iri=task.value,
                description_class_names=[
                    description_class.__name__ for description_class in found
                ],
            )
        return found[0]

    def stated_field_links(
        self, *, field_links: Sequence[FieldLink], ontology_iri: str
    ) -> list[FieldLink]:
        """
        :param field_links: The ties of a role or a quantity to fields.
        :param ontology_iri: The IRI of an ontology.
        :return: Those of the ties the ontology states, in their order.
        """
        link = variable(FieldLink, domain=list(field_links))
        return list(
            an(entity(link).where(link.stating_ontology_iri == ontology_iri)).evaluate()
        )

    def excluded_fields(self, *, ontology_iri: str) -> list[ExecutedActionField]:
        """
        :param ontology_iri: The IRI of an ontology.
        :return: The fields of the executed action the ontology states no description
            to describe, in the order of their IRIs.
        """
        described = variable(type, domain=self.vocabulary.classes)
        exclusion = variable_from(described.term.excluded_fields)
        return sorted(
            (
                found.field
                for found in an(
                    entity(exclusion).where(
                        exclusion.stating_ontology_iri == ontology_iri
                    )
                ).evaluate()
            ),
            key=lambda field: field.iri,
        )
