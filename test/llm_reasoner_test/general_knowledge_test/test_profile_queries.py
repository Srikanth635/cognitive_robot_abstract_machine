"""
Tests of the predefined queries a profile is read with, each checked against what the
profile's own file states.
"""

from __future__ import annotations

import pytest
from rdflib import OWL, RDF, RDFS, Graph, URIRef

from llm_reasoner.general_knowledge.profile_queries import ProfileQueries
from llm_reasoner.general_knowledge.profiles import ProfileTerm
from llm_reasoner.ontology.files import (
    OntologyFormat,
    OntologyRegistry,
    ShippedOntology,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import ExecutedActionTerm

from .partition_classes import PartitionClass


# %% fixtures
@pytest.fixture(scope="module")
def queries() -> ProfileQueries:
    return ProfileQueries(vocabulary=Vocabulary.from_shipped_ontologies())


@pytest.fixture(scope="module")
def pouring_file() -> Graph:
    """
    :return: What the file of the pouring profile states, read on its own.
    """
    path = OntologyRegistry.from_shipped_files().path_of(
        ontology_iri=ShippedOntology.POURING_ACTION
    )
    graph = Graph()
    graph.parse(path, format=OntologyFormat.from_path(path=path))
    return graph


def stated_individuals(*, graph: Graph, kind: PartitionClass) -> list[str]:
    """
    :return: The IRIs of the individuals the graph states to be of the kind, in order.
    """
    return sorted(str(subject) for subject in graph.subjects(RDF.type, URIRef(kind)))


# %% members of a partition
class TestDeclaredMembers:
    """
    The members of an open value partition one ontology declares.
    """

    def test_the_quantities_are_those_the_file_states(self, queries, pouring_file):
        declared = queries.declared_members(
            partition=ParameterDefinition,
            ontology_iri=ShippedOntology.POURING_ACTION,
        )

        assert [quantity.value for quantity in declared] == stated_individuals(
            graph=pouring_file, kind=PartitionClass.PARAMETER_DEFINITION
        )

    def test_the_kinds_of_phase_are_those_the_file_states(self, queries, pouring_file):
        declared = queries.declared_members(
            partition=PhaseKind, ontology_iri=ShippedOntology.POURING_ACTION
        )

        assert [phase_kind.value for phase_kind in declared] == stated_individuals(
            graph=pouring_file, kind=PartitionClass.PHASE_KIND
        )

    def test_every_member_is_of_the_partition_asked_for(self, queries):
        declared = queries.declared_members(
            partition=PhaseKind, ontology_iri=ShippedOntology.POURING_ACTION
        )

        assert {type(phase_kind) for phase_kind in declared} == {PhaseKind}

    def test_an_ontology_declaring_no_member_gives_none(self, queries):
        declared = queries.declared_members(
            partition=PhaseKind, ontology_iri=ShippedOntology.DUL
        )

        assert declared == []


# %% specialisations of a class
class TestDeclaredSpecialisations:
    """
    The generated classes one ontology declares under a general class.
    """

    def test_the_roles_are_the_classes_the_file_declares_under_a_role(
        self, queries, pouring_file
    ):
        vocabulary = queries.vocabulary
        stated = sorted(
            str(subject)
            for subject in pouring_file.subjects(RDF.type, OWL.Class)
            if isinstance(subject, URIRef)
            and str(subject).startswith(f"{ShippedOntology.POURING_ACTION}#")
            and any(
                vocabulary.hierarchy.is_subclass(
                    specific=str(general), general=ProfileTerm.ROLE
                )
                for general in pouring_file.objects(subject, RDFS.subClassOf)
                if isinstance(general, URIRef)
            )
        )

        declared = queries.declared_specialisations(
            general_iri=ProfileTerm.ROLE, ontology_iri=ShippedOntology.POURING_ACTION
        )

        assert [role.term.iri for role in declared] == stated

    def test_a_class_of_another_ontology_is_left_out(self, queries):
        declared = queries.declared_specialisations(
            general_iri=ProfileTerm.ROLE, ontology_iri=ShippedOntology.POURING_ACTION
        )

        assert {
            queries.vocabulary.module_defining(python_type=role).ontology_iri
            for role in declared
        } == {ShippedOntology.POURING_ACTION}

    def test_a_general_class_nothing_specialises_gives_none(self, queries):
        declared = queries.declared_specialisations(
            general_iri=PartitionClass.PHASE_KIND,
            ontology_iri=ShippedOntology.POURING_ACTION,
        )

        assert declared == []


# %% the executed action
class TestExecutedAction:
    """
    What one ontology states of the executed action its profile describes.
    """

    def test_the_executing_classes_are_those_the_file_gives_a_task(
        self, queries, pouring_file
    ):
        stated = sorted(
            str(executing)
            for restriction in pouring_file.subjects(
                OWL.onProperty, URIRef(ExecutedActionTerm.DEFINES_TASK)
            )
            for executing in pouring_file.subjects(RDFS.subClassOf, restriction)
        )

        executing = queries.executing_classes(
            ontology_iri=ShippedOntology.POURING_ACTION
        )

        assert [found.iri for found in executing] == stated
        assert [found.local_name for found in executing] == ["PouringAction"]

    def test_an_executing_class_is_among_every_class_described(self, queries):
        (pouring,) = queries.executing_classes(
            ontology_iri=ShippedOntology.POURING_ACTION
        )
        described = queries.described_executing_classes()

        assert pouring in described
        assert described == sorted(described, key=lambda found: found.iri)
        assert len(described) == sum(len(task.executing_classes) for task in ActionKind)

    def test_the_task_carried_out_is_the_one_the_file_states(
        self, queries, pouring_file
    ):
        (pouring,) = queries.executing_classes(
            ontology_iri=ShippedOntology.POURING_ACTION
        )
        (stated,) = [
            str(task)
            for restriction in pouring_file.subjects(
                OWL.onProperty, URIRef(ExecutedActionTerm.DEFINES_TASK)
            )
            for task in pouring_file.objects(restriction, OWL.hasValue)
        ]

        assert queries.task_carried_out(executing_class=pouring).value == stated

    def test_the_ties_stated_are_those_of_the_ontology_asked_for(self, queries):
        links = ParameterDefinition.POURING_TILT_ANGLE.field_links

        assert queries.stated_field_links(
            field_links=links, ontology_iri=ShippedOntology.POURING_ACTION
        ) == list(links)
        assert (
            queries.stated_field_links(
                field_links=links, ontology_iri=ShippedOntology.DUL
            )
            == []
        )

    def test_the_fields_left_aside_are_those_the_file_excludes(
        self, queries, pouring_file
    ):
        stated = sorted(
            str(field)
            for field in pouring_file.objects(
                None, URIRef(ExecutedActionTerm.EXCLUDES_FIELD)
            )
        )

        excluded = queries.excluded_fields(ontology_iri=ShippedOntology.POURING_ACTION)

        assert [field.iri for field in excluded] == stated

    def test_an_ontology_excluding_no_field_gives_none(self, queries):
        assert queries.excluded_fields(ontology_iri=ShippedOntology.DUL) == []
