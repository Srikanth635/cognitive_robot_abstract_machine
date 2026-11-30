"""
Tests of the vocabulary generated into the package: that it is what the ontologies
generate now, what is looked up in it by IRI, and that it is queried through the entity
query language.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import (
    an,
    entity,
    variable,
    variable_from,
)
from rdflib import OWL, RDFS, Graph, URIRef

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
from llm_reasoner.ontology.vocabulary.modules import GeneratedVocabularyLocation
from llm_reasoner.ontology.vocabulary.terms import (
    ConceptReference,
    DescriptionEntity,
    ExecutedActionField,
    ExecutedActionTerm,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    OpenValuePartition,
    PropertyTerm,
)
from llm_reasoner.ontology.vocabulary.translation.reading import OntologyReader
from llm_reasoner.ontology.vocabulary.translation.writing import (
    PackageFile,
    VocabularyWriter,
)


# %% fixtures
@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.from_shipped_ontologies()


def pouring_term(local_name: str) -> str:
    """
    :return: The IRI of a term the pouring profile declares.
    """
    return f"{ShippedOntology.POURING_ACTION}#{local_name}"


@pytest.fixture(scope="module")
def ontology_files() -> dict[str, Graph]:
    """
    :return: What the file of each of our ontologies states, by the ontology's IRI.
    """
    registry = OntologyRegistry.from_shipped_files()
    files = {}
    for module in Vocabulary.from_shipped_ontologies().modules.in_dependency_order:
        path = registry.path_of(ontology_iri=module.ontology_iri)
        files[module.ontology_iri] = Graph().parse(
            path, format=OntologyFormat.from_path(path=path)
        )
    return files


@pytest.fixture(scope="module")
def pouring_file(ontology_files: dict[str, Graph]) -> Graph:
    """
    :return: What the file of the pouring profile states.
    """
    return ontology_files[ShippedOntology.POURING_ACTION]


def dul_term(local_name: str) -> str:
    """
    :return: The IRI of a term of the foundational ontology.
    """
    return f"{ShippedOntology.DUL}#{local_name}"


# %% the generated files
class TestGeneratedFiles:
    def test_every_generated_module_is_what_its_ontology_generates_now(
        self, vocabulary
    ):
        writer = VocabularyWriter(
            reader=OntologyReader.from_modules(modules=vocabulary.modules)
        )
        outdated = [
            module.vocabulary_path.name
            for module in vocabulary.modules.in_dependency_order
            if module.vocabulary_path.read_text() != writer.source(module=module)
        ]
        assert outdated == []

    def test_no_generated_module_is_left_from_an_ontology_no_longer_shipped(
        self, vocabulary
    ):
        generated = {
            path
            for path in GeneratedVocabularyLocation.DIRECTORY.rglob("*.py")
            if path.name != PackageFile.INITIALISER
        }
        assert generated == {
            module.vocabulary_path for module in vocabulary.modules.in_dependency_order
        }

    def test_every_generated_class_states_the_ontology_class_it_stands_for(
        self, vocabulary
    ):
        for generated in vocabulary.classes:
            module = vocabulary.module_defining(python_type=generated)
            assert generated.term.iri == f"{module.namespace}{generated.__name__}"


# %% looking terms up
class TestLookup:
    def test_a_class_of_our_modules_is_found_by_its_iri(self, vocabulary):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))
        assert issubclass(source, DescriptionEntity)
        assert source.term.iri == pouring_term("PouringSourceRole")
        assert vocabulary.class_named(name="PouringSourceRole") is source

    def test_a_class_of_a_linked_ontology_has_no_generated_class(self, vocabulary):
        assert vocabulary.definition_named(iri=dul_term("Role")) is None

    def test_a_named_quantity_is_a_member_carrying_what_the_ontology_states_of_it(
        self, vocabulary
    ):
        tilt_angle = vocabulary.members[pouring_term("PouringTiltAngle")]
        assert isinstance(tilt_angle, OpenValuePartition)
        assert tilt_angle.declaring_ontology_iri == ShippedOntology.POURING_ACTION
        assert tilt_angle.canonical_unit == "http://qudt.org/vocab/unit/RAD"
        assert tilt_angle.required_origin.value.endswith("#LLMGeneration")

    def test_a_role_of_an_action_is_named_by_the_role_shared_across_actions(
        self, vocabulary
    ):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))
        assert vocabulary.shared_role_name(role=source()) == "SourceRole"

    def test_a_class_is_traced_to_the_module_it_was_generated_from(self, vocabulary):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))
        module = vocabulary.module_defining(python_type=source)
        assert module.ontology_iri == ShippedOntology.POURING_ACTION
        assert vocabulary.module_defining(python_type=DescriptionEntity) is None

    def test_a_field_carries_the_property_it_stands_for(self, vocabulary):
        description = vocabulary.class_named(name="ActionDescription")
        term = PropertyTerm.of_field(clazz=description, field_name="has_parameter")
        assert term.iri.endswith("#hasParameter")
        assert vocabulary.field_meanings(python_type=description)["has_parameter"]

    def test_a_kind_of_phase_names_the_kind_of_action_it_is_a_phase_of(self):
        assert {
            kind for kind in PhaseKind if kind.action_kind is ActionKind.POURING
        } == {
            PhaseKind.APPROACH,
            PhaseKind.TILT_TO_FLOW_ONSET,
            PhaseKind.STEADY_POUR,
            PhaseKind.RETURN_UPRIGHT,
            PhaseKind.WITHDRAW,
        }


# %% what a class entails
class TestEntailedValues:
    def test_a_value_restriction_gives_every_instance_its_value(self, vocabulary):
        pouring = vocabulary.class_named(name="PouringDescription")
        entailed = vocabulary.entailed_values(python_type=pouring)
        kind = entailed["has_action_kind"]
        assert kind.value == (
            "http://aicor.knowledge/ontologies/material-transfer.owl#Pouring"
        )

    def test_a_fragment_is_given_what_its_classes_entail_where_nothing_is_stated(
        self, vocabulary
    ):
        pouring = vocabulary.class_named(name="PouringDescription")
        description = pouring()
        assert description.has_action_kind is None
        vocabulary.fill_entailed_values(instance=description)
        assert (
            description.has_action_kind
            is (vocabulary.entailed_values(python_type=pouring)["has_action_kind"])
        )

    def test_a_linked_term_named_by_a_restriction_is_a_concept(self, vocabulary):
        role = dul_term("Role")
        assert vocabulary.python_value(stated=role) == ConceptReference(iri=role)
        assert vocabulary.python_value(stated=3) == 3


# %% queried through the entity query language
class TestQueriedThroughTheEntityQueryLanguage:
    def test_the_quantities_of_an_action_are_found_by_their_declaring_ontology(
        self, vocabulary
    ):
        definitions = vocabulary.partition_named(name="ParameterDefinition")
        quantity = variable(definitions, domain=list(definitions))
        found = list(
            an(
                entity(quantity).where(
                    quantity.declaring_ontology_iri == ShippedOntology.POURING_ACTION
                )
            ).evaluate()
        )
        assert found == [
            member
            for member in definitions
            if member.declaring_ontology_iri == ShippedOntology.POURING_ACTION
        ]
        assert vocabulary.members[pouring_term("PouringTiltAngle")] in found

    def test_quantities_are_narrowed_by_where_their_value_has_to_come_from(
        self, vocabulary
    ):
        definitions = vocabulary.partition_named(name="ParameterDefinition")
        viscosity = vocabulary.members[pouring_term("MaterialViscosity")]
        quantity = variable(definitions, domain=list(definitions))
        found = list(
            an(
                entity(quantity).where(
                    quantity.declaring_ontology_iri == ShippedOntology.POURING_ACTION,
                    quantity.required_origin == viscosity.required_origin,
                )
            ).evaluate()
        )
        assert found == [
            vocabulary.members[pouring_term("MaterialDensity")],
            viscosity,
        ]

    def test_fragments_are_found_by_the_class_they_specialise(self, vocabulary):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))()
        destination = vocabulary.definition_named(
            iri=pouring_term("PouringDestinationRole")
        )()
        shared_source = vocabulary.class_named(name="SourceRole")
        role = variable(shared_source, domain=[source, destination])
        assert list(an(entity(role)).evaluate()) == [source]


# %% the executed action
class TestExecutedAction:
    """
    What the vocabulary carries of the executed actions: the fields its roles and
    quantities are tied to, the fields left aside, and the classes carrying out a task.
    """

    def test_a_quantity_names_the_field_taking_its_value(self, pouring_file):
        (stated,) = pouring_file.objects(
            URIRef(pouring_term("PouringTiltAngle")), URIRef(FieldLinkKind.GIVES_VALUE)
        )
        assert ParameterDefinition.POURING_TILT_ANGLE.field_links == (
            FieldLink(
                kind=FieldLinkKind.GIVES_VALUE,
                field=ExecutedActionField(iri=str(stated)),
                stating_ontology_iri=ShippedOntology.POURING_ACTION,
            ),
        )

    def test_a_quantity_tied_to_no_field_has_no_link(self):
        assert ParameterDefinition.MATERIAL_VISCOSITY.field_links == ()

    def test_a_role_names_the_field_whose_value_fills_it(
        self, vocabulary, pouring_file
    ):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))
        (stated,) = pouring_file.objects(
            URIRef(source.term.iri), URIRef(FieldLinkKind.FILLED_BY_VALUE)
        )
        assert source.term.field_links == (
            FieldLink(
                kind=FieldLinkKind.FILLED_BY_VALUE,
                field=ExecutedActionField(iri=str(stated)),
                stating_ontology_iri=ShippedOntology.POURING_ACTION,
            ),
        )

    def test_a_field_is_named_as_the_class_of_the_executed_action_names_it(
        self, vocabulary
    ):
        source = vocabulary.definition_named(iri=pouring_term("PouringSourceRole"))
        (link,) = source.term.field_links
        assert (link.field.local_name, link.field.python_field_name) == (
            "hasSourceContainer",
            "source_container",
        )

    def test_a_description_names_the_fields_it_leaves_aside(
        self, vocabulary, pouring_file
    ):
        description = vocabulary.class_named(name="PouringDescription")
        stated = sorted(
            str(field)
            for field in pouring_file.objects(
                URIRef(description.term.iri), URIRef(ExecutedActionTerm.EXCLUDES_FIELD)
            )
        )
        assert description.term.excluded_fields == tuple(
            FieldExclusion(
                field=ExecutedActionField(iri=field_iri),
                stating_ontology_iri=ShippedOntology.POURING_ACTION,
            )
            for field_iri in stated
        )
        assert len(stated) == 3

    def test_a_task_names_the_class_carrying_it_out(self):
        (executing,) = ActionKind.POURING.executing_classes
        assert (executing.local_name, executing.stating_ontology_iri) == (
            "PouringAction",
            ShippedOntology.POURING_ACTION,
        )

    def test_every_tie_to_a_field_the_files_state_is_carried(
        self, vocabulary, ontology_files
    ):
        stated = {
            (str(tied), kind, str(field), ontology_iri)
            for ontology_iri, file in ontology_files.items()
            for kind in FieldLinkKind
            for tied, field in file.subject_objects(URIRef(kind))
        }
        carried = {
            (holder_iri, link.kind, link.field.iri, link.stating_ontology_iri)
            for holder_iri, links in (
                *((cls.term.iri, cls.term.field_links) for cls in vocabulary.classes),
                *((member.value, member.field_links) for member in ParameterDefinition),
            )
            for link in links
        }
        assert carried == stated

    def test_every_field_the_files_leave_aside_is_carried(
        self, vocabulary, ontology_files
    ):
        stated = {
            (str(described), str(field), ontology_iri)
            for ontology_iri, file in ontology_files.items()
            for described, field in file.subject_objects(
                URIRef(ExecutedActionTerm.EXCLUDES_FIELD)
            )
        }
        carried = {
            (cls.term.iri, exclusion.field.iri, exclusion.stating_ontology_iri)
            for cls in vocabulary.classes
            for exclusion in cls.term.excluded_fields
        }
        assert carried == stated

    def test_every_class_of_coraplex_the_files_give_a_task_is_carried(
        self, ontology_files
    ):
        stated = {
            (str(task), str(executing), ontology_iri)
            for ontology_iri, file in ontology_files.items()
            for restriction in file.subjects(
                OWL.onProperty, URIRef(ExecutedActionTerm.DEFINES_TASK)
            )
            for task in file.objects(restriction, OWL.hasValue)
            for executing in file.subjects(RDFS.subClassOf, restriction)
            if not any(
                str(executing).startswith(f"{declaring}#")
                for declaring in ontology_files
            )
        }
        carried = {
            (task.value, executing.iri, executing.stating_ontology_iri)
            for task in ActionKind
            for executing in task.executing_classes
        }
        assert carried == stated

    def test_the_quantity_giving_a_field_its_value_is_found_by_the_field(self):
        (tilt_angle_link,) = ParameterDefinition.POURING_TILT_ANGLE.field_links
        quantity = variable(ParameterDefinition, domain=list(ParameterDefinition))
        link = variable_from(quantity.field_links)
        found = list(
            an(entity(quantity).where(link.field == tilt_angle_link.field)).evaluate()
        )
        assert found == [ParameterDefinition.POURING_TILT_ANGLE]

    def test_the_roles_filled_through_a_grasp_are_found_by_the_kind_of_tie(
        self, vocabulary
    ):
        role = variable(type, domain=vocabulary.classes)
        link = variable_from(role.term.field_links)
        found = list(
            an(
                entity(role).where(link.kind == FieldLinkKind.FILLED_BY_OBJECT)
            ).evaluate()
        )
        assert vocabulary.class_named(name="PickupThemeRole") in found
        assert all(
            [link.kind for link in role_class.term.field_links]
            == [FieldLinkKind.FILLED_BY_OBJECT]
            for role_class in found
        )

    def test_the_task_of_an_executed_action_is_found_by_the_name_of_its_class(self):
        task = variable(ActionKind, domain=list(ActionKind))
        executing = variable_from(task.executing_classes)
        found = list(
            an(entity(task).where(executing.local_name == "PouringAction")).evaluate()
        )
        assert found == [ActionKind.POURING]
