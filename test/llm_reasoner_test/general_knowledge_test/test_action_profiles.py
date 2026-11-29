"""
Tests of the profile of an action as the ontologies state it: its roles, its quantities,
its kinds of phase and the fields of the executed action they are tied to.
"""

from __future__ import annotations

import pytest
from rdflib import OWL, RDF, Graph, URIRef

from llm_reasoner.general_knowledge.exceptions import ActionWithoutProfile
from llm_reasoner.general_knowledge.profiles import ActionProfile, ActionProfiles
from llm_reasoner.ontology.files import (
    OntologyFormat,
    OntologyRegistry,
    ShippedOntology,
)
from llm_reasoner.ontology.vocabulary.terms import (
    ExecutedActionTerm,
    FieldLinkKind,
)

from .partition_classes import PartitionClass


# %% fixtures
@pytest.fixture(scope="module")
def profiles() -> ActionProfiles:
    return ActionProfiles(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def pouring(profiles: ActionProfiles) -> ActionProfile:
    return profiles.profile_of(action_class_name="PouringAction")


@pytest.fixture(scope="module")
def pouring_file(profiles: ActionProfiles) -> Graph:
    """
    :return: What the file of the pouring profile states, read on its own.
    """
    path = profiles.registry.path_of(ontology_iri=ShippedOntology.POURING_ACTION)
    graph = Graph()
    graph.parse(path, format=OntologyFormat.from_path(path=path))
    return graph


def pouring_term(local_name: str) -> str:
    """
    :return: The IRI of a term the pouring profile declares.
    """
    return f"{ShippedOntology.POURING_ACTION}#{local_name}"


def by_local_name(terms: list) -> dict:
    """
    :return: The terms by the last part of their IRIs.
    """
    return {term.local_name: term for term in terms}


# %% finding a profile
class TestFindingAProfile:
    def test_the_profile_of_an_action_is_found_by_the_actions_class_name(self, pouring):
        assert pouring.ontology_iri == ShippedOntology.POURING_ACTION
        assert pouring.action_class.local_name == "PouringAction"
        assert pouring.task.local_name == "Pouring"

    def test_every_shipped_action_profile_is_found(self, profiles):
        action_files = [
            iri
            for iri, path in profiles.registry.paths_by_iri.items()
            if path.parent.parent.name == "actions"
        ]
        assert sorted(profiles.ontology_iris_by_action_class_name.values()) == sorted(
            action_files
        )

    def test_a_composite_action_is_found_by_its_own_class_not_by_its_steps(
        self, profiles
    ):
        transporting = profiles.profile_of(action_class_name="TransportAction")
        assert transporting.task.local_name == "Transporting"
        assert "TransportingMovingAndPlacingStep" not in (
            profiles.ontology_iris_by_action_class_name
        )

    def test_an_action_no_profile_describes_is_refused_naming_those_described(
        self, profiles
    ):
        with pytest.raises(ActionWithoutProfile) as raised:
            profiles.profile_of(action_class_name="TeleportAction")
        assert raised.value.action_class_name == "TeleportAction"
        assert raised.value.described_action_class_names == sorted(
            profiles.ontology_iris_by_action_class_name
        )

    def test_the_profile_carries_the_version_its_ontology_states(
        self, pouring, pouring_file
    ):
        (version,) = pouring_file.objects(
            URIRef(ShippedOntology.POURING_ACTION), OWL.versionInfo
        )
        assert pouring.version == str(version)


# %% quantities
class TestQuantities:
    def test_the_quantities_are_the_parameter_definitions_the_profile_declares(
        self, pouring, pouring_file
    ):
        declared = {
            str(subject)
            for subject in pouring_file.subjects(
                RDF.type, URIRef(PartitionClass.PARAMETER_DEFINITION)
            )
        }
        assert {quantity.iri for quantity in pouring.quantities} == declared
        assert len(pouring.quantities) == len(declared)

    def test_a_quantity_carries_its_definition_unit_and_required_origin(self, pouring):
        viscosity = by_local_name(pouring.quantities)["MaterialViscosity"]
        assert viscosity.label == "Material viscosity"
        assert viscosity.definition == "The viscosity of the poured material."
        assert viscosity.canonical_unit_iri == "http://qudt.org/vocab/unit/PA-SEC"
        assert viscosity.required_origin.local_name == "DocumentSource"

    def test_a_quantity_names_the_field_its_value_goes_into(self, pouring):
        quantities = by_local_name(pouring.quantities)
        (link,) = quantities["PouringTiltAngle"].field_links
        assert (link.kind, link.field.local_name) == (
            FieldLinkKind.GIVES_VALUE,
            "hasTiltAngle",
        )
        assert quantities["MaterialViscosity"].field_links == []

    def test_the_quantities_filling_a_field_are_those_the_file_ties_to_one(
        self, pouring, pouring_file
    ):
        tied = {
            str(subject)
            for subject in pouring_file.subjects(URIRef(FieldLinkKind.GIVES_VALUE))
        }
        assert {
            quantity.iri for quantity in pouring.quantities if quantity.field_links
        } == tied


# %% roles
class TestRoles:
    def test_the_roles_are_those_the_profile_declares(self, pouring):
        assert sorted(by_local_name(pouring.roles)) == [
            "PouringDestinationRole",
            "PouringManipulatorRole",
            "PouringSourceRole",
            "PouringThemeRole",
        ]

    def test_a_role_carries_its_definition_the_role_it_specialises_and_its_kind(
        self, pouring
    ):
        source = by_local_name(pouring.roles)["PouringSourceRole"]
        assert source.definition == (
            "The source of a pouring: the held container the material is poured from."
        )
        assert [general.local_name for general in source.specialised_roles] == [
            "SourceRole"
        ]
        assert [kind.local_name for kind in source.classified_kinds] == ["Tool"]

    def test_a_role_names_the_field_whose_value_fills_it(self, pouring):
        roles = by_local_name(pouring.roles)
        (link,) = roles["PouringDestinationRole"].field_links
        assert (link.kind, link.field.local_name) == (
            FieldLinkKind.FILLED_BY_VALUE,
            "hasTargetContainer",
        )
        assert roles["PouringThemeRole"].field_links == []

    def test_a_field_is_also_named_as_the_executed_action_names_it(self, pouring):
        named = {
            link.field.local_name: link.field.python_field_name
            for term in (*pouring.roles, *pouring.quantities)
            for link in term.field_links
        }
        assert named == {
            "hasArm": "arm",
            "hasSourceContainer": "source_container",
            "hasTargetContainer": "target_container",
            "hasTiltAngle": "tilt_angle",
            "hasPourHeight": "pour_height",
            "hasPourSideOffset": "pour_side_offset",
            "hasPourApproachOffset": "pour_approach_offset",
        }
        assert [field.python_field_name for field in pouring.excluded_fields] == [
            "orientation_threshold",
            "position_threshold",
            "pour_side",
        ]

    def test_a_role_filled_through_a_grasp_says_so(self, profiles):
        pickup = profiles.profile_of(action_class_name="PickUpAction")
        (link,) = by_local_name(pickup.roles)["PickupThemeRole"].field_links
        assert (link.kind, link.field.local_name) == (
            FieldLinkKind.FILLED_BY_OBJECT,
            "hasGrasp",
        )


# %% phases and fields left aside
class TestPhasesAndExcludedFields:
    def test_the_kinds_of_phase_are_those_the_profile_declares(
        self, pouring, pouring_file
    ):
        declared = {
            str(subject)
            for subject in pouring_file.subjects(
                RDF.type, URIRef(PartitionClass.PHASE_KIND)
            )
        }
        assert {phase.iri for phase in pouring.phase_kinds} == declared
        assert pouring_term("SteadyPour") in declared

    def test_the_fields_left_aside_are_those_the_profile_excludes(
        self, pouring, pouring_file
    ):
        excluded = {
            str(field)
            for field in pouring_file.objects(
                None, URIRef(ExecutedActionTerm.EXCLUDES_FIELD)
            )
        }
        assert {field.iri for field in pouring.excluded_fields} == excluded
        assert len(excluded) == 3

    def test_a_profile_stating_no_quantity_has_none(self, profiles):
        pickup = profiles.profile_of(action_class_name="PickUpAction")
        assert (pickup.quantities, pickup.phase_kinds) == ([], [])
