"""
Tests of what the generated vocabulary is built on: the names its terms are given, the
descriptors applying what the ontology entails of a property, and the modules it is
generated from.
"""

from __future__ import annotations

import pytest
from rdflib import OWL, Graph

from llm_reasoner.ontology.files import (
    OntologyFormat,
    OntologyRegistry,
    ShippedOntology,
)
from llm_reasoner.ontology.vocabulary.modules import OntologyModule, OntologyModules
from llm_reasoner.ontology.vocabulary.terms import ClassTerm, PropertyTerm, TermName

from .vocabulary_mimics import (
    EntityNarrowingItsParts,
    EntityWithPartsAndNeighbours,
    HasPartProperty,
)


# %% names
class TestNames:
    @pytest.mark.parametrize(
        ("iri", "local_name", "attribute_name"),
        [
            ("http://example.org/mimic#hasPart", "hasPart", "has_part"),
            ("http://example.org/mimic#SourceRole", "SourceRole", "source_role"),
            ("http://example.org/mimic/hasTCPPath", "hasTCPPath", "has_tcp_path"),
            ("http://example.org/mimic#level2Name", "level2Name", "level2_name"),
        ],
    )
    def test_a_term_is_named_by_the_last_part_of_its_iri(
        self, iri: str, local_name: str, attribute_name: str
    ):
        name = TermName(iri=iri)
        assert (name.local_name, name.python_attribute_name) == (
            local_name,
            attribute_name,
        )


# %% what a class carries
class TestTerms:
    def test_a_class_carries_the_ontology_class_it_stands_for(self):
        assert EntityNarrowingItsParts.term == ClassTerm(
            iri="http://example.org/mimic#EntityNarrowingItsParts"
        )
        assert EntityNarrowingItsParts().term == EntityNarrowingItsParts.term

    def test_a_field_carries_the_ontology_property_it_stands_for(self):
        term = PropertyTerm.of_field(
            clazz=EntityWithPartsAndNeighbours, field_name="partner"
        )
        assert (term.iri, term.functional) == (
            "http://example.org/mimic#partner",
            True,
        )


# %% what the ontology entails of a property
class TestPropertyDescriptors:
    def test_the_values_of_a_sub_property_are_values_of_its_super_property(self):
        wheel, door = EntityWithPartsAndNeighbours(), EntityWithPartsAndNeighbours()
        car = EntityWithPartsAndNeighbours(has_part=[door], has_component=[wheel])
        assert car.has_component == [wheel]
        assert car.has_part == [door, wheel]

    def test_a_value_stated_for_both_is_held_once(self):
        wheel = EntityWithPartsAndNeighbours()
        car = EntityWithPartsAndNeighbours(has_part=[wheel], has_component=[wheel])
        assert car.has_part == [wheel]

    def test_a_symmetric_property_holds_both_ways(self):
        field_one, field_two = (
            EntityWithPartsAndNeighbours(),
            EntityWithPartsAndNeighbours(),
        )
        field_one.borders = [field_two]
        assert field_two.borders == [field_one]

    def test_a_symmetric_property_of_one_value_holds_both_ways(self):
        left, right = EntityWithPartsAndNeighbours(), EntityWithPartsAndNeighbours()
        left.partner = right
        assert right.partner is left

    def test_a_specialising_class_keeps_the_properties_it_inherits(self):
        wheel = EntityNarrowingItsParts()
        car = EntityNarrowingItsParts(has_component=[wheel])
        assert car.has_part == [wheel]

    def test_a_field_whose_values_come_from_a_sub_property_is_inferred(self):
        assert EntityWithPartsAndNeighbours.infers(field_name="has_part")
        assert not EntityWithPartsAndNeighbours.infers(field_name="has_component")
        assert not EntityWithPartsAndNeighbours.infers(field_name="label")

    def test_the_descriptor_is_read_from_the_class(self):
        assert isinstance(EntityWithPartsAndNeighbours.has_part, HasPartProperty)


# %% the modules the vocabulary is generated from
@pytest.fixture(scope="module")
def modules() -> OntologyModules:
    return OntologyModules(registry=OntologyRegistry.from_shipped_files())


def by_iri(modules: OntologyModules) -> dict[str, OntologyModule]:
    """
    :return: The modules by the IRIs of their ontologies.
    """
    return {module.ontology_iri: module for module in modules.in_dependency_order}


class TestModules:
    def test_every_registered_ontology_but_the_foundational_one_is_a_module(
        self, modules
    ):
        assert set(by_iri(modules)) == set(modules.registry.paths_by_iri) - {
            ShippedOntology.DUL
        }

    def test_a_module_comes_after_every_module_it_imports(self, modules):
        position = {
            module.ontology_iri: index
            for index, module in enumerate(modules.in_dependency_order)
        }
        for module in modules.in_dependency_order:
            stated = Graph()
            stated.parse(module.path, format=OntologyFormat.from_path(path=module.path))
            for imported in stated.objects(None, OWL.imports):
                if str(imported) in position:
                    assert position[str(imported)] < position[module.ontology_iri]

    def test_the_order_is_the_same_every_time(self, modules):
        again = OntologyModules(registry=modules.registry).in_dependency_order
        assert again == modules.in_dependency_order

    def test_a_module_says_where_its_terms_and_its_vocabulary_lie(self, modules):
        pouring = by_iri(modules)[ShippedOntology.POURING_ACTION]
        assert pouring.namespace == f"{ShippedOntology.POURING_ACTION}#"
        assert pouring.vocabulary_module_name == "pouring_action"
        assert pouring.vocabulary_package_name == "pouring"
        assert pouring.vocabulary_path.parts[-3:] == (
            "generated",
            "pouring",
            "pouring_action.py",
        )
        assert pouring.shapes_path == pouring.path.parent / "shapes" / pouring.path.name

    def test_a_family_of_aspects_shares_one_package(self, modules):
        packages = {
            module.vocabulary_package_name
            for module in modules.in_dependency_order
            if module.path.parent.name == "physics-control"
        }
        assert packages == {"physics_control"}

    def test_the_module_declaring_a_term_is_found_by_the_terms_iri(self, modules):
        term = f"{ShippedOntology.POURING_ACTION}#PouringTiltAngle"
        assert modules.module_declaring(iri=term).ontology_iri == (
            ShippedOntology.POURING_ACTION
        )
        assert modules.module_declaring(iri="http://example.org/mimic#x") is None
