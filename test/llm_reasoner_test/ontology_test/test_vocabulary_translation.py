"""
Tests of translating the shipped ontologies into Python vocabulary modules: what the
reader declares of a module, and the source the writer renders from it.
"""

from __future__ import annotations

import ast

import pytest
from krrood.development_tools.formatting import DocstringFormatter
from rdflib import OWL, RDF, URIRef

from llm_reasoner.ontology.files import OntologyRegistry, ShippedOntology
from llm_reasoner.ontology.vocabulary.modules import OntologyModule, OntologyModules
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    OpenValuePartition,
    Quantifier,
)
from llm_reasoner.ontology.vocabulary.translation.declarations import (
    ModuleDeclaration,
    ValueKind,
)
from llm_reasoner.ontology.vocabulary.translation.reading import OntologyReader
from llm_reasoner.ontology.vocabulary.translation.writing import VocabularyWriter


# %% fixtures
@pytest.fixture(scope="module")
def modules() -> OntologyModules:
    return OntologyModules(registry=OntologyRegistry.from_shipped_files())


@pytest.fixture(scope="module")
def reader(modules: OntologyModules) -> OntologyReader:
    return OntologyReader.from_modules(modules=modules)


@pytest.fixture(scope="module")
def writer(reader: OntologyReader) -> VocabularyWriter:
    return VocabularyWriter(reader=reader)


def module_of(modules: OntologyModules, ontology_iri: str) -> OntologyModule:
    """
    :return: The module of the ontology with that IRI.
    """
    (module,) = [
        module
        for module in modules.in_dependency_order
        if module.ontology_iri == ontology_iri
    ]
    return module


@pytest.fixture(scope="module")
def pouring(modules: OntologyModules, reader: OntologyReader) -> ModuleDeclaration:
    return reader.module_declaration(
        module_file=module_of(modules, ShippedOntology.POURING_ACTION)
    )


@pytest.fixture(scope="module")
def core(modules: OntologyModules, reader: OntologyReader) -> ModuleDeclaration:
    return reader.module_declaration(
        module_file=module_of(modules, ShippedOntology.ACTION_DESCRIPTION_CORE)
    )


# %% what the reader declares
class TestReading:
    def test_every_module_is_read_in_dependency_order(self, modules, reader):
        assert reader.modules == modules.in_dependency_order

    def test_a_class_of_a_module_is_declared_with_its_bases_and_restrictions(
        self, pouring
    ):
        declared = {declared.python_name.name: declared for declared in pouring.classes}
        source = declared["PouringSourceRole"]
        (base,) = source.bases
        (restriction,) = source.restrictions
        assert (base.module, base.name) == ("participants_relations", "SourceRole")
        assert source.iri == f"{ShippedOntology.POURING_ACTION}#PouringSourceRole"
        assert restriction.quantifier is Quantifier.ONLY

    def test_the_named_quantities_are_members_of_an_open_value_partition(self, core):
        partitions = {
            partition.python_name.name: partition for partition in core.value_partitions
        }
        definitions = partitions["ParameterDefinition"]
        declaring = {
            member.name: member.declaring_ontology_iri for member in definitions.members
        }
        assert definitions.is_open
        assert declaring["POURING_TILT_ANGLE"] == ShippedOntology.POURING_ACTION

    def test_every_member_of_an_open_partition_names_the_ontology_declaring_it(
        self, modules, reader
    ):
        registered = set(modules.registry.paths_by_iri)
        for module in reader.modules:
            for partition in reader.module_declaration(
                module_file=module
            ).value_partitions:
                if partition.is_open:
                    assert {
                        member.declaring_ontology_iri for member in partition.members
                    } <= registered

    def test_a_field_is_typed_by_what_its_property_ranges_over(self, core):
        kinds = {
            declared.name: declared.value_kind
            for cls in core.classes
            for declared in cls.fields
        }
        assert kinds["has_role_specification"] is ValueKind.DESCRIPTION
        assert kinds["has_parameter_definition"] is ValueKind.ENUMERATION

    def test_a_symmetric_property_is_declared_symmetric(self, reader):
        symmetric = {
            str(prop) for prop in reader.graph.subjects(RDF.type, OWL.SymmetricProperty)
        }
        declared = {
            descriptor.property_iri
            for module in reader.modules
            for descriptor in reader.module_declaration(module_file=module).descriptors
            if descriptor.symmetric
        }
        described = {str(prop) for prop in reader.described_properties}
        assert declared == {
            iri
            for iri in symmetric & described
            if reader.value_of(prop=URIRef(iri)).kind is ValueKind.DESCRIPTION
        }


# %% what the writer renders
class TestWriting:
    def test_a_rendered_module_is_python_declaring_the_modules_classes(
        self, modules, writer, pouring
    ):
        source = writer.source(
            module=module_of(modules, ShippedOntology.POURING_ACTION)
        )
        defined = [
            node.name
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef)
        ]
        assert defined == [declared.python_name.name for declared in pouring.classes]

    def test_a_generated_class_states_its_term_as_a_property_of_the_class(
        self, modules, writer
    ):
        source = writer.source(
            module=module_of(modules, ShippedOntology.POURING_ACTION)
        )
        (role,) = [
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "PouringSourceRole"
        ]
        (term,) = [item for item in role.body if isinstance(item, ast.FunctionDef)]
        assert term.name in vars(DescriptionEntity)
        assert term.name == "term"
        assert [ast.unparse(decorator) for decorator in term.decorator_list] == [
            "classproperty"
        ]

    def test_an_open_partition_is_written_on_the_base_of_open_partitions(
        self, modules, writer
    ):
        source = writer.source(
            module=module_of(modules, ShippedOntology.ACTION_DESCRIPTION_CORE)
        )
        (partition,) = [
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "ParameterDefinition"
        ]
        assert [ast.unparse(base) for base in partition.bases] == [
            OpenValuePartition.__name__
        ]

    def test_the_source_is_what_the_repositorys_formatter_leaves_as_it_is(
        self, modules, writer, tmp_path
    ):
        module = module_of(modules, ShippedOntology.POURING_ACTION)
        written = tmp_path / module.vocabulary_path.name
        written.write_text(writer.source(module=module))
        assert not DocstringFormatter().format_file(path=written).changed
