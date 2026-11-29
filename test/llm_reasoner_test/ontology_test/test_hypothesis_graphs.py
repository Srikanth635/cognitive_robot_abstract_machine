"""
Tests of writing vocabulary instances as RDF in the ontology's terms and reading RDF
back into instances: a small description of a pouring's phases and of one of its
quantities.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from rdflib import OWL, RDF, RDFS, BNode, Literal, URIRef

from llm_reasoner.ontology.files import ShippedOntology
from llm_reasoner.ontology.representation.exceptions import (
    AmbiguousConceptType,
    AmbiguousIndividualType,
    ConceptWrittenAsIndividual,
    SeveralValuesOfFunctionalProperty,
)
from llm_reasoner.ontology.representation.hypothesis import (
    DecodedHypothesis,
    GivenFragments,
)
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    ConceptReference,
    DescriptionEntity,
    PropertyTerm,
)


# %% fixtures
@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.from_shipped_ontologies()


@pytest.fixture(scope="module")
def reader(vocabulary: Vocabulary) -> GraphReader:
    return GraphReader(vocabulary=vocabulary)


def pouring_term(local_name: str) -> str:
    """
    :return: The IRI of a term the pouring profile declares.
    """
    return f"{ShippedOntology.POURING_ACTION}#{local_name}"


def namespace() -> str:
    """
    :return: The namespace the hypotheses of the tests are written in.
    """
    return f"{HypothesisNamespace.ROOT}test#"


@dataclass(kw_only=True)
class PouringPhases:
    """
    A small hypothesis: two phases of a pouring in order, and its tilt angle.
    """

    hypothesis: DecodedHypothesis
    """
    The hypothesis, rooted in the phase structure.
    """

    tilt: DescriptionEntity
    """
    The phase of tilting to flow onset.
    """

    pour: DescriptionEntity
    """
    The phase of steady pouring.
    """

    tilt_angle: DescriptionEntity
    """
    The specification of the pouring tilt angle.
    """


@pytest.fixture
def phases(vocabulary: Vocabulary) -> PouringPhases:
    phase = vocabulary.class_named(name="PhaseSpecification")
    tilt = phase(
        label="tilt",
        has_phase_kind=vocabulary.members[pouring_term("TiltToFlowOnset")],
    )
    pour = phase(
        label="pour", has_phase_kind=vocabulary.members[pouring_term("SteadyPour")]
    )
    transition = vocabulary.class_named(name="PhaseTransition")(
        from_phase=tilt, to_phase=pour
    )
    structure = vocabulary.class_named(name="PhaseStructure")(
        has_member_phase=[tilt, pour], has_transition=[transition], initial_phase=tilt
    )
    tilt_angle = vocabulary.class_named(name="ParameterSpecification")(
        has_parameter_definition=vocabulary.members[pouring_term("PouringTiltAngle")],
        numeric_value=1.2,
        unit_iri="http://qudt.org/vocab/unit/RAD",
    )
    fragments = [structure, tilt, pour, transition, tilt_angle]
    return PouringPhases(
        hypothesis=DecodedHypothesis(
            root=structure,
            fragments=fragments,
            identifiers={
                id(fragment): name
                for fragment, name in zip(
                    fragments, ["structure", "tilt", "pour", "transition", "tilt_angle"]
                )
            },
        ),
        tilt=tilt,
        pour=pour,
        tilt_angle=tilt_angle,
    )


def property_iri(fragment: DescriptionEntity, field_name: str) -> URIRef:
    """
    :return: The IRI of the property a field of the fragment stands for.
    """
    return URIRef(
        PropertyTerm.of_field(clazz=type(fragment), field_name=field_name).iri
    )


# %% writing
class TestWriting:
    def test_a_fragment_is_an_individual_of_its_ontology_class(self, phases):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        tilt = URIRef(f"{namespace()}tilt")
        assert set(graph.objects(tilt, RDF.type)) == {
            OWL.NamedIndividual,
            URIRef(type(phases.tilt).term.iri),
        }
        assert (tilt, RDFS.label, Literal(phases.tilt.label)) in graph

    def test_a_field_is_written_as_its_property_with_its_value(self, phases):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        structure = URIRef(f"{namespace()}structure")
        tilt_angle = URIRef(f"{namespace()}tilt_angle")
        assert set(
            graph.objects(
                structure, property_iri(phases.hypothesis.root, "has_member_phase")
            )
        ) == {URIRef(f"{namespace()}tilt"), URIRef(f"{namespace()}pour")}
        assert (
            URIRef(f"{namespace()}tilt"),
            property_iri(phases.tilt, "has_phase_kind"),
            URIRef(pouring_term("TiltToFlowOnset")),
        ) in graph
        (number,) = graph.objects(
            tilt_angle, property_iri(phases.tilt_angle, "numeric_value")
        )
        assert number.toPython() == phases.tilt_angle.numeric_value

    def test_a_field_without_a_value_writes_nothing(self, phases):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        assert not list(
            graph.objects(
                URIRef(f"{namespace()}tilt_angle"),
                property_iri(phases.tilt_angle, "upper_bound"),
            )
        )

    def test_a_fragment_without_an_identifier_is_named_by_its_position(
        self, vocabulary
    ):
        lone = vocabulary.class_named(name="PhaseSpecification")()
        graph = GraphWriter(namespace=namespace()).write(
            hypothesis=DecodedHypothesis(root=lone, fragments=[lone])
        )
        assert (
            URIRef(f"{namespace()}fragment_0"),
            RDF.type,
            OWL.NamedIndividual,
        ) in graph


# %% reading back
class TestReadingBack:
    def test_what_was_written_is_read_back_as_the_same_structure(self, phases, reader):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        read = reader.read(graph=graph)
        by_iri = read.by_iri()
        structure = by_iri[f"{namespace()}structure"]
        tilt, pour = by_iri[f"{namespace()}tilt"], by_iri[f"{namespace()}pour"]
        (transition,) = structure.has_transition
        assert type(structure) is type(phases.hypothesis.root)
        assert structure.initial_phase is tilt
        assert {id(phase) for phase in structure.has_member_phase} == {
            id(tilt),
            id(pour),
        }
        assert (transition.from_phase, transition.to_phase) == (tilt, pour)
        assert (tilt.label, tilt.has_phase_kind) == (
            phases.tilt.label,
            phases.tilt.has_phase_kind,
        )
        assert read.unread_statements == []

    def test_a_literal_is_read_as_the_type_its_field_holds(self, phases, reader):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        tilt_angle = reader.read(graph=graph).by_iri()[f"{namespace()}tilt_angle"]
        assert (tilt_angle.numeric_value, tilt_angle.unit_iri) == (
            phases.tilt_angle.numeric_value,
            phases.tilt_angle.unit_iri,
        )
        assert tilt_angle.has_parameter_definition is (
            phases.tilt_angle.has_parameter_definition
        )

    def test_the_fragment_a_hypothesis_was_generated_for_is_its_root(
        self, phases, reader
    ):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        read = reader.read(graph=graph)
        root = read.root(root_type=type(phases.hypothesis.root))
        assert read.identifiers[id(root)] == f"{namespace()}structure"

    def test_a_statement_no_field_stands_for_is_kept_as_unread(self, phases, reader):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        tilt = URIRef(f"{namespace()}tilt")
        stray = URIRef("http://example.org/mimic#colour")
        graph.add((tilt, stray, Literal("red")))
        (unread,) = reader.read(graph=graph).unread_statements
        assert (unread.subject, unread.predicate, unread.value) == (
            tilt,
            stray,
            Literal("red"),
        )

    def test_a_fragment_of_another_stored_hypothesis_is_referred_to_not_restated(
        self, phases, reader
    ):
        stored_iri = f"{HypothesisNamespace.ROOT}stored#tilt"
        given = GivenFragments(
            fragments=[phases.tilt],
            names={id(phases.tilt): "tilt"},
            iris={id(phases.tilt): stored_iri},
        )
        hypothesis = DecodedHypothesis(
            root=phases.hypothesis.root,
            fragments=[
                fragment
                for fragment in phases.hypothesis.fragments
                if fragment is not phases.tilt
            ],
            identifiers=phases.hypothesis.identifiers,
            given=given,
        )
        graph = GraphWriter(namespace=namespace()).write(hypothesis=hypothesis)
        read = reader.read(graph=graph, known={stored_iri: phases.tilt})
        structure = read.by_iri()[f"{namespace()}structure"]
        assert structure.initial_phase is phases.tilt
        assert phases.tilt not in read.fragments
        assert hypothesis.identifier(fragment=phases.tilt) == "tilt"


# %% what reading refuses
class TestRefusedGraphs:
    def test_several_values_of_a_property_taking_one_are_refused(self, phases, reader):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        structure = URIRef(f"{namespace()}structure")
        initial = property_iri(phases.hypothesis.root, "initial_phase")
        graph.add((structure, initial, URIRef(f"{namespace()}pour")))
        with pytest.raises(SeveralValuesOfFunctionalProperty) as raised:
            reader.read(graph=graph)
        assert raised.value.property_iri == str(initial)

    def test_an_individual_of_two_unrelated_classes_is_refused(
        self, vocabulary, reader, phases
    ):
        graph = GraphWriter(namespace=namespace()).write(hypothesis=phases.hypothesis)
        tilt = URIRef(f"{namespace()}tilt")
        transition = vocabulary.class_named(name="PhaseTransition")
        graph.add((tilt, RDF.type, URIRef(transition.term.iri)))
        with pytest.raises(AmbiguousIndividualType) as raised:
            reader.read(graph=graph)
        assert raised.value.classes == sorted(
            [type(phases.tilt).__name__, transition.__name__]
        )


# %% concepts
@dataclass(kw_only=True)
class ConceptField:
    """
    A field of a generated class that holds concepts of a linked ontology.
    """

    owner: type[DescriptionEntity]
    """
    The class declaring the field.
    """

    name: str
    """
    The name of the field.
    """

    def instance_holding(self, concept: ConceptReference) -> DescriptionEntity:
        """
        :return: An instance of the class holding the concept in the field.
        """
        functional = PropertyTerm.of_field(
            clazz=self.owner, field_name=self.name
        ).functional
        return self.owner(**{self.name: concept if functional else [concept]})


@pytest.fixture(scope="module")
def concept_field(vocabulary: Vocabulary) -> ConceptField:
    """
    :return: The first field of the vocabulary that holds nothing but concepts.
    """
    return next(
        ConceptField(owner=generated, name=name)
        for generated in vocabulary.classes
        for name, value_type in vocabulary.declared_value_types(owner=generated).items()
        if value_type is ConceptReference and not generated.infers(field_name=name)
    )


class TestConcepts:
    def test_a_concept_is_written_as_an_anonymous_instance_of_its_class_and_read_back(
        self, concept_field, reader
    ):
        concept = ConceptReference(iri=f"{ShippedOntology.DUL}#Role")
        holder = concept_field.instance_holding(concept)
        graph = GraphWriter(namespace=namespace()).write(
            hypothesis=DecodedHypothesis(root=holder, fragments=[holder])
        )
        prop = property_iri(holder, concept_field.name)
        (anonymous,) = graph.objects(URIRef(f"{namespace()}fragment_0"), prop)
        assert isinstance(anonymous, BNode)
        assert set(graph.objects(anonymous, RDF.type)) == {URIRef(concept.iri)}
        (read,) = reader.read(graph=graph).fragments
        held = reader.vocabulary.property_values(entity=read, property_iri=str(prop))
        assert concept in held

    def test_a_concept_written_as_the_iri_of_its_class_is_refused(
        self, concept_field, reader
    ):
        holder = concept_field.owner()
        graph = GraphWriter(namespace=namespace()).write(
            hypothesis=DecodedHypothesis(root=holder, fragments=[holder])
        )
        subject = URIRef(f"{namespace()}fragment_0")
        prop = property_iri(holder, concept_field.name)
        graph.add((subject, prop, URIRef(f"{ShippedOntology.DUL}#Role")))
        with pytest.raises(ConceptWrittenAsIndividual):
            reader.read(graph=graph)

    def test_a_concept_typed_with_no_class_is_refused(self, concept_field, reader):
        holder = concept_field.owner()
        graph = GraphWriter(namespace=namespace()).write(
            hypothesis=DecodedHypothesis(root=holder, fragments=[holder])
        )
        prop = property_iri(holder, concept_field.name)
        graph.add((URIRef(f"{namespace()}fragment_0"), prop, BNode()))
        with pytest.raises(AmbiguousConceptType) as raised:
            reader.read(graph=graph)
        assert raised.value.classes == []
