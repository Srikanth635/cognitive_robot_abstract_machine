"""
Tests of how the ontologies describe the control of an action through its phases: the
mechanical event a phase ends at, what a mismatch leads to, and what an expectation is
predicted from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from rdflib import URIRef

from llm_reasoner.ontology.acceptance.derived import RestrictionViolation
from llm_reasoner.ontology.acceptance.shapes import ShapesHold, StructureShapes
from llm_reasoner.ontology.acceptance.suite import OntologyRulesSuite
from llm_reasoner.ontology.representation.hypothesis import DecodedHypothesis
from llm_reasoner.ontology.representation.rdf import (
    GraphReader,
    GraphWriter,
    HypothesisNamespace,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    CapabilityRequirement,
    ConditionSpecification,
    EntitySpecification,
    ParameterSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    SensoryExpectation,
    SensoryModality,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    ArgumentDefinition,
    RelationDefinition,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseTransition,
    RecoveryTransition,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    DescriptionEntity,
    PropertyTerm,
    TermName,
)


# %% fixtures
@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.from_shipped_ontologies()


@pytest.fixture(scope="module")
def suite(vocabulary: Vocabulary) -> OntologyRulesSuite:
    return OntologyRulesSuite.from_vocabulary(vocabulary=vocabulary)


@pytest.fixture(scope="module")
def shapes(vocabulary: Vocabulary) -> StructureShapes:
    return StructureShapes.from_vocabulary(vocabulary=vocabulary)


def upright_condition(entity: EntitySpecification) -> list[DescriptionEntity]:
    """
    :return: The fragments of a condition saying that the entity stands upright, the
        condition itself first.
    """
    binding = ArgumentBinding(
        binds_argument=ArgumentDefinition.UPRIGHT_ARGUMENT1, binds_entity=entity
    )
    pattern = RelationPattern(
        uses_relation=RelationDefinition.UPRIGHT, has_argument_binding=[binding]
    )
    expression = AtomicCondition(
        has_pattern=pattern, in_scope=[StateScope.CURRENT_STATE]
    )
    return [
        ConditionSpecification(has_expression=[expression]),
        expression,
        pattern,
        binding,
    ]


@dataclass(kw_only=True)
class TiltUntilFlow:
    """
    A source tilted until its content flows: two phases, the event between them, and the
    point where that event is expected to be seen.
    """

    source: EntitySpecification = field(default_factory=EntitySpecification)
    """
    What is tilted.
    """

    tilting: PhaseSpecification = field(default_factory=PhaseSpecification)
    """
    The phase that ends when the content starts to flow.
    """

    pouring: PhaseSpecification = field(default_factory=PhaseSpecification)
    """
    The phase that begins then.
    """

    viscosity: ParameterSpecification = field(default_factory=ParameterSpecification)
    """
    A quantity the moment of flowing is predicted from, left unnamed so that it owes no
    value.
    """

    conditions: list[DescriptionEntity] = field(default_factory=list)
    """
    The fragments of every condition the structure states.
    """

    flow_starts: EventBoundarySpecification = field(init=False)
    """
    The boundary between the two phases.
    """

    tilting_further: RecoveryTransition = field(init=False)
    """
    What is done when no flow is seen where it is expected.
    """

    seeing_the_stream: SensoryExpectation = field(init=False)
    """
    What is expected to be seen at the boundary.
    """

    watching_for_flow: ControlPointSpecification = field(init=False)
    """
    Where what is seen is compared with what is expected.
    """

    def __post_init__(self) -> None:
        """
        Links the fragments into one structure.
        """
        self.flow_starts = EventBoundarySpecification(
            from_phase=self.tilting,
            to_phase=self.pouring,
            guard_condition=self.condition(),
            event_kind=DetectedEventKind.FLOW_STARTED,
            happens_to=self.source,
        )
        self.tilting_further = RecoveryTransition(
            from_phase=self.tilting,
            to_phase=self.tilting,
            guard_condition=self.condition(),
        )
        self.seeing_the_stream = SensoryExpectation(
            modality=[SensoryModality.VISUAL],
            expected_condition=self.condition(),
            requires_capability=[CapabilityRequirement()],
            prediction_basis=[self.viscosity],
        )
        self.watching_for_flow = ControlPointSpecification(
            at_boundary=self.flow_starts,
            has_expectation=[self.seeing_the_stream],
            observation_requirement=[CapabilityRequirement()],
            mismatch_transition=self.tilting_further,
        )

    def condition(self) -> ConditionSpecification:
        """
        :return: A new condition on the source, whose fragments the structure keeps.
        """
        stated = upright_condition(self.source)
        self.conditions.extend(stated)
        return stated[0]

    def fragments(self) -> list[DescriptionEntity]:
        """
        :return: Every fragment of the structure, the conditions and requirements its
            fragments hold included.
        """
        stated = [
            self.source,
            self.tilting,
            self.pouring,
            self.viscosity,
            self.flow_starts,
            self.tilting_further,
            self.seeing_the_stream,
            self.watching_for_flow,
        ]
        return [
            *stated,
            *self.conditions,
            *self.seeing_the_stream.requires_capability,
            *self.watching_for_flow.observation_requirement,
        ]


@pytest.fixture
def tilt_until_flow() -> TiltUntilFlow:
    return TiltUntilFlow()


def shape_named(shapes: StructureShapes, owner: type, local_name: str) -> URIRef:
    """
    :return: The IRI of the shape of that name in the ontology of the class.
    """
    namespace = owner.term.iri.rpartition("#")[0]
    (shape,) = [
        shape.iri
        for shape in shapes.shapes
        if shape.iri == URIRef(f"{namespace}#{local_name}")
    ]
    return shape


# %% the event a phase ends at
class TestBoundaryEvent:
    """
    A boundary between two phases as the mechanical event the first one ends at.
    """

    def test_the_kinds_of_event_include_contact_starting_and_ending(self):
        assert {
            DetectedEventKind.CONTACT_STARTED,
            DetectedEventKind.CONTACT_ENDED,
            DetectedEventKind.FLOW_STARTED,
        } <= set(DetectedEventKind)

    def test_a_boundary_stating_its_event_passes_the_rules(
        self, suite, tilt_until_flow
    ):
        assert suite.violations(fragments=tilt_until_flow.fragments()) == []

    @pytest.mark.parametrize("left_out", ["event_kind", "happens_to"])
    def test_a_boundary_without_its_event_or_what_it_happens_to_is_incomplete(
        self, suite, tilt_until_flow, left_out
    ):
        setattr(tilt_until_flow.flow_starts, left_out, None)

        (violation,) = suite.violations(fragments=tilt_until_flow.fragments())

        assert isinstance(violation, RestrictionViolation)
        assert violation.fragment is tilt_until_flow.flow_starts
        assert (
            TermName(iri=violation.expression.property_iri).python_attribute_name
            == left_out
        )

    def test_a_boundary_may_name_what_else_its_event_involves(
        self, suite, tilt_until_flow
    ):
        destination = EntitySpecification()
        tilt_until_flow.flow_starts.involves = [destination]

        assert (
            suite.violations(fragments=[*tilt_until_flow.fragments(), destination])
            == []
        )

    def test_the_event_of_a_boundary_is_kept_in_a_graph(
        self, vocabulary, tilt_until_flow
    ):
        fragments = tilt_until_flow.fragments()
        graph = GraphWriter(namespace=HypothesisNamespace.ROOT).write(
            hypothesis=DecodedHypothesis(root=fragments[0], fragments=fragments)
        )

        read = GraphReader(vocabulary=vocabulary).read(graph=graph)

        (boundary,) = [
            fragment
            for fragment in read.fragments
            if isinstance(fragment, EventBoundarySpecification)
        ]
        assert boundary.event_kind is DetectedEventKind.FLOW_STARTED
        assert type(boundary.happens_to) is EntitySpecification

    def test_two_boundaries_leaving_one_phase_break_the_single_sub_goal_rule(
        self, shapes, tilt_until_flow
    ):
        second = EventBoundarySpecification(
            from_phase=tilt_until_flow.tilting,
            to_phase=tilt_until_flow.pouring,
            guard_condition=tilt_until_flow.condition(),
            event_kind=DetectedEventKind.TILT_ENDED,
            happens_to=tilt_until_flow.source,
        )
        rule = ShapesHold(
            shapes=shapes,
            checked_shapes=frozenset(
                {shape_named(shapes, EventBoundarySpecification, "SingleSubgoalShape")}
            ),
        )

        violations = rule.violations(fragments=[*tilt_until_flow.fragments(), second])

        assert {id(violation.fragment) for violation in violations} == {
            id(tilt_until_flow.flow_starts),
            id(second),
        }


# %% what follows a mismatch, and what is predicted from what
class TestControlPoint:
    """
    The point where what is sensed is compared with what is expected.
    """

    def test_a_mismatch_leads_to_one_transition(self):
        term = PropertyTerm.of_field(
            clazz=ControlPointSpecification, field_name="mismatch_transition"
        )

        assert term.functional

    def test_a_mismatch_leading_to_the_ordinary_progression_is_refused(
        self, shapes, tilt_until_flow
    ):
        tilt_until_flow.watching_for_flow.mismatch_transition = (
            tilt_until_flow.flow_starts
        )
        rule = ShapesHold(
            shapes=shapes,
            checked_shapes=frozenset(
                {
                    shape_named(
                        shapes, ControlPointSpecification, "MismatchTransitionShape"
                    )
                }
            ),
        )

        (violation,) = rule.violations(fragments=tilt_until_flow.fragments())

        assert violation.fragment is tilt_until_flow.watching_for_flow

    def test_a_transition_of_no_kind_is_no_transition_a_mismatch_leads_to(
        self, suite, tilt_until_flow
    ):
        unkind = PhaseTransition(
            from_phase=tilt_until_flow.tilting,
            to_phase=tilt_until_flow.tilting,
            guard_condition=tilt_until_flow.condition(),
        )
        tilt_until_flow.watching_for_flow.mismatch_transition = unkind

        violations = suite.violations(fragments=[*tilt_until_flow.fragments(), unkind])

        assert tilt_until_flow.watching_for_flow in [
            violation.fragment for violation in violations
        ]

    def test_an_expectation_names_the_quantities_it_is_predicted_from(
        self, tilt_until_flow
    ):
        assert tilt_until_flow.seeing_the_stream.prediction_basis == [
            tilt_until_flow.viscosity
        ]
