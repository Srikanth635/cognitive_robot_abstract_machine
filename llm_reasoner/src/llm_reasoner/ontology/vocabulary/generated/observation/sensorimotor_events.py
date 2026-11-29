"""
How an action is controlled through its phases, after Flanagan, Bowman and Johansson (2006): a phase ends at a mechanical event that is its sub-goal, what is sensed at that event is predicted and compared with what is sensed, and a mismatch leads away from the ordinary progression.

Generated from ``sensorimotor-events.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.core import action_execution
from llm_reasoner.ontology.vocabulary.generated.structure import phases_transitions
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class SensoryModality(OpenValuePartition):
    """
    Abstract modality independent of sensor implementation.
    """

    AUDITORY = "http://aicor.knowledge/ontologies/sensorimotor-events.owl#Auditory"
    """
    Auditory
    """

    FORCE_TORQUE = (
        "http://aicor.knowledge/ontologies/sensorimotor-events.owl#ForceTorque"
    )
    """
    Force Torque
    """

    PROPRIOCEPTIVE = (
        "http://aicor.knowledge/ontologies/sensorimotor-events.owl#Proprioceptive"
    )
    """
    Proprioceptive
    """

    TACTILE = "http://aicor.knowledge/ontologies/sensorimotor-events.owl#Tactile"
    """
    Tactile
    """

    VISUAL = "http://aicor.knowledge/ontologies/sensorimotor-events.owl#Visual"
    """
    Visual
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            SensoryModality.AUDITORY: "http://aicor.knowledge/ontologies/sensorimotor-events.owl",
            SensoryModality.FORCE_TORQUE: "http://aicor.knowledge/ontologies/sensorimotor-events.owl",
            SensoryModality.PROPRIOCEPTIVE: "http://aicor.knowledge/ontologies/sensorimotor-events.owl",
            SensoryModality.TACTILE: "http://aicor.knowledge/ontologies/sensorimotor-events.owl",
            SensoryModality.VISUAL: "http://aicor.knowledge/ontologies/sensorimotor-events.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ControlPointSpecification(action_description_core.ActionComponent):
    """
    Point where expected and observed sensory conditions can be compared.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#ControlPointSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#atBoundary",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#EventBoundarySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#hasExpectation",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#SensoryExpectation"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#observationRequirement",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
            ),
            definition=None,
        )

    at_boundary: EventBoundarySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#atBoundary",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#EventBoundarySpecification",
        ).as_dict(),
    )
    """
    At Boundary
    """

    has_expectation: list[SensoryExpectation] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#hasExpectation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#SensoryExpectation",
        ).as_dict(),
    )
    """
    Has Expectation
    """

    mismatch_criterion: list[MismatchSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#mismatchCriterion",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#MismatchSpecification",
        ).as_dict(),
    )
    """
    Mismatch Criterion
    """

    mismatch_transition: phases_transitions.PhaseTransition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#mismatchTransition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseTransition",
        ).as_dict(),
    )
    """
    The transition taken when what is sensed at the control point does not match what is expected, the expected event staying away included: a recovery or a failure, never the ordinary progression.
    """

    observation_requirement: list[action_description_core.CapabilityRequirement] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#observationRequirement",
                functional=False,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
            ).as_dict(),
        )
    )
    """
    Observation Requirement
    """


@dataclass(eq=False, kw_only=True)
class EventBoundarySpecification(phases_transitions.OrdinaryTransition):
    """
    The boundary between two phases as the mechanical event the first one ends at, which is its sub-goal; a described event, not an event occurrence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#EventBoundarySpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#eventKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-execution.owl#DetectedEventKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#happensTo",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    event_kind: action_execution.DetectedEventKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#eventKind",
            functional=True,
        ).as_dict(),
    )
    """
    The kind of mechanical event the boundary is: what happens when the phase it leaves attains its sub-goal, such as contact starting or content starting to flow.
    """

    happens_to: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#happensTo",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    What the event of the boundary happens to: the thing that starts or stops moving, touching another or letting its content flow.
    """

    involves: list[action_description_core.EntitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#involves",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Another thing the event of the boundary involves besides the one it happens to: what is touched, left or entered.
    """


@dataclass(eq=False, kw_only=True)
class MismatchSpecification(action_description_core.ActionComponent):
    """
    Proposed criterion for discrepancy between expected and supplied evidence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#MismatchSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#discrepancyCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    discrepancy_condition: action_description_core.ConditionSpecification | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#discrepancyCondition",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
            ).as_dict(),
        )
    )
    """
    Discrepancy Condition
    """


@dataclass(eq=False, kw_only=True)
class SensoryExpectation(action_description_core.ActionComponent):
    """
    Predicted sensory condition and modality; not an observation.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#SensoryExpectation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#expectedCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#modality",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#SensoryModality"
                    ),
                ),
            ),
            definition=None,
        )

    expected_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#expectedCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Expected Condition
    """

    modality: list[SensoryModality] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#modality",
            functional=False,
        ).as_dict(),
    )
    """
    Modality
    """

    prediction_basis: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#predictionBasis",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    A quantity the expectation is predicted from, such as the weight of an object for the load felt when it lifts off.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AtBoundaryProperty(ObjectPropertyDescriptor):
    """
    At Boundary
    """


@dataclass(kw_only=True, eq=False)
class DiscrepancyConditionProperty(ObjectPropertyDescriptor):
    """
    Discrepancy Condition
    """


@dataclass(kw_only=True, eq=False)
class ExpectedConditionProperty(ObjectPropertyDescriptor):
    """
    Expected Condition
    """


@dataclass(kw_only=True, eq=False)
class HappensToProperty(ObjectPropertyDescriptor):
    """
    What the event of the boundary happens to: the thing that starts or stops moving, touching another or letting its content flow.
    """


@dataclass(kw_only=True, eq=False)
class HasControlPointProperty(action_description_core.HasComponentProperty):
    """
    A point at which what is sensed is compared with what is expected.
    """


@dataclass(kw_only=True, eq=False)
class HasEventBoundaryProperty(action_description_core.HasComponentProperty):
    """
    A boundary between two phases at which the action is expected to change.
    """


@dataclass(kw_only=True, eq=False)
class HasExpectationProperty(ObjectPropertyDescriptor):
    """
    Has Expectation
    """


@dataclass(kw_only=True, eq=False)
class InvolvesProperty(ObjectPropertyDescriptor):
    """
    Another thing the event of the boundary involves besides the one it happens to: what is touched, left or entered.
    """


@dataclass(kw_only=True, eq=False)
class MismatchCriterionProperty(ObjectPropertyDescriptor):
    """
    Mismatch Criterion
    """


@dataclass(kw_only=True, eq=False)
class MismatchTransitionProperty(ObjectPropertyDescriptor):
    """
    The transition taken when what is sensed at the control point does not match what is expected, the expected event staying away included: a recovery or a failure, never the ordinary progression.
    """


@dataclass(kw_only=True, eq=False)
class ObservationRequirementProperty(
    action_description_core.RequiresCapabilityProperty
):
    """
    Observation Requirement
    """


@dataclass(kw_only=True, eq=False)
class PredictionBasisProperty(ObjectPropertyDescriptor):
    """
    A quantity the expectation is predicted from, such as the weight of an object for the load felt when it lifts off.
    """


# %% descriptor attachments

ControlPointSpecification.at_boundary = AtBoundaryProperty(
    domain=ControlPointSpecification, field_name="at_boundary"
)
MismatchSpecification.discrepancy_condition = DiscrepancyConditionProperty(
    domain=MismatchSpecification, field_name="discrepancy_condition"
)
SensoryExpectation.expected_condition = ExpectedConditionProperty(
    domain=SensoryExpectation, field_name="expected_condition"
)
EventBoundarySpecification.happens_to = HappensToProperty(
    domain=EventBoundarySpecification, field_name="happens_to"
)
action_description_core.ActionDescription.has_control_point = HasControlPointProperty(
    domain=action_description_core.ActionDescription, field_name="has_control_point"
)
action_description_core.ActionDescription.has_event_boundary = HasEventBoundaryProperty(
    domain=action_description_core.ActionDescription, field_name="has_event_boundary"
)
ControlPointSpecification.has_expectation = HasExpectationProperty(
    domain=ControlPointSpecification, field_name="has_expectation"
)
EventBoundarySpecification.involves = InvolvesProperty(
    domain=EventBoundarySpecification, field_name="involves"
)
ControlPointSpecification.mismatch_criterion = MismatchCriterionProperty(
    domain=ControlPointSpecification, field_name="mismatch_criterion"
)
ControlPointSpecification.mismatch_transition = MismatchTransitionProperty(
    domain=ControlPointSpecification, field_name="mismatch_transition"
)
ControlPointSpecification.observation_requirement = ObservationRequirementProperty(
    domain=ControlPointSpecification, field_name="observation_requirement"
)
SensoryExpectation.prediction_basis = PredictionBasisProperty(
    domain=SensoryExpectation, field_name="prediction_basis"
)
