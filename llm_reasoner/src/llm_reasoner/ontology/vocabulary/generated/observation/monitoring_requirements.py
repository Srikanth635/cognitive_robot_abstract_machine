"""


Generated from ``monitoring-requirements.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
from llm_reasoner.ontology.vocabulary.generated.structure import participants_relations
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


class MonitoringPoint(OpenValuePartition):
    """
    Conceptual point at which checking is requested.
    """

    DURING_PHASE = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#DuringPhase"
    )
    """
    During Phase
    """

    PHASE_ENTRY = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#PhaseEntry"
    )
    """
    Phase Entry
    """

    PHASE_EXIT = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#PhaseExit"
    )
    """
    Phase Exit
    """

    TRANSITION_CHECK = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#TransitionCheck"
    )
    """
    Transition Check
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MonitoringPoint.DURING_PHASE: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringPoint.PHASE_ENTRY: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringPoint.PHASE_EXIT: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringPoint.TRANSITION_CHECK: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
        }[self]


class MonitoringResponse(OpenValuePartition):
    """
    Declared response category; not a command or executable recovery plan.
    """

    REPORT_SATISFIED = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#ReportSatisfied"
    )
    """
    Report Satisfied
    """

    REPORT_UNKNOWN = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#ReportUnknown"
    )
    """
    Report Unknown
    """

    REPORT_UNSATISFIED = "http://aicor.knowledge/ontologies/monitoring-requirements.owl#ReportUnsatisfied"
    """
    Report Unsatisfied
    """

    REPORT_VIOLATION = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#ReportViolation"
    )
    """
    Report Violation
    """

    REQUEST_EVIDENCE = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#RequestEvidence"
    )
    """
    Request Evidence
    """

    REQUEST_RECOVERY = (
        "http://aicor.knowledge/ontologies/monitoring-requirements.owl#RequestRecovery"
    )
    """
    Request Recovery
    """

    REQUEST_SUSPENSION = "http://aicor.knowledge/ontologies/monitoring-requirements.owl#RequestSuspension"
    """
    Request Suspension
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MonitoringResponse.REPORT_SATISFIED: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REPORT_UNKNOWN: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REPORT_UNSATISFIED: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REPORT_VIOLATION: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REQUEST_EVIDENCE: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REQUEST_RECOVERY: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
            MonitoringResponse.REQUEST_SUSPENSION: "http://aicor.knowledge/ontologies/monitoring-requirements.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class MonitoringRequirement(action_description_core.ActionComponent):
    """
    Specification of a condition check, observation dependencies and declared responses. Does not create sensors or run monitors.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringRequirement",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#atPoint",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringPoint"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#monitorsCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenFalse",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringResponse"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenTrue",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringResponse"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenUnknown",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringResponse"
                    ),
                ),
            ),
            definition=None,
        )

    at_point: MonitoringPoint | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#atPoint",
            functional=True,
        ).as_dict(),
    )
    """
    Phase entry, during phase, phase exit or transition check.
    """

    monitors_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#monitorsCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition evaluated by this requirement.
    """

    requires_observation: list[ObservationRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#requiresObservation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#ObservationRequirement",
        ).as_dict(),
    )
    """
    Required evidence inputs; validated against the expression dependencies.
    """

    when_false: MonitoringResponse | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenFalse",
            functional=True,
        ).as_dict(),
    )
    """
    Response to explicitly false evaluation.
    """

    when_true: MonitoringResponse | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenTrue",
            functional=True,
        ).as_dict(),
    )
    """
    Response to explicitly true evaluation.
    """

    when_unknown: MonitoringResponse | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#whenUnknown",
            functional=True,
        ).as_dict(),
    )
    """
    Response to missing or incompatible evidence; cannot treat unknown as a satisfied condition.
    """


@dataclass(eq=False, kw_only=True)
class ObservationRequirement(action_description_core.ActionComponent):
    """
    An abstract input needed to evaluate a monitored condition.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#ObservationRequirement",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
                    quantifier=Quantifier.MAXIMUM,
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#StateScope"
                    ),
                ),
            ),
            definition=None,
        )

    in_scope: conditions_outcomes.StateScope | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
            functional=True,
        ).as_dict(),
    )
    """
    Scope of an atomic condition, a parameter reference or an observation requirement.
    """


@dataclass(eq=False, kw_only=True)
class QuantityObservation(ObservationRequirement):
    """
    Observation of a parameter in a scope; no numeric value or measurement device is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#QuantityObservation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#observesParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    observes_parameter: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#observesParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Parameter whose quantity is needed.
    """


@dataclass(eq=False, kw_only=True)
class RelationObservation(ObservationRequirement):
    """
    Observation of a relation pattern in a scope; an abstract requirement, not an observed fact.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#RelationObservation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#observesPattern",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern"
                    ),
                ),
            ),
            definition=None,
        )

    observes_pattern: list[participants_relations.RelationPattern] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#observesPattern",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern",
        ).as_dict(),
    )
    """
    Symbolic relation whose truth is needed.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class HasMonitoringRequirementProperty(ObjectPropertyDescriptor):
    """
    Monitor attached to a phase or transition specification.
    """


@dataclass(kw_only=True, eq=False)
class MonitorsConditionProperty(ObjectPropertyDescriptor):
    """
    Condition evaluated by this requirement.
    """


@dataclass(kw_only=True, eq=False)
class ObservesParameterProperty(ObjectPropertyDescriptor):
    """
    Parameter whose quantity is needed.
    """


@dataclass(kw_only=True, eq=False)
class ObservesPatternProperty(ObjectPropertyDescriptor):
    """
    Symbolic relation whose truth is needed.
    """


@dataclass(kw_only=True, eq=False)
class RequiresObservationProperty(ObjectPropertyDescriptor):
    """
    Required evidence inputs; validated against the expression dependencies.
    """


# %% descriptor attachments

action_description_core.ActionComponent.has_monitoring_requirement = (
    HasMonitoringRequirementProperty(
        domain=action_description_core.ActionComponent,
        field_name="has_monitoring_requirement",
    )
)
MonitoringRequirement.monitors_condition = MonitorsConditionProperty(
    domain=MonitoringRequirement, field_name="monitors_condition"
)
QuantityObservation.observes_parameter = ObservesParameterProperty(
    domain=QuantityObservation, field_name="observes_parameter"
)
RelationObservation.observes_pattern = ObservesPatternProperty(
    domain=RelationObservation, field_name="observes_pattern"
)
MonitoringRequirement.requires_observation = RequiresObservationProperty(
    domain=MonitoringRequirement, field_name="requires_observation"
)
