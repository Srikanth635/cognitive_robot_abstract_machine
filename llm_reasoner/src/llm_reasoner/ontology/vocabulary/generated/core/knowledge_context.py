"""


Generated from ``knowledge-context.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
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


class AssessmentOutcome(OpenValuePartition):
    """
    Met, unmet or undetermined under a stated context.
    """

    MET = "http://aicor.knowledge/ontologies/knowledge-context.owl#Met"
    """
    Met
    """

    UNDETERMINED = (
        "http://aicor.knowledge/ontologies/knowledge-context.owl#Undetermined"
    )
    """
    Undetermined
    """

    UNMET = "http://aicor.knowledge/ontologies/knowledge-context.owl#Unmet"
    """
    Unmet
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            AssessmentOutcome.MET: "http://aicor.knowledge/ontologies/knowledge-context.owl",
            AssessmentOutcome.UNDETERMINED: "http://aicor.knowledge/ontologies/knowledge-context.owl",
            AssessmentOutcome.UNMET: "http://aicor.knowledge/ontologies/knowledge-context.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ClaimAssessment(DescriptionEntity):
    """
    Immutable-by-contract assessment of one claim in one record and context; does not replace the original claim status.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#ClaimAssessment",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedAt",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedStatus",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EpistemicStatus"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessesClaim",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inRecord",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#validFrom",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#validUntil",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
            ),
            definition=None,
        )

    assessed_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Assessed At
    """

    assessed_status: action_description_core.EpistemicStatus | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedStatus",
            functional=True,
        ).as_dict(),
    )
    """
    Assessed Status
    """

    assesses_claim: action_description_core.KnowledgeClaim | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessesClaim",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    Assesses Claim
    """

    in_context: KnowledgeContext | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inContext",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext",
        ).as_dict(),
    )
    """
    In Context
    """

    in_record: action_description_core.KnowledgeRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inRecord",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
        ).as_dict(),
    )
    """
    In Record
    """

    revises_assessment: list[ClaimAssessment] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#revisesAssessment",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#ClaimAssessment",
        ).as_dict(),
    )
    """
    Revises Assessment
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """

    uses_evidence: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#usesEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Uses Evidence
    """

    valid_from: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#validFrom",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Valid From
    """

    valid_until: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#validUntil",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Valid Until
    """


@dataclass(eq=False, kw_only=True)
class ConditionAssessment(DescriptionEntity):
    """
    Whether one condition holds in one context; it does not change the condition.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#ConditionAssessment",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedAt",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessesCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#conditionOutcome",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#AssessmentOutcome"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext"
                    ),
                ),
            ),
            definition=None,
        )

    assessed_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessedAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Assessed At
    """

    assesses_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#assessesCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    The condition assessed.
    """

    condition_outcome: AssessmentOutcome | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#conditionOutcome",
            functional=True,
        ).as_dict(),
    )
    """
    Whether the assessed condition is met, unmet or undetermined in the context.
    """

    in_context: KnowledgeContext | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#inContext",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext",
        ).as_dict(),
    )
    """
    In Context
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """

    uses_evidence: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#usesEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Uses Evidence
    """


@dataclass(eq=False, kw_only=True)
class KnowledgeContext(DescriptionEntity):
    """
    An explicit evaluation scope. Distinct contexts do not share truth or values automatically.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#contextKey",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#scopedDescription",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription"
                    ),
                ),
            ),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    context_key: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#contextKey",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Context Key
    """

    external_context_iri: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#externalContextIRI",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    External Context I R I
    """

    scoped_description: action_description_core.ActionDescription | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#scopedDescription",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    Scoped Description
    """


@dataclass(eq=False, kw_only=True)
class ObservationEvidence(action_description_core.EvidenceRecord):
    """
    Externally supplied observation evidence with a timestamp, not an occurring event.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#ObservationEvidence",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#observedAt",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
            ),
            definition=None,
        )

    observed_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#observedAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Observed At
    """


@dataclass(eq=False, kw_only=True)
class RecordSnapshot(DescriptionEntity):
    """
    Digest of exact record dataset bytes under a named serialization profile; storage enforcement is external.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#RecordSnapshot",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#serializationProfile",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#snapshotOf",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord"
                    ),
                ),
            ),
            definition=None,
        )

    serialization_profile: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#serializationProfile",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Serialization Profile
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """

    snapshot_of: action_description_core.KnowledgeRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#snapshotOf",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
        ).as_dict(),
    )
    """
    Snapshot Of
    """


@dataclass(eq=False, kw_only=True)
class SourceSnapshot(DescriptionEntity):
    """
    Versioned source content locator and optional exact supporting excerpt.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#SourceSnapshot",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
                    quantifier=Quantifier.MAXIMUM,
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#selector",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sourceVersion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    source_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Source IRI
    """

    exact_excerpt: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#exactExcerpt",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Exact Excerpt
    """

    selector: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#selector",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Selector
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """

    source_version: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sourceVersion",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Source Version
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AssessesClaimProperty(ObjectPropertyDescriptor):
    """
    Assesses Claim
    """


@dataclass(kw_only=True, eq=False)
class AssessesConditionProperty(ObjectPropertyDescriptor):
    """
    The condition assessed.
    """


@dataclass(kw_only=True, eq=False)
class EvaluationContextProperty(ObjectPropertyDescriptor):
    """
    The context in which the conditions and quantities of a description are evaluated.
    """


@dataclass(kw_only=True, eq=False)
class InContextProperty(ObjectPropertyDescriptor):
    """
    In Context
    """


@dataclass(kw_only=True, eq=False)
class InRecordProperty(ObjectPropertyDescriptor):
    """
    In Record
    """


@dataclass(kw_only=True, eq=False)
class RevisesAssessmentProperty(ObjectPropertyDescriptor):
    """
    Revises Assessment
    """


@dataclass(kw_only=True, eq=False)
class ScopedDescriptionProperty(ObjectPropertyDescriptor):
    """
    Scoped Description
    """


@dataclass(kw_only=True, eq=False)
class SnapshotOfProperty(ObjectPropertyDescriptor):
    """
    Snapshot Of
    """


@dataclass(kw_only=True, eq=False)
class SourceSnapshotProperty(ObjectPropertyDescriptor):
    """
    Source Snapshot
    """


@dataclass(kw_only=True, eq=False)
class UsesEvidenceProperty(ObjectPropertyDescriptor):
    """
    Uses Evidence
    """


# %% descriptor attachments

KnowledgeContext.requires_capability = (
    action_description_core.RequiresCapabilityProperty(
        domain=KnowledgeContext, field_name="requires_capability"
    )
)
ClaimAssessment.assesses_claim = AssessesClaimProperty(
    domain=ClaimAssessment, field_name="assesses_claim"
)
ConditionAssessment.assesses_condition = AssessesConditionProperty(
    domain=ConditionAssessment, field_name="assesses_condition"
)
action_description_core.ActionDescription.evaluation_context = (
    EvaluationContextProperty(
        domain=action_description_core.ActionDescription,
        field_name="evaluation_context",
    )
)
ClaimAssessment.in_context = InContextProperty(
    domain=ClaimAssessment, field_name="in_context"
)
ConditionAssessment.in_context = InContextProperty(
    domain=ConditionAssessment, field_name="in_context"
)
ClaimAssessment.in_record = InRecordProperty(
    domain=ClaimAssessment, field_name="in_record"
)
ClaimAssessment.revises_assessment = RevisesAssessmentProperty(
    domain=ClaimAssessment, field_name="revises_assessment"
)
KnowledgeContext.scoped_description = ScopedDescriptionProperty(
    domain=KnowledgeContext, field_name="scoped_description"
)
RecordSnapshot.snapshot_of = SnapshotOfProperty(
    domain=RecordSnapshot, field_name="snapshot_of"
)
action_description_core.EvidenceRecord.source_snapshot = SourceSnapshotProperty(
    domain=action_description_core.EvidenceRecord, field_name="source_snapshot"
)
ClaimAssessment.uses_evidence = UsesEvidenceProperty(
    domain=ClaimAssessment, field_name="uses_evidence"
)
ConditionAssessment.uses_evidence = UsesEvidenceProperty(
    domain=ConditionAssessment, field_name="uses_evidence"
)
