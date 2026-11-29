"""


Generated from ``perception-attention.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.core import knowledge_context
from llm_reasoner.ontology.vocabulary.generated.domains import robot_motion
from llm_reasoner.ontology.vocabulary.generated.observation import sensorimotor_events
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


class AttentionState(OpenValuePartition):
    """
    Reported attention state, independent of target detection.
    """

    ATTENTION_UNKNOWN = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#AttentionUnknown"
    )
    """
    Attention unknown
    """

    DIRECTED = "http://aicor.knowledge/ontologies/perception-attention.owl#Directed"
    """
    Directed
    """

    NOT_DIRECTED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#NotDirected"
    )
    """
    Not directed
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            AttentionState.ATTENTION_UNKNOWN: "http://aicor.knowledge/ontologies/perception-attention.owl",
            AttentionState.DIRECTED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            AttentionState.NOT_DIRECTED: "http://aicor.knowledge/ontologies/perception-attention.owl",
        }[self]


class MatchAssessment(OpenValuePartition):
    """
    Externally supplied candidate/target match classification.
    """

    DOES_NOT_MATCH = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#DoesNotMatch"
    )
    """
    Does not match
    """

    MATCH_UNKNOWN = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#MatchUnknown"
    )
    """
    Match unknown
    """

    MATCHES = "http://aicor.knowledge/ontologies/perception-attention.owl#Matches"
    """
    Matches
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MatchAssessment.DOES_NOT_MATCH: "http://aicor.knowledge/ontologies/perception-attention.owl",
            MatchAssessment.MATCH_UNKNOWN: "http://aicor.knowledge/ontologies/perception-attention.owl",
            MatchAssessment.MATCHES: "http://aicor.knowledge/ontologies/perception-attention.owl",
        }[self]


class ResultOutcome(OpenValuePartition):
    """
    Completion outcome of the acquisition/analysis operation.
    """

    COMPLETED = "http://aicor.knowledge/ontologies/perception-attention.owl#Completed"
    """
    Completed
    """

    FAILED = "http://aicor.knowledge/ontologies/perception-attention.owl#Failed"
    """
    Failed
    """

    UNDETERMINED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#Undetermined"
    )
    """
    Undetermined
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ResultOutcome.COMPLETED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ResultOutcome.FAILED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ResultOutcome.UNDETERMINED: "http://aicor.knowledge/ontologies/perception-attention.owl",
        }[self]


class VisibilityState(OpenValuePartition):
    """
    Reported visibility state, independent of object existence.
    """

    OCCLUDED = "http://aicor.knowledge/ontologies/perception-attention.owl#Occluded"
    """
    Occluded
    """

    VISIBILITY_UNKNOWN = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityUnknown"
    )
    """
    Visibility unknown
    """

    VISIBLE = "http://aicor.knowledge/ontologies/perception-attention.owl#Visible"
    """
    Visible
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            VisibilityState.OCCLUDED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            VisibilityState.VISIBILITY_UNKNOWN: "http://aicor.knowledge/ontologies/perception-attention.owl",
            VisibilityState.VISIBLE: "http://aicor.knowledge/ontologies/perception-attention.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class PerceptionAttentionDescription(action_description_core.ActionDescription):
    """
    Description of intended attention/perception, independent of a sensing backend.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionAttentionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasCapabilityRequirement",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasFailureCriterion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#FailureCriterion"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasGoal",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#GoalSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasPrecondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PreconditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#InstrumentRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasSuccessCriterion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#SuccessCriterion"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#evaluationContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#query",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationQuery"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#region",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#referenceFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    query: ObservationQuery | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#query",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationQuery",
        ).as_dict(),
    )
    """
    Query
    """

    region: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#region",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Region
    """

    reference_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#referenceFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Reference frame
    """


@dataclass(eq=False, kw_only=True)
class AttentionDescription(PerceptionAttentionDescription):
    """
    Direct attention toward a target; visibility or detection is not implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#AttentionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#DirectingAttention",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/directing-attention-action.owl#DirectingAttentionTargetPose"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.ONLY,
                        filler=UnionOf(
                            operands=(
                                ComplementOf(
                                    operand=NamedClass(
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#InstrumentRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/directing-attention-action.owl#DirectingAttentionInstrumentRole"
                                ),
                            )
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/directing-attention-action.owl#DirectingAttentionInstrumentRole"
                        ),
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class BeliefUpdateProposal(DescriptionEntity):
    """
    Proposed exact claim based on a result; acceptance and publication are separate operations.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#BeliefUpdateProposal",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#basedOnResult",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionResultRecord"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposalContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposalRecord",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposedClaim",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim"
                    ),
                ),
            ),
            definition=None,
        )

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

    based_on_result: PerceptionResultRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#basedOnResult",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionResultRecord",
        ).as_dict(),
    )
    """
    Based on result
    """

    proposal_context: knowledge_context.KnowledgeContext | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposalContext",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext",
        ).as_dict(),
    )
    """
    Proposal context
    """

    proposal_record: action_description_core.KnowledgeRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposalRecord",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
        ).as_dict(),
    )
    """
    Proposal record
    """

    proposed_claim: action_description_core.KnowledgeClaim | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#proposedClaim",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    Proposed claim
    """


@dataclass(eq=False, kw_only=True)
class CandidateHypothesis(DescriptionEntity):
    """
    Candidate description and target-match assessment; not an identified physical object.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#CandidateHypothesis",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#candidateEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#matchAssessment",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#MatchAssessment"
                    ),
                ),
            ),
            definition=None,
        )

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

    candidate_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#candidateEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Candidate entity
    """

    match_assessment: MatchAssessment | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#matchAssessment",
            functional=True,
        ).as_dict(),
    )
    """
    Match assessment
    """

    pose_estimate: PoseEstimate | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#poseEstimate",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#PoseEstimate",
        ).as_dict(),
    )
    """
    Pose estimate
    """


@dataclass(eq=False, kw_only=True)
class DetectionDescription(PerceptionAttentionDescription):
    """
    Report matching candidate hypotheses within the query scope.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#DetectionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#Detecting",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/action-description-core.owl#ActionTechnique",
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasAcceptFirstIfMultiple"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPerceptionSourceValue"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasState"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTrustDetectedOrientation"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class IdentificationDescription(PerceptionAttentionDescription):
    """
    Resolve one matching candidate under an explicit ambiguity policy; no automatic belief write.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#IdentificationDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Image(DescriptionEntity):
    """
    What one camera captured at one time, as information; the file or message holding it realizes it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#Image",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#capturedBy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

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

    captured_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#capturedAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    When the camera captured the image.
    """

    captured_by: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#capturedBy",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The camera that captured the image, by the specification a record binds to the scene's camera.
    """


@dataclass(eq=False, kw_only=True)
class ImageRegion(DescriptionEntity):
    """
    A box of an image, in pixels from its top left corner, showing one thing.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#ImageRegion",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#inImage",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#Image"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#showsEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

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

    in_image: Image | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#inImage",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#Image",
        ).as_dict(),
    )
    """
    The image the region is a box of.
    """

    pixel_height: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#pixelHeight",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    How many pixels the region spans from top to bottom.
    """

    pixel_left: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#pixelLeft",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
        ).as_dict(),
    )
    """
    The column of the region's left edge, counted in pixels from the image's left edge.
    """

    pixel_top: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#pixelTop",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
        ).as_dict(),
    )
    """
    The row of the region's top edge, counted in pixels from the image's top edge.
    """

    pixel_width: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#pixelWidth",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    How many pixels the region spans from left to right.
    """

    shows_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#showsEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The thing the region shows, by its specification.
    """


@dataclass(eq=False, kw_only=True)
class ObservationQuery(action_description_core.ActionComponent):
    """
    Target, region, frame and modality describing a scoped observation request.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationQuery",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#modality",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#SensoryModality"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    modality: sensorimotor_events.SensoryModality | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#modality",
            functional=True,
        ).as_dict(),
    )
    """
    Modality
    """

    query_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Query frame
    """

    query_region: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Query region
    """

    query_target: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#queryTarget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Query target
    """


@dataclass(eq=False, kw_only=True)
class ObservationView(action_description_core.ActionComponent):
    """
    One indexed observation viewpoint; movement is a separate requirement.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationView",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewpoint",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#positionIndex",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
            ),
            definition=None,
        )

    view_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    View frame
    """

    view_region: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    View region
    """

    viewpoint: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#viewpoint",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Viewpoint
    """

    position_index: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#positionIndex",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#positiveInteger",
        ).as_dict(),
    )
    """
    Position index
    """


@dataclass(eq=False, kw_only=True)
class OrientationEstimate(action_description_core.ActionComponent):
    """
    Quaternion XYZW estimate description; normalization and uncertainty validation are external.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#OrientationEstimate",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#qwParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#qxParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#qyParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#qzParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    qw_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#qwParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Qw parameter
    """

    qx_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#qxParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Qx parameter
    """

    qy_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#qyParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Qy parameter
    """

    qz_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#qzParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Qz parameter
    """


@dataclass(eq=False, kw_only=True)
class PerceptionResultRecord(knowledge_context.ObservationEvidence):
    """
    Externally supplied, timestamped result record; not a physical event or accepted belief.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionResultRecord",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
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
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#answersQuery",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationQuery"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#outcome",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#ResultOutcome"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#resultFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    in_context: knowledge_context.KnowledgeContext | None = field(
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

    answers_query: ObservationQuery | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#answersQuery",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationQuery",
        ).as_dict(),
    )
    """
    Answers query
    """

    attention_state: AttentionState | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#attentionState",
            functional=True,
        ).as_dict(),
    )
    """
    Attention state
    """

    for_view: ObservationView | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#forView",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationView",
        ).as_dict(),
    )
    """
    For view
    """

    has_candidate: list[CandidateHypothesis] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#hasCandidate",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#CandidateHypothesis",
        ).as_dict(),
    )
    """
    Has candidate
    """

    has_image: list[Image] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#hasImage",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#Image",
        ).as_dict(),
    )
    """
    An image the perception result was found in.
    """

    outcome: ResultOutcome | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#outcome",
            functional=True,
        ).as_dict(),
    )
    """
    Outcome
    """

    result_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#resultFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Result frame
    """

    visibility_state: VisibilityState | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#visibilityState",
            functional=True,
        ).as_dict(),
    )
    """
    Visibility state
    """


@dataclass(eq=False, kw_only=True)
class PoseEstimate(action_description_core.ActionComponent):
    """
    Description of an estimated pose; separate from a desired robot-motion pose target and from an accepted world pose.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#PoseEstimate",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#estimateFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#xParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#yParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#zParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    estimate_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#estimateFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Estimate frame
    """

    orientation_estimate: OrientationEstimate | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#orientationEstimate",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#OrientationEstimate",
        ).as_dict(),
    )
    """
    Orientation estimate
    """

    x_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#xParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    X parameter
    """

    y_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#yParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Y parameter
    """

    z_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#zParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Z parameter
    """


@dataclass(eq=False, kw_only=True)
class SearchDescription(PerceptionAttentionDescription):
    """
    Bounded, ordered observation-view search; exhaustion is local to the declared scope.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#SearchDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#Searching",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#searchSpecification",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#SearchSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    search_specification: SearchSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#searchSpecification",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#SearchSpecification",
        ).as_dict(),
    )
    """
    Search specification
    """


@dataclass(eq=False, kw_only=True)
class SearchSpecification(action_description_core.ActionComponent):
    """
    Ordered observation views and an explicit attempt budget.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#SearchSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#attemptBudget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/perception-attention.owl#hasView",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationView"
                    ),
                ),
            ),
            definition=None,
        )

    attempt_budget: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#attemptBudget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Attempt budget
    """

    has_view: list[ObservationView] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#hasView",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/perception-attention.owl#ObservationView",
        ).as_dict(),
    )
    """
    Has view
    """


@dataclass(eq=False, kw_only=True)
class VisibilityAssessmentDescription(PerceptionAttentionDescription):
    """
    Resolve visibility within a scoped query; occlusion can be a successful assessment.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityAssessmentDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AnswersQueryProperty(ObjectPropertyDescriptor):
    """
    Answers query
    """


@dataclass(kw_only=True, eq=False)
class AttemptBudgetProperty(ObjectPropertyDescriptor):
    """
    Attempt budget
    """


@dataclass(kw_only=True, eq=False)
class BasedOnResultProperty(ObjectPropertyDescriptor):
    """
    Based on result
    """


@dataclass(kw_only=True, eq=False)
class CandidateEntityProperty(ObjectPropertyDescriptor):
    """
    Candidate entity
    """


@dataclass(kw_only=True, eq=False)
class CapturedByProperty(ObjectPropertyDescriptor):
    """
    The camera that captured the image, by the specification a record binds to the scene's camera.
    """


@dataclass(kw_only=True, eq=False)
class EstimateFrameProperty(ObjectPropertyDescriptor):
    """
    Estimate frame
    """


@dataclass(kw_only=True, eq=False)
class ForViewProperty(ObjectPropertyDescriptor):
    """
    For view
    """


@dataclass(kw_only=True, eq=False)
class HasCandidateProperty(ObjectPropertyDescriptor):
    """
    Has candidate
    """


@dataclass(kw_only=True, eq=False)
class HasImageProperty(ObjectPropertyDescriptor):
    """
    An image the perception result was found in.
    """


@dataclass(kw_only=True, eq=False)
class HasViewProperty(ObjectPropertyDescriptor):
    """
    Has view
    """


@dataclass(kw_only=True, eq=False)
class InImageProperty(ObjectPropertyDescriptor):
    """
    The image the region is a box of.
    """


@dataclass(kw_only=True, eq=False)
class OrientationEstimateProperty(ObjectPropertyDescriptor):
    """
    Orientation estimate
    """


@dataclass(kw_only=True, eq=False)
class PoseEstimateProperty(ObjectPropertyDescriptor):
    """
    Pose estimate
    """


@dataclass(kw_only=True, eq=False)
class ProposalContextProperty(ObjectPropertyDescriptor):
    """
    Proposal context
    """


@dataclass(kw_only=True, eq=False)
class ProposalRecordProperty(ObjectPropertyDescriptor):
    """
    Proposal record
    """


@dataclass(kw_only=True, eq=False)
class ProposedClaimProperty(ObjectPropertyDescriptor):
    """
    Proposed claim
    """


@dataclass(kw_only=True, eq=False)
class QueryProperty(action_description_core.HasComponentProperty):
    """
    Query
    """


@dataclass(kw_only=True, eq=False)
class QueryFrameProperty(ObjectPropertyDescriptor):
    """
    Query frame
    """


@dataclass(kw_only=True, eq=False)
class QueryRegionProperty(ObjectPropertyDescriptor):
    """
    Query region
    """


@dataclass(kw_only=True, eq=False)
class QueryTargetProperty(ObjectPropertyDescriptor):
    """
    Query target
    """


@dataclass(kw_only=True, eq=False)
class RegionProperty(ObjectPropertyDescriptor):
    """
    Region
    """


@dataclass(kw_only=True, eq=False)
class ResultFrameProperty(ObjectPropertyDescriptor):
    """
    Result frame
    """


@dataclass(kw_only=True, eq=False)
class SearchSpecificationProperty(action_description_core.HasComponentProperty):
    """
    Search specification
    """


@dataclass(kw_only=True, eq=False)
class ShowsEntityProperty(ObjectPropertyDescriptor):
    """
    The thing the region shows, by its specification.
    """


@dataclass(kw_only=True, eq=False)
class ViewFrameProperty(ObjectPropertyDescriptor):
    """
    View frame
    """


@dataclass(kw_only=True, eq=False)
class ViewRegionProperty(ObjectPropertyDescriptor):
    """
    View region
    """


@dataclass(kw_only=True, eq=False)
class ViewpointProperty(ObjectPropertyDescriptor):
    """
    Viewpoint
    """


# %% descriptor attachments

PerceptionResultRecord.in_context = knowledge_context.InContextProperty(
    domain=PerceptionResultRecord, field_name="in_context"
)
PerceptionResultRecord.in_record = knowledge_context.InRecordProperty(
    domain=PerceptionResultRecord, field_name="in_record"
)
PerceptionResultRecord.answers_query = AnswersQueryProperty(
    domain=PerceptionResultRecord, field_name="answers_query"
)
SearchSpecification.attempt_budget = AttemptBudgetProperty(
    domain=SearchSpecification, field_name="attempt_budget"
)
BeliefUpdateProposal.based_on_result = BasedOnResultProperty(
    domain=BeliefUpdateProposal, field_name="based_on_result"
)
CandidateHypothesis.candidate_entity = CandidateEntityProperty(
    domain=CandidateHypothesis, field_name="candidate_entity"
)
Image.captured_by = CapturedByProperty(domain=Image, field_name="captured_by")
PoseEstimate.estimate_frame = EstimateFrameProperty(
    domain=PoseEstimate, field_name="estimate_frame"
)
PerceptionResultRecord.for_view = ForViewProperty(
    domain=PerceptionResultRecord, field_name="for_view"
)
PerceptionResultRecord.has_candidate = HasCandidateProperty(
    domain=PerceptionResultRecord, field_name="has_candidate"
)
PerceptionResultRecord.has_image = HasImageProperty(
    domain=PerceptionResultRecord, field_name="has_image"
)
SearchSpecification.has_view = HasViewProperty(
    domain=SearchSpecification, field_name="has_view"
)
ImageRegion.in_image = InImageProperty(domain=ImageRegion, field_name="in_image")
PoseEstimate.orientation_estimate = OrientationEstimateProperty(
    domain=PoseEstimate, field_name="orientation_estimate"
)
CandidateHypothesis.pose_estimate = PoseEstimateProperty(
    domain=CandidateHypothesis, field_name="pose_estimate"
)
BeliefUpdateProposal.proposal_context = ProposalContextProperty(
    domain=BeliefUpdateProposal, field_name="proposal_context"
)
BeliefUpdateProposal.proposal_record = ProposalRecordProperty(
    domain=BeliefUpdateProposal, field_name="proposal_record"
)
BeliefUpdateProposal.proposed_claim = ProposedClaimProperty(
    domain=BeliefUpdateProposal, field_name="proposed_claim"
)
PerceptionAttentionDescription.query = QueryProperty(
    domain=PerceptionAttentionDescription, field_name="query"
)
ObservationQuery.query_frame = QueryFrameProperty(
    domain=ObservationQuery, field_name="query_frame"
)
ObservationQuery.query_region = QueryRegionProperty(
    domain=ObservationQuery, field_name="query_region"
)
ObservationQuery.query_target = QueryTargetProperty(
    domain=ObservationQuery, field_name="query_target"
)
PerceptionAttentionDescription.region = RegionProperty(
    domain=PerceptionAttentionDescription, field_name="region"
)
PerceptionResultRecord.result_frame = ResultFrameProperty(
    domain=PerceptionResultRecord, field_name="result_frame"
)
SearchDescription.search_specification = SearchSpecificationProperty(
    domain=SearchDescription, field_name="search_specification"
)
ImageRegion.shows_entity = ShowsEntityProperty(
    domain=ImageRegion, field_name="shows_entity"
)
ObservationView.view_frame = ViewFrameProperty(
    domain=ObservationView, field_name="view_frame"
)
ObservationView.view_region = ViewRegionProperty(
    domain=ObservationView, field_name="view_region"
)
ObservationView.viewpoint = ViewpointProperty(
    domain=ObservationView, field_name="viewpoint"
)
OrientationEstimate.qw_parameter = robot_motion.QwParameterProperty(
    domain=OrientationEstimate, field_name="qw_parameter"
)
OrientationEstimate.qx_parameter = robot_motion.QxParameterProperty(
    domain=OrientationEstimate, field_name="qx_parameter"
)
OrientationEstimate.qy_parameter = robot_motion.QyParameterProperty(
    domain=OrientationEstimate, field_name="qy_parameter"
)
OrientationEstimate.qz_parameter = robot_motion.QzParameterProperty(
    domain=OrientationEstimate, field_name="qz_parameter"
)
PerceptionAttentionDescription.reference_frame = robot_motion.ReferenceFrameProperty(
    domain=PerceptionAttentionDescription, field_name="reference_frame"
)
PoseEstimate.x_parameter = robot_motion.XParameterProperty(
    domain=PoseEstimate, field_name="x_parameter"
)
PoseEstimate.y_parameter = robot_motion.YParameterProperty(
    domain=PoseEstimate, field_name="y_parameter"
)
PoseEstimate.z_parameter = robot_motion.ZParameterProperty(
    domain=PoseEstimate, field_name="z_parameter"
)
