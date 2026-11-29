"""


Generated from ``object-manipulation.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.domains import robot_motion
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
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% classes


@dataclass(eq=False, kw_only=True)
class ObjectManipulationDescription(action_description_core.ActionDescription):
    """
    Intended interaction with a described object; no occurring action, object or robot asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ObjectManipulationDescription",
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
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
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
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#requiresMotion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulationMotionRequirement"
                    ),
                ),
            ),
            definition=None,
        )

    requires_motion: list[ManipulationMotionRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#requiresMotion",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulationMotionRequirement",
        ).as_dict(),
    )
    """
    A kind of motion, with the entity it controls, that the manipulation requires.
    """

    target_region: TargetRegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#targetRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#TargetRegionSpecification",
        ).as_dict(),
    )
    """
    The region the object is to be brought to.
    """


@dataclass(eq=False, kw_only=True)
class FixationDescription(ObjectManipulationDescription):
    """
    Maintain holding and an object pose constraint over an evaluation interval.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#FixationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#Fixating",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/fixating-action.owl#FixationManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/fixating-action.owl#FixationManipulatorRole"
                        ),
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
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#anchorFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    anchor_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#anchorFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Anchor frame
    """


@dataclass(eq=False, kw_only=True)
class GraspAcquisitionDescription(ObjectManipulationDescription):
    """
    Acquire an explicitly assessed hold and contact; no lifting is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#GraspAcquisitionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#GraspAcquisition",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ApproachClearance",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumFinalApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumGraspClosingSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumLiftSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPreApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ObjectSlidingFriction",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#RetreatDistance",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/grasping-action.owl#GraspAcquisitionManipulatorRole"
                                ),
                            )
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/grasping-action.owl#GraspAcquisitionThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/grasping-action.owl#GraspAcquisitionManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspDetectionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspStallMinimumTime"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTolerateGraspStall"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class HoldingDescription(ObjectManipulationDescription):
    """
    Maintain a hold over an explicit externally evaluated interval.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#HoldingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#evaluationContext",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext"
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ManipulationMotionRequirement(action_description_core.ActionComponent):
    """
    Abstract motion kind and controlled entity required by manipulation; no provider binding or motion execution.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulationMotionRequirement",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#motionControlledEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#motionKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionKind"
                    ),
                ),
            ),
            definition=None,
        )

    motion_controlled_entity: action_description_core.EntitySpecification | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/object-manipulation.owl#motionControlledEntity",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
            ).as_dict(),
        )
    )
    """
    Motion controlled entity
    """

    motion_kind: action_description_core.ActionKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#motionKind",
            functional=True,
        ).as_dict(),
    )
    """
    Motion kind
    """

    motion_target: TargetRegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#motionTarget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#TargetRegionSpecification",
        ).as_dict(),
    )
    """
    Motion target
    """


@dataclass(eq=False, kw_only=True)
class PickupDescription(ObjectManipulationDescription):
    """
    Acquire or retain a hold and lift clear of an initial support. Bounded supported pickup profile: pre-state graspability and initial support must reference the intended object. Success requires a hold, separation from initial support, and clearance; the declared conjunctive goal must follow from these success conditions. Current hold-loss evidence references the same manipulator/object. A hold alone is not pickup; missing support evidence is not separation.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#PickupDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#PickingUp",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ApproachClearance",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumFinalApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumGraspClosingSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumLiftSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPreApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ObjectSlidingFriction",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#RetreatDistance",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/pickup-action.owl#PickupManipulatorRole"
                                ),
                            )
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/pickup-action.owl#PickupThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#SupportRole"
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
                            iri="http://aicor.knowledge/ontologies/pickup-action.owl#PickupManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspDetectionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspStallMinimumTime"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasReattachesInWorldModel"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTolerateGraspStall"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PlacementDescription(ObjectManipulationDescription):
    """
    Place at a target with stable support, release and manipulator clearance. Bounded supported-place-and-clear profile: pre-state holding references the intended manipulator/object. Success requires stable destination support, target-region arrival, explicit release and manipulator clearance; the declared conjunctive goal must follow from these success conditions. Current support-instability evidence references this object/destination support. Release alone is not placement.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#PlacementDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#Placing",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementTargetPose"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ApproachClearance",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPlacingSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumReleaseOpeningSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumRetractSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumTransportSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#RetreatDistance",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementManipulatorRole"
                                ),
                            )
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#SupportRole"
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
                            iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementManipulatorRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#targetRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/object-manipulation.owl#TargetRegionSpecification"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspDetectionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspReleaseThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasReattachesInWorldModel"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ReachingDescription(ObjectManipulationDescription):
    """
    Reach an intended target region; establishes no grasp.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ReachingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#Reaching",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#ApproachClearance",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumFinalApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPreApproachSpeed",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/object-manipulation.owl#RetreatDistance",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/reaching-action.owl#ReachingManipulatorRole"
                                ),
                            )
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/reaching-action.owl#ReachingThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/reaching-action.owl#ReachingManipulatorRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#targetRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/object-manipulation.owl#TargetRegionSpecification"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGraspDetectionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOpenGripperAtPrePose"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasReverseReachOrder"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ReleaseDescription(ObjectManipulationDescription):
    """
    Cease holding; support or placement is not implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ReleaseDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class TargetRegionSpecification(action_description_core.EntitySpecification):
    """
    Described target region, optionally specified by a robot-motion pose target.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#TargetRegionSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    pose_specification: list[robot_motion.PoseTarget] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/object-manipulation.owl#poseSpecification",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget",
        ).as_dict(),
    )
    """
    Pose specification
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AnchorFrameProperty(ObjectPropertyDescriptor):
    """
    Anchor frame
    """


@dataclass(kw_only=True, eq=False)
class MotionControlledEntityProperty(ObjectPropertyDescriptor):
    """
    Motion controlled entity
    """


@dataclass(kw_only=True, eq=False)
class MotionTargetProperty(ObjectPropertyDescriptor):
    """
    Motion target
    """


@dataclass(kw_only=True, eq=False)
class PoseSpecificationProperty(ObjectPropertyDescriptor):
    """
    Pose specification
    """


@dataclass(kw_only=True, eq=False)
class RequiresMotionProperty(action_description_core.HasComponentProperty):
    """
    A kind of motion, with the entity it controls, that the manipulation requires.
    """


@dataclass(kw_only=True, eq=False)
class TargetRegionProperty(ObjectPropertyDescriptor):
    """
    The region the object is to be brought to.
    """


# %% descriptor attachments

FixationDescription.anchor_frame = AnchorFrameProperty(
    domain=FixationDescription, field_name="anchor_frame"
)
ManipulationMotionRequirement.motion_controlled_entity = MotionControlledEntityProperty(
    domain=ManipulationMotionRequirement, field_name="motion_controlled_entity"
)
ManipulationMotionRequirement.motion_target = MotionTargetProperty(
    domain=ManipulationMotionRequirement, field_name="motion_target"
)
TargetRegionSpecification.pose_specification = PoseSpecificationProperty(
    domain=TargetRegionSpecification, field_name="pose_specification"
)
ObjectManipulationDescription.requires_motion = RequiresMotionProperty(
    domain=ObjectManipulationDescription, field_name="requires_motion"
)
ObjectManipulationDescription.target_region = TargetRegionProperty(
    domain=ObjectManipulationDescription, field_name="target_region"
)
