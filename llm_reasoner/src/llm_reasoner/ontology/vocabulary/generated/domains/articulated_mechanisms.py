"""


Generated from ``articulated-mechanisms.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.domains import object_manipulation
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
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class JointKind(OpenValuePartition):
    """
    Joint model category; this first engineering profile supports bounded revolute and prismatic coordinates.
    """

    PRISMATIC = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#Prismatic"
    """
    Prismatic joint
    """

    REVOLUTE = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#Revolute"
    """
    Revolute joint
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            JointKind.PRISMATIC: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            JointKind.REVOLUTE: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ArticulatedMechanismDescription(action_description_core.ActionDescription):
    """
    World-independent requirements for a mechanism action; no actuation or execution authorization.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ArticulatedMechanismDescription",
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
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasSuccessCriterion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#SuccessCriterion"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#actuationPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#mechanism",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#verificationPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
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
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasPhaseStructure",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseStructure"
                    ),
                ),
            ),
            definition=None,
        )

    actuation_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#actuationPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Actuation phase
    """

    engagement_description: object_manipulation.ObjectManipulationDescription | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#engagementDescription",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/object-manipulation.owl#ObjectManipulationDescription",
            ).as_dict(),
        )
    )
    """
    Engagement manipulation description
    """

    mechanism: MechanismSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#mechanism",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismSpecification",
        ).as_dict(),
    )
    """
    Mechanism
    """

    verification_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#verificationPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Verification phase
    """


@dataclass(eq=False, kw_only=True)
class AxisSpecification(action_description_core.ActionComponent):
    """
    An oriented axis expressed in the mechanism reference frame; optional numeric components require normalization checking.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#AxisSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axisFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axisOrigin",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#PositionTarget"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#xAxisParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#yAxisParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#zAxisParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    axis_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axisFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Axis frame
    """

    axis_origin: robot_motion.PositionTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axisOrigin",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PositionTarget",
        ).as_dict(),
    )
    """
    Axis origin
    """

    x_axis_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#xAxisParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    X axis component
    """

    y_axis_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#yAxisParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Y axis component
    """

    z_axis_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#zAxisParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Z axis component
    """


@dataclass(eq=False, kw_only=True)
class ConfigurationChangeDescription(ArticulatedMechanismDescription):
    """
    Reach an explicitly requested bounded joint coordinate; endpoint evidence does not prove safe path traversal.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ConfigurationChangeDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#engagementPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#latchReleaseRequired",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#boolean"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#errorParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#targetParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#toleranceParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    engagement_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#engagementPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Engagement phase
    """

    latch_release_required: bool | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#latchReleaseRequired",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#boolean",
        ).as_dict(),
    )
    """
    Latch release required for this motion
    """

    error_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#errorParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Error parameter
    """

    target_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#targetParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Target parameter
    """

    tolerance_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#toleranceParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Tolerance parameter
    """


@dataclass(eq=False, kw_only=True)
class ClosingDescription(ConfigurationChangeDescription):
    """
    Reach the declared closed configuration; does not entail latch securing or locking.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosingMechanism",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ReleaseClearance",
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
                                    iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingInstrumentRole"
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingManipulatorRole"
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
                                    iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasClosedJointPosition"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class JointSpecification(action_description_core.ActionComponent):
    """
    A descriptive bounded revolute or prismatic joint with explicit coordinate convention, origin, axis and limits.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#JointSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axis",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#AxisSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#closedCoordinate",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#jointKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#JointKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#lowerLimit",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#openCoordinate",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#openingDirection",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#integer"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#upperLimit",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinate",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    axis: AxisSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#axis",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#AxisSpecification",
        ).as_dict(),
    )
    """
    Axis
    """

    closed_coordinate: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#closedCoordinate",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Closed coordinate
    """

    joint_kind: JointKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#jointKind",
            functional=True,
        ).as_dict(),
    )
    """
    Joint kind
    """

    lower_limit: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#lowerLimit",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Lower coordinate limit
    """

    open_coordinate: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#openCoordinate",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Open coordinate
    """

    opening_direction: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#openingDirection",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#integer",
        ).as_dict(),
    )
    """
    Opening coordinate direction
    """

    upper_limit: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#upperLimit",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Upper coordinate limit
    """

    coordinate: robot_motion.CoordinateSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinate",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateSpecification",
        ).as_dict(),
    )
    """
    Coordinate
    """


@dataclass(eq=False, kw_only=True)
class LatchReleaseDescription(ArticulatedMechanismDescription):
    """
    Establish positive released-latch evidence; no panel movement is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchReleaseDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class LatchSecuringDescription(ArticulatedMechanismDescription):
    """
    Establish positive secured-latch evidence with an explicit closed-configuration precondition; no security rating or lock authorization implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchSecuringDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class LatchSpecification(action_description_core.EntitySpecification):
    """
    Describes a latch belonging to a mechanism. Released and secured require separate positive evidence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#latchOf",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    latch_of: MechanismSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#latchOf",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismSpecification",
        ).as_dict(),
    )
    """
    Latch of
    """


@dataclass(eq=False, kw_only=True)
class MechanismSpecification(action_description_core.ActionComponent):
    """
    Describes a bounded single-coordinate articulated assembly, not a physical assembly or kinematic solver.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#describesAssembly",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#fixedPart",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#joint",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#JointSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#movingPart",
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

    describes_assembly: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#describesAssembly",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Describes assembly
    """

    fixed_part: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#fixedPart",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Fixed part
    """

    handle: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#handle",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Handle
    """

    joint: JointSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#joint",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#JointSpecification",
        ).as_dict(),
    )
    """
    Joint
    """

    latch: LatchSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#latch",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchSpecification",
        ).as_dict(),
    )
    """
    Latch
    """

    moving_part: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#movingPart",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Moving part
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
class OpeningDescription(ConfigurationChangeDescription):
    """
    Reach the declared open configuration, which need not be the positive direction or a hard limit.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpeningDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpeningMechanism",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ReleaseClearance",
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
                                    iri="http://aicor.knowledge/ontologies/opening-action.owl#OpeningInstrumentRole"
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/opening-action.owl#OpeningManipulatorRole"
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
                                    iri="http://aicor.knowledge/ontologies/opening-action.owl#OpeningThemeRole"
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
                            iri="http://aicor.knowledge/ontologies/opening-action.owl#OpeningManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/opening-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/opening-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/opening-action.owl",
                ),
            ),
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class ActuationPhaseProperty(ObjectPropertyDescriptor):
    """
    Actuation phase
    """


@dataclass(kw_only=True, eq=False)
class AxisProperty(ObjectPropertyDescriptor):
    """
    Axis
    """


@dataclass(kw_only=True, eq=False)
class AxisFrameProperty(ObjectPropertyDescriptor):
    """
    Axis frame
    """


@dataclass(kw_only=True, eq=False)
class AxisOriginProperty(ObjectPropertyDescriptor):
    """
    Axis origin
    """


@dataclass(kw_only=True, eq=False)
class ClosedCoordinateProperty(ObjectPropertyDescriptor):
    """
    Closed coordinate
    """


@dataclass(kw_only=True, eq=False)
class DescribesAssemblyProperty(ObjectPropertyDescriptor):
    """
    Describes assembly
    """


@dataclass(kw_only=True, eq=False)
class EngagementDescriptionProperty(ObjectPropertyDescriptor):
    """
    Engagement manipulation description
    """


@dataclass(kw_only=True, eq=False)
class EngagementPhaseProperty(ObjectPropertyDescriptor):
    """
    Engagement phase
    """


@dataclass(kw_only=True, eq=False)
class ErrorCoordinateProperty(ObjectPropertyDescriptor):
    """
    Error coordinate
    """


@dataclass(kw_only=True, eq=False)
class ErrorTargetProperty(ObjectPropertyDescriptor):
    """
    Error reference target
    """


@dataclass(kw_only=True, eq=False)
class FixedPartProperty(ObjectPropertyDescriptor):
    """
    Fixed part
    """


@dataclass(kw_only=True, eq=False)
class HandleProperty(ObjectPropertyDescriptor):
    """
    Handle
    """


@dataclass(kw_only=True, eq=False)
class JointProperty(ObjectPropertyDescriptor):
    """
    Joint
    """


@dataclass(kw_only=True, eq=False)
class LatchProperty(ObjectPropertyDescriptor):
    """
    Latch
    """


@dataclass(kw_only=True, eq=False)
class LatchOfProperty(ObjectPropertyDescriptor):
    """
    Latch of
    """


@dataclass(kw_only=True, eq=False)
class LowerLimitProperty(ObjectPropertyDescriptor):
    """
    Lower coordinate limit
    """


@dataclass(kw_only=True, eq=False)
class MechanismProperty(ObjectPropertyDescriptor):
    """
    Mechanism
    """


@dataclass(kw_only=True, eq=False)
class MovingPartProperty(ObjectPropertyDescriptor):
    """
    Moving part
    """


@dataclass(kw_only=True, eq=False)
class OpenCoordinateProperty(ObjectPropertyDescriptor):
    """
    Open coordinate
    """


@dataclass(kw_only=True, eq=False)
class UpperLimitProperty(ObjectPropertyDescriptor):
    """
    Upper coordinate limit
    """


@dataclass(kw_only=True, eq=False)
class VerificationPhaseProperty(ObjectPropertyDescriptor):
    """
    Verification phase
    """


@dataclass(kw_only=True, eq=False)
class XAxisParameterProperty(ObjectPropertyDescriptor):
    """
    X axis component
    """


@dataclass(kw_only=True, eq=False)
class YAxisParameterProperty(ObjectPropertyDescriptor):
    """
    Y axis component
    """


@dataclass(kw_only=True, eq=False)
class ZAxisParameterProperty(ObjectPropertyDescriptor):
    """
    Z axis component
    """


# %% descriptor attachments

ArticulatedMechanismDescription.actuation_phase = ActuationPhaseProperty(
    domain=ArticulatedMechanismDescription, field_name="actuation_phase"
)
JointSpecification.axis = AxisProperty(domain=JointSpecification, field_name="axis")
AxisSpecification.axis_frame = AxisFrameProperty(
    domain=AxisSpecification, field_name="axis_frame"
)
AxisSpecification.axis_origin = AxisOriginProperty(
    domain=AxisSpecification, field_name="axis_origin"
)
JointSpecification.closed_coordinate = ClosedCoordinateProperty(
    domain=JointSpecification, field_name="closed_coordinate"
)
MechanismSpecification.describes_assembly = DescribesAssemblyProperty(
    domain=MechanismSpecification, field_name="describes_assembly"
)
ArticulatedMechanismDescription.engagement_description = EngagementDescriptionProperty(
    domain=ArticulatedMechanismDescription, field_name="engagement_description"
)
ConfigurationChangeDescription.engagement_phase = EngagementPhaseProperty(
    domain=ConfigurationChangeDescription, field_name="engagement_phase"
)
action_description_core.ParameterSpecification.error_coordinate = (
    ErrorCoordinateProperty(
        domain=action_description_core.ParameterSpecification,
        field_name="error_coordinate",
    )
)
action_description_core.ParameterSpecification.error_target = ErrorTargetProperty(
    domain=action_description_core.ParameterSpecification, field_name="error_target"
)
MechanismSpecification.fixed_part = FixedPartProperty(
    domain=MechanismSpecification, field_name="fixed_part"
)
MechanismSpecification.handle = HandleProperty(
    domain=MechanismSpecification, field_name="handle"
)
MechanismSpecification.joint = JointProperty(
    domain=MechanismSpecification, field_name="joint"
)
MechanismSpecification.latch = LatchProperty(
    domain=MechanismSpecification, field_name="latch"
)
LatchSpecification.latch_of = LatchOfProperty(
    domain=LatchSpecification, field_name="latch_of"
)
JointSpecification.lower_limit = LowerLimitProperty(
    domain=JointSpecification, field_name="lower_limit"
)
ArticulatedMechanismDescription.mechanism = MechanismProperty(
    domain=ArticulatedMechanismDescription, field_name="mechanism"
)
MechanismSpecification.moving_part = MovingPartProperty(
    domain=MechanismSpecification, field_name="moving_part"
)
JointSpecification.open_coordinate = OpenCoordinateProperty(
    domain=JointSpecification, field_name="open_coordinate"
)
JointSpecification.upper_limit = UpperLimitProperty(
    domain=JointSpecification, field_name="upper_limit"
)
ArticulatedMechanismDescription.verification_phase = VerificationPhaseProperty(
    domain=ArticulatedMechanismDescription, field_name="verification_phase"
)
AxisSpecification.x_axis_parameter = XAxisParameterProperty(
    domain=AxisSpecification, field_name="x_axis_parameter"
)
AxisSpecification.y_axis_parameter = YAxisParameterProperty(
    domain=AxisSpecification, field_name="y_axis_parameter"
)
AxisSpecification.z_axis_parameter = ZAxisParameterProperty(
    domain=AxisSpecification, field_name="z_axis_parameter"
)
JointSpecification.coordinate = robot_motion.CoordinateProperty(
    domain=JointSpecification, field_name="coordinate"
)
ConfigurationChangeDescription.error_parameter = robot_motion.ErrorParameterProperty(
    domain=ConfigurationChangeDescription, field_name="error_parameter"
)
MechanismSpecification.reference_frame = robot_motion.ReferenceFrameProperty(
    domain=MechanismSpecification, field_name="reference_frame"
)
ConfigurationChangeDescription.target_parameter = robot_motion.TargetParameterProperty(
    domain=ConfigurationChangeDescription, field_name="target_parameter"
)
ConfigurationChangeDescription.tolerance_parameter = (
    robot_motion.ToleranceParameterProperty(
        domain=ConfigurationChangeDescription, field_name="tolerance_parameter"
    )
)
