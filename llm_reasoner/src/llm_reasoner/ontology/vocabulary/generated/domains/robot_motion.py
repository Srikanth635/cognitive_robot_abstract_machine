"""


Generated from ``robot-motion.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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


class FeatureKind(OpenValuePartition):
    """
    A kind of part of a participant, with a frame of its own, that a motion places or computes its goal from, such as the mouth of a container.
    """

    DESTINATION_OPENING = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#DestinationOpening"
    )
    """
    The opening the content flows into the destination through, its frame at the opening's centre.
    """

    SOURCE_MOUTH = "http://aicor.knowledge/ontologies/pouring-action.owl#SourceMouth"
    """
    The opening the source's content flows out of, its frame at the opening's centre.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            FeatureKind.DESTINATION_OPENING: "http://aicor.knowledge/ontologies/pouring-action.owl",
            FeatureKind.SOURCE_MOUTH: "http://aicor.knowledge/ontologies/pouring-action.owl",
        }[self]


class FrameKind(OpenValuePartition):
    """
    A frame of a world named by what it belongs to rather than by its body, such as the tool frame of the arm carrying out a motion.
    """

    CONTROLLED_ROOT = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#ControlledRoot"
    )
    """
    The topmost frame the robot may move relative to: the world's root for a robot with a mobile base, the robot's own root otherwise.
    """

    TOOL_FRAME = "http://aicor.knowledge/ontologies/robot-motion.owl#ToolFrame"
    """
    The tool frame of the end effector of the arm carrying out the motion.
    """

    WORLD_ROOT = "http://aicor.knowledge/ontologies/robot-motion.owl#WorldRoot"
    """
    The root frame of the world.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            FrameKind.CONTROLLED_ROOT: "http://aicor.knowledge/ontologies/robot-motion.owl",
            FrameKind.TOOL_FRAME: "http://aicor.knowledge/ontologies/robot-motion.owl",
            FrameKind.WORLD_ROOT: "http://aicor.knowledge/ontologies/robot-motion.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class RobotMotionDescription(action_description_core.ActionDescription):
    """
    Intended robot-part motion; no occurring motion or robot model asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#RobotMotionDescription",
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
            ),
            definition=None,
        )

    bounds: list[MotionBounds] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#bounds",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#MotionBounds",
        ).as_dict(),
    )
    """
    Bounds
    """

    endpoint_error_parameter: list[action_description_core.ParameterSpecification] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/robot-motion.owl#endpointErrorParameter",
                functional=False,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
            ).as_dict(),
        )
    )
    """
    Endpoint error parameter
    """

    endpoint_tolerance_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#endpointToleranceParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Endpoint tolerance parameter
    """

    orientation_error_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#orientationErrorParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Orientation error parameter
    """

    orientation_tolerance_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#orientationToleranceParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Orientation tolerance parameter
    """

    tracking_error_parameter: list[action_description_core.ParameterSpecification] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/robot-motion.owl#trackingErrorParameter",
                functional=False,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
            ).as_dict(),
        )
    )
    """
    Tracking error parameter
    """

    tracking_tolerance_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#trackingToleranceParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Tracking tolerance parameter
    """


@dataclass(eq=False, kw_only=True)
class CartesianMotionDescription(RobotMotionDescription):
    """
    Motion toward a pose specification in an explicit reference frame.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#CartesianMotionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#CartesianPositioning",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl#CartesianTargetPose"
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
                                    iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl#CartesianPositioningManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl#CartesianPositioningManipulatorRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#poseTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasAllowGripperCollision"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGoal"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
            ),
        )

    pose_target: PoseTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#poseTarget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget",
        ).as_dict(),
    )
    """
    Pose target
    """


@dataclass(eq=False, kw_only=True)
class ConfigurationMotionDescription(RobotMotionDescription):
    """
    Motion toward a configuration of explicitly identified coordinates.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#ConfigurationMotionDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#configurationTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#ConfigurationTarget"
                    ),
                ),
            ),
            definition=None,
        )

    configuration_target: ConfigurationTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#configurationTarget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#ConfigurationTarget",
        ).as_dict(),
    )
    """
    Configuration target
    """


@dataclass(eq=False, kw_only=True)
class ConfigurationTarget(action_description_core.ActionComponent):
    """
    Descriptive configuration entries, without actual robot joint references.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#ConfigurationTarget",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#hasCoordinateTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateTarget"
                    ),
                ),
            ),
            definition=None,
        )

    has_coordinate_target: list[CoordinateTarget] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#hasCoordinateTarget",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateTarget",
        ).as_dict(),
    )
    """
    Has coordinate target
    """


@dataclass(eq=False, kw_only=True)
class CoordinateSpecification(action_description_core.ActionComponent):
    """
    Abstract coordinate identity and linear or angular kind; grounding is injected.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinateKey",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinateKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    coordinate_key: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinateKey",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Coordinate key
    """

    coordinate_kind: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinateKind",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Coordinate kind
    """


@dataclass(eq=False, kw_only=True)
class CoordinateTarget(action_description_core.ActionComponent):
    """
    Target parameter and error/tolerance parameters for one coordinate.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateTarget",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#coordinate",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateSpecification"
                    ),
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

    coordinate: CoordinateSpecification | None = field(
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
class FrameSpecification(action_description_core.EntitySpecification):
    """
    Description of a reference frame; no world transform is asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class GripperApertureChangeDescription(ConfigurationMotionDescription):
    """
    Bringing a two-fingered gripper's fingertips to a given distance apart.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#GripperApertureChangeDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#GripperApertureChange",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/robot-motion.owl#FingertipSeparation",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/robot-motion.owl#FingertipSqueezeDepth",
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
                                    iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl#GripperApertureChangeManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl#GripperApertureChangeManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGoal"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class GripperConfigurationChangeDescription(ConfigurationMotionDescription):
    """
    Bringing a gripper's joints into a commanded configuration, such as open or closed.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#GripperConfigurationChangeDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#GripperConfigurationChange",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl#GripperTargetConfiguration"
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
                                    iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl#GripperConfigurationChangeManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl#GripperConfigurationChangeManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGoal"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGripperGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class JointRepositioningDescription(ConfigurationMotionDescription):
    """
    Bringing joints, such as a torso's, into a named configuration.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#JointRepositioningDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#JointRepositioning",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/robot-motion.owl#TorsoHeightSetting",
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
                                    iri="http://aicor.knowledge/ontologies/joint-repositioning-action.owl#JointRepositioningManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/joint-repositioning-action.owl#JointRepositioningManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MotionBounds(action_description_core.ConstraintSpecification):
    """
    Descriptive speed and acceleration bounds, not proof of trajectory feasibility.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#MotionBounds",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    acceleration_limit: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#accelerationLimit",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Acceleration limit
    """

    speed_limit: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#speedLimit",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Speed limit
    """


@dataclass(eq=False, kw_only=True)
class MotionMonitor(DescriptionEntity):
    """
    A node of a motion statechart that observes whether a condition of the robot's motion holds, such as a pose being reached, and moves nothing itself.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#MotionMonitor",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(),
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


@dataclass(eq=False, kw_only=True)
class OrientationTarget(action_description_core.ActionComponent):
    """
    Quaternion XYZW parameter descriptions; no actual orientation measurement.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#OrientationTarget",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#orientationConvention",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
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

    orientation_convention: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#orientationConvention",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Orientation convention
    """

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
class PathFollowingDescription(RobotMotionDescription):
    """
    Motion following ordered pose waypoints; endpoint arrival alone does not establish tracking.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#PathFollowingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#PosePathFollowing",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl#FollowedPosePath"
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
                                    iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl#PosePathFollowingManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl#PosePathFollowingManipulatorRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#pathTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#PathSpecification"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl",
                ),
            ),
        )

    path_target: PathSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#pathTarget",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PathSpecification",
        ).as_dict(),
    )
    """
    Path target
    """


@dataclass(eq=False, kw_only=True)
class PathSpecification(action_description_core.ActionComponent):
    """
    Ordered waypoint specifications without a timing or interpolation default.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#PathSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#hasWaypoint",
                    quantifier=Quantifier.MINIMUM,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#WaypointSpecification"
                    ),
                    cardinality=2,
                ),
            ),
            definition=None,
        )

    has_waypoint: list[WaypointSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#hasWaypoint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#WaypointSpecification",
        ).as_dict(),
    )
    """
    Has waypoint
    """


@dataclass(eq=False, kw_only=True)
class PoseTarget(action_description_core.ActionComponent):
    """
    Desired position and optional orientation, relative to an explicit frame specification.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#position",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#PositionTarget"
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

    orientation: OrientationTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#orientation",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#OrientationTarget",
        ).as_dict(),
    )
    """
    Orientation
    """

    position: PositionTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#position",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PositionTarget",
        ).as_dict(),
    )
    """
    Position
    """

    reference_frame: FrameSpecification | None = field(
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
class PositionTarget(action_description_core.ActionComponent):
    """
    Three scalar position parameters in the containing pose reference frame.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#PositionTarget",
            linked_terms=(),
            restrictions=(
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
class StowingDescription(ConfigurationMotionDescription):
    """
    Bringing arms into a configuration that keeps them out of the way, such as for driving.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#StowingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/robot-motion.owl#Stowing",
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
                                    iri="http://aicor.knowledge/ontologies/stowing-action.owl#StowingManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/stowing-action.owl#StowingManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasMaxJointVelocity"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/stowing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class WaypointSpecification(action_description_core.ActionComponent):
    """
    An indexed pose target in a path.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#WaypointSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#positionIndex",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.w3.org/2001/XMLSchema#positiveInteger"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/robot-motion.owl#waypointPose",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget"
                    ),
                ),
            ),
            definition=None,
        )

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

    waypoint_pose: PoseTarget | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/robot-motion.owl#waypointPose",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget",
        ).as_dict(),
    )
    """
    Waypoint pose
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AccelerationLimitProperty(ObjectPropertyDescriptor):
    """
    Acceleration limit
    """


@dataclass(kw_only=True, eq=False)
class BoundsProperty(action_description_core.HasComponentProperty):
    """
    Bounds
    """


@dataclass(kw_only=True, eq=False)
class ConfigurationTargetProperty(action_description_core.HasComponentProperty):
    """
    Configuration target
    """


@dataclass(kw_only=True, eq=False)
class CoordinateProperty(ObjectPropertyDescriptor):
    """
    Coordinate
    """


@dataclass(kw_only=True, eq=False)
class EndpointErrorParameterProperty(ObjectPropertyDescriptor):
    """
    Endpoint error parameter
    """


@dataclass(kw_only=True, eq=False)
class EndpointToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    Endpoint tolerance parameter
    """


@dataclass(kw_only=True, eq=False)
class ErrorParameterProperty(ObjectPropertyDescriptor):
    """
    Error parameter
    """


@dataclass(kw_only=True, eq=False)
class HasCoordinateTargetProperty(ObjectPropertyDescriptor):
    """
    Has coordinate target
    """


@dataclass(kw_only=True, eq=False)
class HasWaypointProperty(ObjectPropertyDescriptor):
    """
    Has waypoint
    """


@dataclass(kw_only=True, eq=False)
class OrientationProperty(ObjectPropertyDescriptor):
    """
    Orientation
    """


@dataclass(kw_only=True, eq=False)
class OrientationErrorParameterProperty(ObjectPropertyDescriptor):
    """
    Orientation error parameter
    """


@dataclass(kw_only=True, eq=False)
class OrientationToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    Orientation tolerance parameter
    """


@dataclass(kw_only=True, eq=False)
class PathTargetProperty(action_description_core.HasComponentProperty):
    """
    Path target
    """


@dataclass(kw_only=True, eq=False)
class PoseTargetProperty(action_description_core.HasComponentProperty):
    """
    Pose target
    """


@dataclass(kw_only=True, eq=False)
class PositionProperty(ObjectPropertyDescriptor):
    """
    Position
    """


@dataclass(kw_only=True, eq=False)
class QwParameterProperty(ObjectPropertyDescriptor):
    """
    Qw parameter
    """


@dataclass(kw_only=True, eq=False)
class QxParameterProperty(ObjectPropertyDescriptor):
    """
    Qx parameter
    """


@dataclass(kw_only=True, eq=False)
class QyParameterProperty(ObjectPropertyDescriptor):
    """
    Qy parameter
    """


@dataclass(kw_only=True, eq=False)
class QzParameterProperty(ObjectPropertyDescriptor):
    """
    Qz parameter
    """


@dataclass(kw_only=True, eq=False)
class ReferenceFrameProperty(ObjectPropertyDescriptor):
    """
    Reference frame
    """


@dataclass(kw_only=True, eq=False)
class SpeedLimitProperty(ObjectPropertyDescriptor):
    """
    Speed limit
    """


@dataclass(kw_only=True, eq=False)
class TargetParameterProperty(ObjectPropertyDescriptor):
    """
    Target parameter
    """


@dataclass(kw_only=True, eq=False)
class ToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    Tolerance parameter
    """


@dataclass(kw_only=True, eq=False)
class TrackingErrorParameterProperty(ObjectPropertyDescriptor):
    """
    Tracking error parameter
    """


@dataclass(kw_only=True, eq=False)
class TrackingToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    Tracking tolerance parameter
    """


@dataclass(kw_only=True, eq=False)
class WaypointPoseProperty(ObjectPropertyDescriptor):
    """
    Waypoint pose
    """


@dataclass(kw_only=True, eq=False)
class XParameterProperty(ObjectPropertyDescriptor):
    """
    X parameter
    """


@dataclass(kw_only=True, eq=False)
class YParameterProperty(ObjectPropertyDescriptor):
    """
    Y parameter
    """


@dataclass(kw_only=True, eq=False)
class ZParameterProperty(ObjectPropertyDescriptor):
    """
    Z parameter
    """


# %% descriptor attachments

MotionMonitor.requires_capability = action_description_core.RequiresCapabilityProperty(
    domain=MotionMonitor, field_name="requires_capability"
)
MotionBounds.acceleration_limit = AccelerationLimitProperty(
    domain=MotionBounds, field_name="acceleration_limit"
)
RobotMotionDescription.bounds = BoundsProperty(
    domain=RobotMotionDescription, field_name="bounds"
)
ConfigurationMotionDescription.configuration_target = ConfigurationTargetProperty(
    domain=ConfigurationMotionDescription, field_name="configuration_target"
)
CoordinateTarget.coordinate = CoordinateProperty(
    domain=CoordinateTarget, field_name="coordinate"
)
RobotMotionDescription.endpoint_error_parameter = EndpointErrorParameterProperty(
    domain=RobotMotionDescription, field_name="endpoint_error_parameter"
)
RobotMotionDescription.endpoint_tolerance_parameter = (
    EndpointToleranceParameterProperty(
        domain=RobotMotionDescription, field_name="endpoint_tolerance_parameter"
    )
)
CoordinateTarget.error_parameter = ErrorParameterProperty(
    domain=CoordinateTarget, field_name="error_parameter"
)
ConfigurationTarget.has_coordinate_target = HasCoordinateTargetProperty(
    domain=ConfigurationTarget, field_name="has_coordinate_target"
)
PathSpecification.has_waypoint = HasWaypointProperty(
    domain=PathSpecification, field_name="has_waypoint"
)
PoseTarget.orientation = OrientationProperty(
    domain=PoseTarget, field_name="orientation"
)
RobotMotionDescription.orientation_error_parameter = OrientationErrorParameterProperty(
    domain=RobotMotionDescription, field_name="orientation_error_parameter"
)
RobotMotionDescription.orientation_tolerance_parameter = (
    OrientationToleranceParameterProperty(
        domain=RobotMotionDescription, field_name="orientation_tolerance_parameter"
    )
)
PathFollowingDescription.path_target = PathTargetProperty(
    domain=PathFollowingDescription, field_name="path_target"
)
CartesianMotionDescription.pose_target = PoseTargetProperty(
    domain=CartesianMotionDescription, field_name="pose_target"
)
PoseTarget.position = PositionProperty(domain=PoseTarget, field_name="position")
OrientationTarget.qw_parameter = QwParameterProperty(
    domain=OrientationTarget, field_name="qw_parameter"
)
OrientationTarget.qx_parameter = QxParameterProperty(
    domain=OrientationTarget, field_name="qx_parameter"
)
OrientationTarget.qy_parameter = QyParameterProperty(
    domain=OrientationTarget, field_name="qy_parameter"
)
OrientationTarget.qz_parameter = QzParameterProperty(
    domain=OrientationTarget, field_name="qz_parameter"
)
PoseTarget.reference_frame = ReferenceFrameProperty(
    domain=PoseTarget, field_name="reference_frame"
)
MotionBounds.speed_limit = SpeedLimitProperty(
    domain=MotionBounds, field_name="speed_limit"
)
CoordinateTarget.target_parameter = TargetParameterProperty(
    domain=CoordinateTarget, field_name="target_parameter"
)
CoordinateTarget.tolerance_parameter = ToleranceParameterProperty(
    domain=CoordinateTarget, field_name="tolerance_parameter"
)
RobotMotionDescription.tracking_error_parameter = TrackingErrorParameterProperty(
    domain=RobotMotionDescription, field_name="tracking_error_parameter"
)
RobotMotionDescription.tracking_tolerance_parameter = (
    TrackingToleranceParameterProperty(
        domain=RobotMotionDescription, field_name="tracking_tolerance_parameter"
    )
)
WaypointSpecification.waypoint_pose = WaypointPoseProperty(
    domain=WaypointSpecification, field_name="waypoint_pose"
)
PositionTarget.x_parameter = XParameterProperty(
    domain=PositionTarget, field_name="x_parameter"
)
PositionTarget.y_parameter = YParameterProperty(
    domain=PositionTarget, field_name="y_parameter"
)
PositionTarget.z_parameter = ZParameterProperty(
    domain=PositionTarget, field_name="z_parameter"
)
