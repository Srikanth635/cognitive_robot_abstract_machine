"""


Generated from ``mobility-navigation.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.core import knowledge_context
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


class MobilityStageRole(OpenValuePartition):
    """
    Mobility stage role
    """

    ENTERING_CABIN = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#EnteringCabin"
    )
    """
    Entering Cabin
    """

    EXITING_CABIN = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitingCabin"
    )
    """
    Exiting Cabin
    """

    RIDING_CABIN = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#RidingCabin"
    )
    """
    Riding Cabin
    """

    WAIT_FOR_ENTRY = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#WaitForEntry"
    )
    """
    Wait For Entry
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MobilityStageRole.ENTERING_CABIN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            MobilityStageRole.EXITING_CABIN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            MobilityStageRole.RIDING_CABIN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            MobilityStageRole.WAIT_FOR_ENTRY: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class CabinSpecification(action_description_core.EntitySpecification):
    """
    Description of an elevator cabin.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#partOfFacility",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#TransitionFacilitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    part_of_facility: TransitionFacilitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#partOfFacility",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#TransitionFacilitySpecification",
        ).as_dict(),
    )
    """
    Part of facility
    """


@dataclass(eq=False, kw_only=True)
class DoorSpecification(action_description_core.EntitySpecification):
    """
    Description of a door relevant to entry or exit.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MobilityDescription(action_description_core.ActionDescription):
    """
    Intended relocation or orientation of a robot description; no occurring action asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#MobilityDescription",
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
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#AgentRole"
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
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#clearanceParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#footprint",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#FootprintSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#headingErrorParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#headingToleranceParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#targetRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification"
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

    clearance_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#clearanceParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The clearance the robot is required to keep from its surroundings.
    """

    footprint: FootprintSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#footprint",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#FootprintSpecification",
        ).as_dict(),
    )
    """
    The footprint required of the robot; its geometry is bound from outside.
    """

    heading_error_parameter: action_description_core.ParameterSpecification | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#headingErrorParameter",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
            ).as_dict(),
        )
    )
    """
    The deviation of the robot's heading from the intended heading.
    """

    heading_tolerance_parameter: (
        action_description_core.ParameterSpecification | None
    ) = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#headingToleranceParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The largest heading error at which the action still counts as successful.
    """

    position_error_parameter: action_description_core.ParameterSpecification | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#positionErrorParameter",
                functional=True,
                range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
            ).as_dict(),
        )
    )
    """
    The distance of the robot's position from the intended position.
    """

    position_tolerance_parameter: (
        action_description_core.ParameterSpecification | None
    ) = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#positionToleranceParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The largest position error at which the action still counts as successful.
    """

    target_region: RegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#targetRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
        ).as_dict(),
    )
    """
    The region the motion is directed at.
    """

    translation_drift_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#translationDriftParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The largest translation of the robot away from its starting position over the interval of the action.
    """

    translation_tolerance_parameter: list[
        action_description_core.ParameterSpecification
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#translationToleranceParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The largest translation drift at which the action still counts as successful.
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
class NavigationDescription(MobilityDescription):
    """
    Arrival at the intended region with specified pose tolerances. Bounded arrival profile: desired region, pose frame, footprint and robot bindings remain consistent across participants, prerequisites, goal, success and faults. Success requires intended-region arrival and explicit position/heading tolerances; a weaker conjunctive goal is permitted when success establishes it. Traversability and capability are externally supplied prerequisites. Endpoint arrival does not establish route compliance or dynamic-obstacle safety.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#Navigating",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#positionErrorParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#positionToleranceParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasBaseGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/navigating-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasBasePoseThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/navigating-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGoal"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/navigating-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class InterLevelNavigationDescription(NavigationDescription):
    """
    Arrival additionally verified on the intended destination level.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#InterLevelNavigationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#DestinationRole"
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
                            iri="http://aicor.knowledge/ontologies/participants-relations.owl#SourceRole"
                        ),
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ElevatorNavigationDescription(InterLevelNavigationDescription):
    """
    Inter-level profile with guarded cabin entry, ride and exit.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#ElevatorNavigationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClearance",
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#DestinationRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingDestinationRole"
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
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#InstrumentRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingInstrumentRole"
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
                            iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingDestinationRole"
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
                            iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingInstrumentRole"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#cabin",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#destinationDoor",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#sourceDoor",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorSpecification"
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasArrivalThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasReattachesInWorldModel"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
            ),
        )

    cabin: CabinSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#cabin",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinSpecification",
        ).as_dict(),
    )
    """
    Cabin
    """

    destination_door: DoorSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#destinationDoor",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorSpecification",
        ).as_dict(),
    )
    """
    Destination door
    """

    source_door: DoorSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#sourceDoor",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorSpecification",
        ).as_dict(),
    )
    """
    Source door
    """


@dataclass(eq=False, kw_only=True)
class FacingDescription(MobilityDescription):
    """
    Facing a target while bounding translation throughout an evaluation interval.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#FacingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#FacingTarget",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/facing-action.owl#FacingTargetPose"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#translationDriftParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#translationToleranceParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class FootprintSpecification(action_description_core.EntitySpecification):
    """
    Description of robot footprint requirements; geometry is externally bound.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#FootprintSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class LevelSpecification(action_description_core.EntitySpecification):
    """
    Description of an environmental level; not an actual floor.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#LevelSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PlannedPathNavigationDescription(NavigationDescription):
    """
    Arrival at a target pose along a path the robot plans itself around the obstacles of its world.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#PlannedPathNavigationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/planned-path-navigating-action.owl#PlannedPathNavigatingTargetPose"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasBaseGoalType"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/planned-path-navigating-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasBasePoseThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/planned-path-navigating-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ReachPositioningDescription(MobilityDescription):
    """
    Bringing the robot's base to where its end effector can reach a given grasp frame.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#ReachPositioningDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#PositioningToReach",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl#PositioningToReachGraspFrame"
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/mobility-navigation.owl#HipRotation",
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
                                    iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl#PositioningToReachManipulatorRole"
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
                            iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl#PositioningToReachManipulatorRole"
                        ),
                    ),
                ),
            ),
            definition=None,
            excluded_fields=(
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOrientationThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPositionThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasStandingPose"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
                FieldExclusion(
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTargetPoseOffsetRobot"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class RegionSpecification(action_description_core.EntitySpecification):
    """
    Descriptive region with an optional pose specification.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    pose_specification: list[robot_motion.PoseTarget] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#poseSpecification",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#PoseTarget",
        ).as_dict(),
    )
    """
    Pose specification
    """

    region_level: list[LevelSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#regionLevel",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#LevelSpecification",
        ).as_dict(),
    )
    """
    Region level
    """


@dataclass(eq=False, kw_only=True)
class RouteNavigationDescription(NavigationDescription):
    """
    Arrival plus compliance with an explicitly ordered route over an evaluation interval.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteNavigationDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#route",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    route: RouteSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#route",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSpecification",
        ).as_dict(),
    )
    """
    Route
    """


@dataclass(eq=False, kw_only=True)
class RouteSegment(action_description_core.ActionComponent):
    """
    Indexed region-to-region route segment; no traversability inferred.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSegment",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#fromRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#toRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification"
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

    from_region: RegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#fromRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
        ).as_dict(),
    )
    """
    From region
    """

    to_region: RegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#toRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
        ).as_dict(),
    )
    """
    To region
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
class RouteSpecification(action_description_core.EntitySpecification):
    """
    Description of an ordered route with a frame and versioned map snapshot.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#destinationRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#hasSegment",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSegment"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#mapSnapshot",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/knowledge-context.owl#SourceSnapshot"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#routeFrame",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#sourceRegion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    destination_region: RegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#destinationRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
        ).as_dict(),
    )
    """
    Destination region
    """

    has_segment: list[RouteSegment] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#hasSegment",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteSegment",
        ).as_dict(),
    )
    """
    Has segment
    """

    map_snapshot: knowledge_context.SourceSnapshot | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#mapSnapshot",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#SourceSnapshot",
        ).as_dict(),
    )
    """
    Map snapshot
    """

    route_frame: robot_motion.FrameSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#routeFrame",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#FrameSpecification",
        ).as_dict(),
    )
    """
    Route frame
    """

    source_region: RegionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#sourceRegion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#RegionSpecification",
        ).as_dict(),
    )
    """
    Source region
    """


@dataclass(eq=False, kw_only=True)
class TransitionFacilitySpecification(action_description_core.EntitySpecification):
    """
    Description of an inter-level transition facility.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#TransitionFacilitySpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class CabinProperty(ObjectPropertyDescriptor):
    """
    Cabin
    """


@dataclass(kw_only=True, eq=False)
class ClearanceParameterProperty(ObjectPropertyDescriptor):
    """
    The clearance the robot is required to keep from its surroundings.
    """


@dataclass(kw_only=True, eq=False)
class DestinationDoorProperty(ObjectPropertyDescriptor):
    """
    Destination door
    """


@dataclass(kw_only=True, eq=False)
class DestinationRegionProperty(ObjectPropertyDescriptor):
    """
    Destination region
    """


@dataclass(kw_only=True, eq=False)
class FootprintProperty(ObjectPropertyDescriptor):
    """
    The footprint required of the robot; its geometry is bound from outside.
    """


@dataclass(kw_only=True, eq=False)
class FromRegionProperty(ObjectPropertyDescriptor):
    """
    From region
    """


@dataclass(kw_only=True, eq=False)
class HasSegmentProperty(ObjectPropertyDescriptor):
    """
    Has segment
    """


@dataclass(kw_only=True, eq=False)
class HeadingErrorParameterProperty(ObjectPropertyDescriptor):
    """
    The deviation of the robot's heading from the intended heading.
    """


@dataclass(kw_only=True, eq=False)
class HeadingToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    The largest heading error at which the action still counts as successful.
    """


@dataclass(kw_only=True, eq=False)
class MapSnapshotProperty(ObjectPropertyDescriptor):
    """
    Map snapshot
    """


@dataclass(kw_only=True, eq=False)
class PartOfFacilityProperty(ObjectPropertyDescriptor):
    """
    Part of facility
    """


@dataclass(kw_only=True, eq=False)
class PoseSpecificationProperty(ObjectPropertyDescriptor):
    """
    Pose specification
    """


@dataclass(kw_only=True, eq=False)
class PositionErrorParameterProperty(ObjectPropertyDescriptor):
    """
    The distance of the robot's position from the intended position.
    """


@dataclass(kw_only=True, eq=False)
class PositionToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    The largest position error at which the action still counts as successful.
    """


@dataclass(kw_only=True, eq=False)
class RegionLevelProperty(ObjectPropertyDescriptor):
    """
    Region level
    """


@dataclass(kw_only=True, eq=False)
class RouteProperty(ObjectPropertyDescriptor):
    """
    Route
    """


@dataclass(kw_only=True, eq=False)
class RouteFrameProperty(ObjectPropertyDescriptor):
    """
    Route frame
    """


@dataclass(kw_only=True, eq=False)
class SourceDoorProperty(ObjectPropertyDescriptor):
    """
    Source door
    """


@dataclass(kw_only=True, eq=False)
class SourceRegionProperty(ObjectPropertyDescriptor):
    """
    Source region
    """


@dataclass(kw_only=True, eq=False)
class TargetRegionProperty(ObjectPropertyDescriptor):
    """
    The region the motion is directed at.
    """


@dataclass(kw_only=True, eq=False)
class ToRegionProperty(ObjectPropertyDescriptor):
    """
    To region
    """


@dataclass(kw_only=True, eq=False)
class TranslationDriftParameterProperty(ObjectPropertyDescriptor):
    """
    The largest translation of the robot away from its starting position over the interval of the action.
    """


@dataclass(kw_only=True, eq=False)
class TranslationToleranceParameterProperty(ObjectPropertyDescriptor):
    """
    The largest translation drift at which the action still counts as successful.
    """


# %% descriptor attachments

ElevatorNavigationDescription.cabin = CabinProperty(
    domain=ElevatorNavigationDescription, field_name="cabin"
)
MobilityDescription.clearance_parameter = ClearanceParameterProperty(
    domain=MobilityDescription, field_name="clearance_parameter"
)
ElevatorNavigationDescription.destination_door = DestinationDoorProperty(
    domain=ElevatorNavigationDescription, field_name="destination_door"
)
RouteSpecification.destination_region = DestinationRegionProperty(
    domain=RouteSpecification, field_name="destination_region"
)
MobilityDescription.footprint = FootprintProperty(
    domain=MobilityDescription, field_name="footprint"
)
RouteSegment.from_region = FromRegionProperty(
    domain=RouteSegment, field_name="from_region"
)
RouteSpecification.has_segment = HasSegmentProperty(
    domain=RouteSpecification, field_name="has_segment"
)
MobilityDescription.heading_error_parameter = HeadingErrorParameterProperty(
    domain=MobilityDescription, field_name="heading_error_parameter"
)
MobilityDescription.heading_tolerance_parameter = HeadingToleranceParameterProperty(
    domain=MobilityDescription, field_name="heading_tolerance_parameter"
)
RouteSpecification.map_snapshot = MapSnapshotProperty(
    domain=RouteSpecification, field_name="map_snapshot"
)
CabinSpecification.part_of_facility = PartOfFacilityProperty(
    domain=CabinSpecification, field_name="part_of_facility"
)
RegionSpecification.pose_specification = PoseSpecificationProperty(
    domain=RegionSpecification, field_name="pose_specification"
)
MobilityDescription.position_error_parameter = PositionErrorParameterProperty(
    domain=MobilityDescription, field_name="position_error_parameter"
)
MobilityDescription.position_tolerance_parameter = PositionToleranceParameterProperty(
    domain=MobilityDescription, field_name="position_tolerance_parameter"
)
RegionSpecification.region_level = RegionLevelProperty(
    domain=RegionSpecification, field_name="region_level"
)
RouteNavigationDescription.route = RouteProperty(
    domain=RouteNavigationDescription, field_name="route"
)
RouteSpecification.route_frame = RouteFrameProperty(
    domain=RouteSpecification, field_name="route_frame"
)
ElevatorNavigationDescription.source_door = SourceDoorProperty(
    domain=ElevatorNavigationDescription, field_name="source_door"
)
RouteSpecification.source_region = SourceRegionProperty(
    domain=RouteSpecification, field_name="source_region"
)
MobilityDescription.target_region = TargetRegionProperty(
    domain=MobilityDescription, field_name="target_region"
)
RouteSegment.to_region = ToRegionProperty(domain=RouteSegment, field_name="to_region")
MobilityDescription.translation_drift_parameter = TranslationDriftParameterProperty(
    domain=MobilityDescription, field_name="translation_drift_parameter"
)
MobilityDescription.translation_tolerance_parameter = (
    TranslationToleranceParameterProperty(
        domain=MobilityDescription, field_name="translation_tolerance_parameter"
    )
)
MobilityDescription.reference_frame = robot_motion.ReferenceFrameProperty(
    domain=MobilityDescription, field_name="reference_frame"
)
