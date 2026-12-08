"""


Generated from ``participants-relations.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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


class ArgumentDefinition(OpenValuePartition):
    """
    One named position in a relation signature. Positions start at one.
    """

    ACCESSIBLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/participants-relations.owl#AccessibleArgument1"
    """
    entity
    """

    BEYOND_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#BeyondArgument1"
    )
    """
    located entity
    """

    BEYOND_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#BeyondArgument2"
    )
    """
    reference entity
    """

    BEYOND_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#BeyondArgument3"
    )
    """
    viewpoint
    """

    CONTAINED_IN_ARGUMENT1 = "http://aicor.knowledge/ontologies/participants-relations.owl#ContainedInArgument1"
    """
    content
    """

    CONTAINED_IN_ARGUMENT2 = "http://aicor.knowledge/ontologies/participants-relations.owl#ContainedInArgument2"
    """
    container
    """

    CONTROLS_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#ControlsArgument1"
    )
    """
    controller
    """

    CONTROLS_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#ControlsArgument2"
    )
    """
    controlled entity
    """

    DIRTY_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#DirtyArgument1"
    )
    """
    entity
    """

    EMPTY_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#EmptyArgument1"
    )
    """
    container
    """

    GRASPABLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/participants-relations.owl#GraspableArgument1"
    """
    entity
    """

    IN_CONTACT_WITH_ARGUMENT1 = "http://aicor.knowledge/ontologies/participants-relations.owl#InContactWithArgument1"
    """
    first entity
    """

    IN_CONTACT_WITH_ARGUMENT2 = "http://aicor.knowledge/ontologies/participants-relations.owl#InContactWithArgument2"
    """
    second entity
    """

    IN_FRONT_OF_ARGUMENT1 = "http://aicor.knowledge/ontologies/participants-relations.owl#InFrontOfArgument1"
    """
    located entity
    """

    IN_FRONT_OF_ARGUMENT2 = "http://aicor.knowledge/ontologies/participants-relations.owl#InFrontOfArgument2"
    """
    viewpoint
    """

    LEFT_OF_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#LeftOfArgument1"
    )
    """
    located entity
    """

    LEFT_OF_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#LeftOfArgument2"
    )
    """
    reference entity
    """

    LEFT_OF_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#LeftOfArgument3"
    )
    """
    viewpoint
    """

    RIGHT_OF_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#RightOfArgument1"
    )
    """
    located entity
    """

    RIGHT_OF_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#RightOfArgument2"
    )
    """
    reference entity
    """

    RIGHT_OF_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#RightOfArgument3"
    )
    """
    viewpoint
    """

    SUPPORTS_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#SupportsArgument1"
    )
    """
    support
    """

    SUPPORTS_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#SupportsArgument2"
    )
    """
    supported entity
    """

    UPRIGHT_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#UprightArgument1"
    )
    """
    entity
    """

    CABIN_AT_LEVEL_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinAtLevelArgument1"
    """
    cabin
    """

    CABIN_AT_LEVEL_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinAtLevelArgument2"
    """
    level
    """

    DOOR_CLOSED_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorClosedArgument1"
    )
    """
    door
    """

    DOOR_OPEN_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorOpenArgument1"
    )
    """
    door
    """

    ENTRY_CLEAR_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#EntryClearArgument1"
    )
    """
    robot
    """

    ENTRY_CLEAR_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#EntryClearArgument2"
    )
    """
    cabin
    """

    ENTRY_CLEAR_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#EntryClearArgument3"
    )
    """
    footprint
    """

    EXIT_CLEAR_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClearArgument1"
    )
    """
    robot
    """

    EXIT_CLEAR_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClearArgument2"
    )
    """
    target region
    """

    EXIT_CLEAR_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClearArgument3"
    )
    """
    footprint
    """

    FACILITY_SERVICE_AVAILABLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#FacilityServiceAvailableArgument1"
    """
    facility
    """

    FACILITY_SERVICE_AVAILABLE_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#FacilityServiceAvailableArgument2"
    """
    source level
    """

    FACILITY_SERVICE_AVAILABLE_ARGUMENT3 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#FacilityServiceAvailableArgument3"
    """
    destination level
    """

    IN_REGION_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#InRegionArgument1"
    )
    """
    robot
    """

    IN_REGION_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#InRegionArgument2"
    )
    """
    region
    """

    INSIDE_CABIN_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#InsideCabinArgument1"
    )
    """
    robot
    """

    INSIDE_CABIN_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#InsideCabinArgument2"
    )
    """
    cabin
    """

    MOTION_CAPABILITY_AVAILABLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#MotionCapabilityAvailableArgument1"
    """
    robot
    """

    NAVIGABLE_TO_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigableToArgument1"
    )
    """
    robot
    """

    NAVIGABLE_TO_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigableToArgument2"
    )
    """
    target region
    """

    NAVIGABLE_TO_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigableToArgument3"
    )
    """
    footprint
    """

    NAVIGATION_FAULT_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigationFaultArgument1"
    """
    robot
    """

    NAVIGATION_FAULT_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigationFaultArgument2"
    """
    target region
    """

    ON_LEVEL_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#OnLevelArgument1"
    )
    """
    robot
    """

    ON_LEVEL_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#OnLevelArgument2"
    )
    """
    level
    """

    OUTSIDE_CABIN_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#OutsideCabinArgument1"
    """
    robot
    """

    OUTSIDE_CABIN_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#OutsideCabinArgument2"
    """
    cabin
    """

    ROUTE_FOLLOWED_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteFollowedArgument1"
    """
    robot
    """

    ROUTE_FOLLOWED_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteFollowedArgument2"
    """
    route
    """

    ROUTE_TRAVERSABLE_BY_ARGUMENT1 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteTraversableByArgument1"
    """
    route
    """

    ROUTE_TRAVERSABLE_BY_ARGUMENT2 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteTraversableByArgument2"
    """
    robot
    """

    ROUTE_TRAVERSABLE_BY_ARGUMENT3 = "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteTraversableByArgument3"
    """
    footprint
    """

    AT_TARGET_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#AtTargetArgument1"
    )
    """
    entity
    """

    AT_TARGET_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#AtTargetArgument2"
    )
    """
    target region
    """

    CLEAR_OF_SUPPORT_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ClearOfSupportArgument1"
    """
    object
    """

    CLEAR_OF_SUPPORT_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ClearOfSupportArgument2"
    """
    initial support
    """

    GRASP_FAILED_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#GraspFailedArgument1"
    )
    """
    manipulator
    """

    GRASP_FAILED_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#GraspFailedArgument2"
    )
    """
    object
    """

    HOLD_LOST_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldLostArgument1"
    )
    """
    manipulator
    """

    HOLD_LOST_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldLostArgument2"
    )
    """
    object
    """

    HOLD_MAINTAINED_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldMaintainedArgument1"
    """
    manipulator
    """

    HOLD_MAINTAINED_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldMaintainedArgument2"
    """
    object
    """

    HOLDS_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldsArgument1"
    )
    """
    manipulator
    """

    HOLDS_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldsArgument2"
    )
    """
    object
    """

    MANIPULATOR_CLEAR_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulatorClearArgument1"
    """
    manipulator
    """

    MANIPULATOR_CLEAR_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulatorClearArgument2"
    """
    object
    """

    POSE_MAINTAINED_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#PoseMaintainedArgument1"
    """
    object
    """

    POSE_MAINTAINED_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#PoseMaintainedArgument2"
    """
    reference frame
    """

    REACHABLE_BY_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ReachableByArgument1"
    )
    """
    object
    """

    REACHABLE_BY_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ReachableByArgument2"
    )
    """
    manipulator
    """

    RELEASE_BLOCKED_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ReleaseBlockedArgument1"
    """
    manipulator
    """

    RELEASE_BLOCKED_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#ReleaseBlockedArgument2"
    """
    object
    """

    STABLE_ON_SUPPORT_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#StableOnSupportArgument1"
    """
    object
    """

    STABLE_ON_SUPPORT_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#StableOnSupportArgument2"
    """
    destination support
    """

    SUPPORT_UNSTABLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#SupportUnstableArgument1"
    """
    object
    """

    SUPPORT_UNSTABLE_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#SupportUnstableArgument2"
    """
    support
    """

    UNEXPECTED_CONTACT_ARGUMENT1 = "http://aicor.knowledge/ontologies/object-manipulation.owl#UnexpectedContactArgument1"
    """
    manipulator
    """

    UNEXPECTED_CONTACT_ARGUMENT2 = "http://aicor.knowledge/ontologies/object-manipulation.owl#UnexpectedContactArgument2"
    """
    object
    """

    ACTUATION_ENGAGED_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ActuationEngagedArgument1"
    """
    operator
    """

    ACTUATION_ENGAGED_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ActuationEngagedArgument2"
    """
    assembly
    """

    CLOSED_CONFIGURATION_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosedConfigurationArgument1"
    """
    assembly
    """

    CLOSED_CONFIGURATION_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosedConfigurationArgument2"
    """
    moving part
    """

    LATCH_RELEASED_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchReleasedArgument1"
    """
    latch
    """

    LATCH_SECURED_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchSecuredArgument1"
    """
    latch
    """

    MECHANISM_FAULT_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismFaultArgument1"
    """
    operator
    """

    MECHANISM_FAULT_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismFaultArgument2"
    """
    assembly
    """

    MECHANISM_READY_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismReadyArgument1"
    """
    operator
    """

    MECHANISM_READY_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismReadyArgument2"
    """
    assembly
    """

    OPEN_CONFIGURATION_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpenConfigurationArgument1"
    """
    assembly
    """

    OPEN_CONFIGURATION_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpenConfigurationArgument2"
    """
    moving part
    """

    PATH_CLEAR_ARGUMENT1 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#PathClearArgument1"
    """
    operator
    """

    PATH_CLEAR_ARGUMENT2 = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#PathClearArgument2"
    """
    assembly
    """

    ATTENTION_DIRECTED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#AttentionDirectedArgument1"
    """
    observer
    """

    ATTENTION_DIRECTED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#AttentionDirectedArgument2"
    """
    target
    """

    CANDIDATE_REPORTED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#CandidateReportedArgument1"
    """
    observer
    """

    CANDIDATE_REPORTED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#CandidateReportedArgument2"
    """
    target
    """

    CANDIDATE_REPORTED_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#CandidateReportedArgument3"
    """
    region
    """

    IDENTITY_RESOLVED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#IdentityResolvedArgument1"
    """
    observer
    """

    IDENTITY_RESOLVED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#IdentityResolvedArgument2"
    """
    target
    """

    IDENTITY_RESOLVED_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#IdentityResolvedArgument3"
    """
    region
    """

    OBSERVATION_READY_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#ObservationReadyArgument1"
    """
    observer
    """

    OBSERVATION_READY_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#ObservationReadyArgument2"
    """
    target
    """

    OBSERVATION_READY_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#ObservationReadyArgument3"
    """
    region
    """

    PERCEPTION_CAPABILITY_AVAILABLE_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionCapabilityAvailableArgument1"
    """
    observer
    """

    PERCEPTION_FAULT_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionFaultArgument1"
    """
    observer
    """

    PERCEPTION_FAULT_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionFaultArgument2"
    """
    target
    """

    SEARCH_EXHAUSTED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchExhaustedArgument1"
    """
    observer
    """

    SEARCH_EXHAUSTED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchExhaustedArgument2"
    """
    target
    """

    SEARCH_EXHAUSTED_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchExhaustedArgument3"
    """
    region
    """

    SEARCH_SUCCEEDED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchSucceededArgument1"
    """
    observer
    """

    SEARCH_SUCCEEDED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchSucceededArgument2"
    """
    target
    """

    SEARCH_SUCCEEDED_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#SearchSucceededArgument3"
    """
    region
    """

    VISIBILITY_RESOLVED_ARGUMENT1 = "http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityResolvedArgument1"
    """
    observer
    """

    VISIBILITY_RESOLVED_ARGUMENT2 = "http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityResolvedArgument2"
    """
    target
    """

    VISIBILITY_RESOLVED_ARGUMENT3 = "http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityResolvedArgument3"
    """
    region
    """

    EFFECT_OBSERVED_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#EffectObservedArgument1"
    )
    """
    target
    """

    EFFECT_OBSERVED_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#EffectObservedArgument2"
    )
    """
    intended effect
    """

    TOOL_ALIGNED_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolAlignedArgument1"
    )
    """
    working part
    """

    TOOL_ALIGNED_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolAlignedArgument2"
    )
    """
    target
    """

    TOOL_CLEAR_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolClearArgument1"
    )
    """
    tool
    """

    TOOL_CLEAR_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolClearArgument2"
    )
    """
    target
    """

    TOOL_FAULT_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolFaultArgument1"
    )
    """
    operator
    """

    TOOL_FAULT_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolFaultArgument2"
    )
    """
    tool
    """

    TOOL_FUNCTIONAL_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolFunctionalArgument1"
    )
    """
    tool
    """

    TOOL_HELD_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolHeldArgument1"
    )
    """
    operator
    """

    TOOL_HELD_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolHeldArgument2"
    )
    """
    tool
    """

    FLOWING_INTO_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingIntoArgument1"
    )
    """
    material
    """

    FLOWING_INTO_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingIntoArgument2"
    )
    """
    destination
    """

    FLOWING_OUT_OF_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingOutOfArgument1"
    )
    """
    material
    """

    FLOWING_OUT_OF_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingOutOfArgument2"
    )
    """
    source
    """

    TRANSFER_FAULT_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferFaultArgument1"
    )
    """
    source
    """

    TRANSFER_FAULT_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferFaultArgument2"
    )
    """
    destination
    """

    TRANSFER_READY_ARGUMENT1 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferReadyArgument1"
    )
    """
    source
    """

    TRANSFER_READY_ARGUMENT2 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferReadyArgument2"
    )
    """
    destination
    """

    TRANSFER_READY_ARGUMENT3 = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferReadyArgument3"
    )
    """
    substance
    """

    @property
    def argument_position(self) -> int:
        """
        One-based position in a relation signature.
        """
        return {
            ArgumentDefinition.ACCESSIBLE_ARGUMENT1: 1,
            ArgumentDefinition.BEYOND_ARGUMENT1: 1,
            ArgumentDefinition.BEYOND_ARGUMENT2: 2,
            ArgumentDefinition.BEYOND_ARGUMENT3: 3,
            ArgumentDefinition.CONTAINED_IN_ARGUMENT1: 1,
            ArgumentDefinition.CONTAINED_IN_ARGUMENT2: 2,
            ArgumentDefinition.CONTROLS_ARGUMENT1: 1,
            ArgumentDefinition.CONTROLS_ARGUMENT2: 2,
            ArgumentDefinition.DIRTY_ARGUMENT1: 1,
            ArgumentDefinition.EMPTY_ARGUMENT1: 1,
            ArgumentDefinition.GRASPABLE_ARGUMENT1: 1,
            ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT1: 1,
            ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT2: 2,
            ArgumentDefinition.IN_FRONT_OF_ARGUMENT1: 1,
            ArgumentDefinition.IN_FRONT_OF_ARGUMENT2: 2,
            ArgumentDefinition.LEFT_OF_ARGUMENT1: 1,
            ArgumentDefinition.LEFT_OF_ARGUMENT2: 2,
            ArgumentDefinition.LEFT_OF_ARGUMENT3: 3,
            ArgumentDefinition.RIGHT_OF_ARGUMENT1: 1,
            ArgumentDefinition.RIGHT_OF_ARGUMENT2: 2,
            ArgumentDefinition.RIGHT_OF_ARGUMENT3: 3,
            ArgumentDefinition.SUPPORTS_ARGUMENT1: 1,
            ArgumentDefinition.SUPPORTS_ARGUMENT2: 2,
            ArgumentDefinition.UPRIGHT_ARGUMENT1: 1,
            ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT1: 1,
            ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT2: 2,
            ArgumentDefinition.DOOR_CLOSED_ARGUMENT1: 1,
            ArgumentDefinition.DOOR_OPEN_ARGUMENT1: 1,
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT1: 1,
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT2: 2,
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT3: 3,
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT1: 1,
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT2: 2,
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT3: 3,
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT1: 1,
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT2: 2,
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT3: 3,
            ArgumentDefinition.IN_REGION_ARGUMENT1: 1,
            ArgumentDefinition.IN_REGION_ARGUMENT2: 2,
            ArgumentDefinition.INSIDE_CABIN_ARGUMENT1: 1,
            ArgumentDefinition.INSIDE_CABIN_ARGUMENT2: 2,
            ArgumentDefinition.MOTION_CAPABILITY_AVAILABLE_ARGUMENT1: 1,
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT1: 1,
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT2: 2,
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT3: 3,
            ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT1: 1,
            ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT2: 2,
            ArgumentDefinition.ON_LEVEL_ARGUMENT1: 1,
            ArgumentDefinition.ON_LEVEL_ARGUMENT2: 2,
            ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT1: 1,
            ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT2: 2,
            ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT1: 1,
            ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT2: 2,
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT1: 1,
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT2: 2,
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT3: 3,
            ArgumentDefinition.AT_TARGET_ARGUMENT1: 1,
            ArgumentDefinition.AT_TARGET_ARGUMENT2: 2,
            ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT1: 1,
            ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT2: 2,
            ArgumentDefinition.GRASP_FAILED_ARGUMENT1: 1,
            ArgumentDefinition.GRASP_FAILED_ARGUMENT2: 2,
            ArgumentDefinition.HOLD_LOST_ARGUMENT1: 1,
            ArgumentDefinition.HOLD_LOST_ARGUMENT2: 2,
            ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT1: 1,
            ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT2: 2,
            ArgumentDefinition.HOLDS_ARGUMENT1: 1,
            ArgumentDefinition.HOLDS_ARGUMENT2: 2,
            ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT1: 1,
            ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT2: 2,
            ArgumentDefinition.POSE_MAINTAINED_ARGUMENT1: 1,
            ArgumentDefinition.POSE_MAINTAINED_ARGUMENT2: 2,
            ArgumentDefinition.REACHABLE_BY_ARGUMENT1: 1,
            ArgumentDefinition.REACHABLE_BY_ARGUMENT2: 2,
            ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT1: 1,
            ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT2: 2,
            ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT1: 1,
            ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT2: 2,
            ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT1: 1,
            ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT2: 2,
            ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT1: 1,
            ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT2: 2,
            ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT1: 1,
            ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT2: 2,
            ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT1: 1,
            ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT2: 2,
            ArgumentDefinition.LATCH_RELEASED_ARGUMENT1: 1,
            ArgumentDefinition.LATCH_SECURED_ARGUMENT1: 1,
            ArgumentDefinition.MECHANISM_FAULT_ARGUMENT1: 1,
            ArgumentDefinition.MECHANISM_FAULT_ARGUMENT2: 2,
            ArgumentDefinition.MECHANISM_READY_ARGUMENT1: 1,
            ArgumentDefinition.MECHANISM_READY_ARGUMENT2: 2,
            ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT1: 1,
            ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT2: 2,
            ArgumentDefinition.PATH_CLEAR_ARGUMENT1: 1,
            ArgumentDefinition.PATH_CLEAR_ARGUMENT2: 2,
            ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT1: 1,
            ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT2: 2,
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT1: 1,
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT2: 2,
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT3: 3,
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT1: 1,
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT2: 2,
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT3: 3,
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT1: 1,
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT2: 2,
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT3: 3,
            ArgumentDefinition.PERCEPTION_CAPABILITY_AVAILABLE_ARGUMENT1: 1,
            ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT1: 1,
            ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT2: 2,
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT1: 1,
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT2: 2,
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT3: 3,
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT1: 1,
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT2: 2,
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT3: 3,
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT1: 1,
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT2: 2,
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT3: 3,
            ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT1: 1,
            ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT2: 2,
            ArgumentDefinition.TOOL_ALIGNED_ARGUMENT1: 1,
            ArgumentDefinition.TOOL_ALIGNED_ARGUMENT2: 2,
            ArgumentDefinition.TOOL_CLEAR_ARGUMENT1: 1,
            ArgumentDefinition.TOOL_CLEAR_ARGUMENT2: 2,
            ArgumentDefinition.TOOL_FAULT_ARGUMENT1: 1,
            ArgumentDefinition.TOOL_FAULT_ARGUMENT2: 2,
            ArgumentDefinition.TOOL_FUNCTIONAL_ARGUMENT1: 1,
            ArgumentDefinition.TOOL_HELD_ARGUMENT1: 1,
            ArgumentDefinition.TOOL_HELD_ARGUMENT2: 2,
            ArgumentDefinition.FLOWING_INTO_ARGUMENT1: 1,
            ArgumentDefinition.FLOWING_INTO_ARGUMENT2: 2,
            ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT1: 1,
            ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT2: 2,
            ArgumentDefinition.TRANSFER_FAULT_ARGUMENT1: 1,
            ArgumentDefinition.TRANSFER_FAULT_ARGUMENT2: 2,
            ArgumentDefinition.TRANSFER_READY_ARGUMENT1: 1,
            ArgumentDefinition.TRANSFER_READY_ARGUMENT2: 2,
            ArgumentDefinition.TRANSFER_READY_ARGUMENT3: 3,
        }[self]

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ArgumentDefinition.ACCESSIBLE_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.BEYOND_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.BEYOND_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.BEYOND_ARGUMENT3: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.CONTAINED_IN_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.CONTAINED_IN_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.CONTROLS_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.CONTROLS_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.DIRTY_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.EMPTY_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.GRASPABLE_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.IN_FRONT_OF_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.IN_FRONT_OF_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.LEFT_OF_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.LEFT_OF_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.LEFT_OF_ARGUMENT3: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.RIGHT_OF_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.RIGHT_OF_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.RIGHT_OF_ARGUMENT3: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.SUPPORTS_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.SUPPORTS_ARGUMENT2: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.UPRIGHT_ARGUMENT1: "http://aicor.knowledge/ontologies/participants-relations.owl",
            ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.DOOR_CLOSED_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.DOOR_OPEN_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ENTRY_CLEAR_ARGUMENT3: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.EXIT_CLEAR_ARGUMENT3: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT3: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.IN_REGION_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.IN_REGION_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.INSIDE_CABIN_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.INSIDE_CABIN_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.MOTION_CAPABILITY_AVAILABLE_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.NAVIGABLE_TO_ARGUMENT3: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ON_LEVEL_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ON_LEVEL_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT1: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT2: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT3: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ArgumentDefinition.AT_TARGET_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.AT_TARGET_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.GRASP_FAILED_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.GRASP_FAILED_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLD_LOST_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLD_LOST_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLDS_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.HOLDS_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.POSE_MAINTAINED_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.POSE_MAINTAINED_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.REACHABLE_BY_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.REACHABLE_BY_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT1: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT2: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.LATCH_RELEASED_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.LATCH_SECURED_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.MECHANISM_FAULT_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.MECHANISM_FAULT_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.MECHANISM_READY_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.MECHANISM_READY_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.PATH_CLEAR_ARGUMENT1: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.PATH_CLEAR_ARGUMENT2: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.OBSERVATION_READY_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.PERCEPTION_CAPABILITY_AVAILABLE_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT1: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT2: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT3: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT2: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_ALIGNED_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_ALIGNED_ARGUMENT2: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_CLEAR_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_CLEAR_ARGUMENT2: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_FAULT_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_FAULT_ARGUMENT2: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_FUNCTIONAL_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_HELD_ARGUMENT1: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.TOOL_HELD_ARGUMENT2: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ArgumentDefinition.FLOWING_INTO_ARGUMENT1: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.FLOWING_INTO_ARGUMENT2: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT1: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT2: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.TRANSFER_FAULT_ARGUMENT1: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.TRANSFER_FAULT_ARGUMENT2: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.TRANSFER_READY_ARGUMENT1: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.TRANSFER_READY_ARGUMENT2: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ArgumentDefinition.TRANSFER_READY_ARGUMENT3: "http://aicor.knowledge/ontologies/material-transfer.owl",
        }[self]


class RelationDefinition(OpenValuePartition):
    """
    A predicate symbol with an ordered argument signature. Its existence asserts no physical relation.
    """

    ACCESSIBLE = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#Accessible"
    )
    """
    Accessibility under the externally supplied context.
    """

    BEYOND = "http://aicor.knowledge/ontologies/participants-relations.owl#Beyond"
    """
    The first entity lies farther from the third than the second does, as seen from the third looking at the second.
    """

    CONTAINED_IN = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#ContainedIn"
    )
    """
    The specified content is contained in the specified container; amount is not implied.
    """

    CONTROLS = "http://aicor.knowledge/ontologies/participants-relations.owl#Controls"
    """
    A controlled hold or other control relation, with exact operational meaning supplied by an adapter.
    """

    DIRTY = "http://aicor.knowledge/ontologies/participants-relations.owl#Dirty"
    """
    The thing is soiled, such as a dish after a meal, and needs cleaning before it is used again; clean is its negation.
    """

    EMPTY = "http://aicor.knowledge/ontologies/participants-relations.owl#Empty"
    """
    The container holds no content; filled is its negation.
    """

    GRASPABLE = "http://aicor.knowledge/ontologies/participants-relations.owl#Graspable"
    """
    Graspability under the externally supplied context; not an intrinsic universal property.
    """

    IN_CONTACT_WITH = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#InContactWith"
    )
    """
    Contact between the two entities; no force or stability is implied.
    """

    IN_FRONT_OF = (
        "http://aicor.knowledge/ontologies/participants-relations.owl#InFrontOf"
    )
    """
    The first entity lies straight ahead of the second, which is a place or an entity with a side it faces from.
    """

    LEFT_OF = "http://aicor.knowledge/ontologies/participants-relations.owl#LeftOf"
    """
    The first entity lies to the left of the second, as seen from the third looking at the second.
    """

    RIGHT_OF = "http://aicor.knowledge/ontologies/participants-relations.owl#RightOf"
    """
    The first entity lies to the right of the second, as seen from the third looking at the second.
    """

    SUPPORTS = "http://aicor.knowledge/ontologies/participants-relations.owl#Supports"
    """
    The first entity supports the second under the stated context.
    """

    UPRIGHT = "http://aicor.knowledge/ontologies/participants-relations.owl#Upright"
    """
    The entity stands in its upright orientation, within the tolerance of the supplied context.
    """

    CABIN_AT_LEVEL = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#CabinAtLevel"
    )
    """
    Cabin is explicitly assessed at the intended level.
    """

    DOOR_CLOSED = "http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorClosed"
    """
    Door is explicitly assessed closed; not inferred from missing open evidence.
    """

    DOOR_OPEN = "http://aicor.knowledge/ontologies/mobility-navigation.owl#DoorOpen"
    """
    Door is explicitly assessed open in the current context.
    """

    ENTRY_CLEAR = "http://aicor.knowledge/ontologies/mobility-navigation.owl#EntryClear"
    """
    Entry clearance is assessed for this robot and footprint.
    """

    EXIT_CLEAR = "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClear"
    """
    Exit clearance is assessed for this robot and footprint.
    """

    FACILITY_SERVICE_AVAILABLE = "http://aicor.knowledge/ontologies/mobility-navigation.owl#FacilityServiceAvailable"
    """
    Facility is explicitly assessed usable for the requested level pair.
    """

    IN_REGION = "http://aicor.knowledge/ontologies/mobility-navigation.owl#InRegion"
    """
    Assessed presence in the specified region.
    """

    INSIDE_CABIN = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#InsideCabin"
    )
    """
    Robot is explicitly assessed inside the specified cabin.
    """

    MOTION_CAPABILITY_AVAILABLE = "http://aicor.knowledge/ontologies/mobility-navigation.owl#MotionCapabilityAvailable"
    """
    Required locomotion capability is explicitly assessed available in context.
    """

    NAVIGABLE_TO = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigableTo"
    )
    """
    Context-qualified navigability; geometry and locomotion are not computed.
    """

    NAVIGATION_FAULT = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#NavigationFault"
    )
    """
    An explicit navigation fault report; absence of success is insufficient.
    """

    ON_LEVEL = "http://aicor.knowledge/ontologies/mobility-navigation.owl#OnLevel"
    """
    Assessed presence on the specified level; XY agreement alone is insufficient.
    """

    OUTSIDE_CABIN = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#OutsideCabin"
    )
    """
    Robot is explicitly assessed outside the specified cabin.
    """

    ROUTE_FOLLOWED = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteFollowed"
    )
    """
    Compliance over the entire supplied evaluation interval, not endpoint arrival alone.
    """

    ROUTE_TRAVERSABLE_BY = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#RouteTraversableBy"
    )
    """
    Route traversability for the specified robot/footprint and versioned map context.
    """

    AT_TARGET = "http://aicor.knowledge/ontologies/object-manipulation.owl#AtTarget"
    """
    Entity is within the intended region under an explicitly supplied tolerance/frame interpretation.
    """

    CLEAR_OF_SUPPORT = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ClearOfSupport"
    )
    """
    Object has cleared the specified support under a supplied clearance criterion.
    """

    GRASP_FAILED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#GraspFailed"
    )
    """
    Grasp attempt is explicitly reported failed; absence of success evidence is insufficient.
    """

    HOLD_LOST = "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldLost"
    """
    An expected hold was lost during the supplied evaluation interval.
    """

    HOLD_MAINTAINED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#HoldMaintained"
    )
    """
    Hold was maintained throughout the supplied evaluation interval, not merely at its endpoint.
    """

    HOLDS = "http://aicor.knowledge/ontologies/object-manipulation.owl#Holds"
    """
    Manipulator has an assessed hold on the object under the supplied context; gripper closure alone is insufficient.
    """

    MANIPULATOR_CLEAR = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ManipulatorClear"
    )
    """
    Manipulator is clear of the object after a placement under a supplied clearance criterion.
    """

    POSE_MAINTAINED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#PoseMaintained"
    )
    """
    Object pose was maintained relative to the specified frame throughout the evaluation interval.
    """

    REACHABLE_BY = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ReachableBy"
    )
    """
    The manipulator can bring its end effector to the object from where its robot stands, keeping the end effector's orientation; no grasp is implied.
    """

    RELEASE_BLOCKED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ReleaseBlocked"
    )
    """
    Release attempt is explicitly reported blocked.
    """

    STABLE_ON_SUPPORT = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#StableOnSupport"
    )
    """
    Object is assessed as stably supported by the specified support; mere contact is insufficient.
    """

    SUPPORT_UNSTABLE = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#SupportUnstable"
    )
    """
    Object/support instability is explicitly reported.
    """

    UNEXPECTED_CONTACT = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#UnexpectedContact"
    )
    """
    Unexpected manipulator/object contact is reported under the supplied contact policy.
    """

    ACTUATION_ENGAGED = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ActuationEngaged"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    CLOSED_CONFIGURATION = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosedConfiguration"
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    LATCH_RELEASED = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchReleased"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    LATCH_SECURED = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#LatchSecured"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    MECHANISM_FAULT = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismFault"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    MECHANISM_READY = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#MechanismReady"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    OPEN_CONFIGURATION = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpenConfiguration"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    PATH_CLEAR = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#PathClear"
    )
    """
    Externally assessed condition in the explicitly selected action/context; no observation or guarantee inferred.
    """

    ATTENTION_DIRECTED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#AttentionDirected"
    )
    """
    Attention is directed as requested; no visibility or detection implied.
    """

    CANDIDATE_REPORTED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#CandidateReported"
    )
    """
    At least one matching candidate is reported within the selected query scope.
    """

    IDENTITY_RESOLVED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#IdentityResolved"
    )
    """
    One candidate is resolved under the declared match/ambiguity contract, without world-model publication.
    """

    OBSERVATION_READY = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#ObservationReady"
    )
    """
    The requested observation is assessed ready; geometry is externally bound.
    """

    PERCEPTION_CAPABILITY_AVAILABLE = "http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionCapabilityAvailable"
    """
    Required perception/attention capability is assessed available in context.
    """

    PERCEPTION_FAULT = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#PerceptionFault"
    )
    """
    An explicit acquisition/analysis fault report, not failure to find an object.
    """

    SEARCH_EXHAUSTED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#SearchExhausted"
    )
    """
    Declared views or attempt budget exhausted without a match; no global absence implied.
    """

    SEARCH_SUCCEEDED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#SearchSucceeded"
    )
    """
    A matching candidate was found by the bounded declared search.
    """

    VISIBILITY_RESOLVED = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#VisibilityResolved"
    )
    """
    Visibility assessment is known in the requested scope; occluded is a valid known answer.
    """

    EFFECT_OBSERVED = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#EffectObserved"
    )
    """
    Externally assessed, context-qualified EffectObserved condition; no physical guarantee inferred.
    """

    TOOL_ALIGNED = "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolAligned"
    """
    Externally assessed, context-qualified ToolAligned condition; no physical guarantee inferred.
    """

    TOOL_CLEAR = "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolClear"
    """
    Externally assessed, context-qualified ToolClear condition; no physical guarantee inferred.
    """

    TOOL_FAULT = "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolFault"
    """
    Externally assessed, context-qualified ToolFault condition; no physical guarantee inferred.
    """

    TOOL_FUNCTIONAL = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolFunctional"
    )
    """
    Externally assessed, context-qualified ToolFunctional condition; no physical guarantee inferred.
    """

    TOOL_HELD = "http://aicor.knowledge/ontologies/tool-interaction.owl#ToolHeld"
    """
    Externally assessed, context-qualified ToolHeld condition; no physical guarantee inferred.
    """

    FLOWING_INTO = "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingInto"
    """
    The specified material is entering the specified destination; the rate and the amount are not implied.
    """

    FLOWING_OUT_OF = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#FlowingOutOf"
    )
    """
    The specified material is leaving the specified source; the rate and the amount are not implied.
    """

    TRANSFER_FAULT = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferFault"
    )
    """
    Context-qualified transfer condition requiring explicit evidence.
    """

    TRANSFER_READY = (
        "http://aicor.knowledge/ontologies/material-transfer.owl#TransferReady"
    )
    """
    Context-qualified transfer condition requiring explicit evidence.
    """

    @property
    def arity(self) -> int:
        """
        Number of arguments in the signature.
        """
        return {
            RelationDefinition.ACCESSIBLE: 1,
            RelationDefinition.BEYOND: 3,
            RelationDefinition.CONTAINED_IN: 2,
            RelationDefinition.CONTROLS: 2,
            RelationDefinition.DIRTY: 1,
            RelationDefinition.EMPTY: 1,
            RelationDefinition.GRASPABLE: 1,
            RelationDefinition.IN_CONTACT_WITH: 2,
            RelationDefinition.IN_FRONT_OF: 2,
            RelationDefinition.LEFT_OF: 3,
            RelationDefinition.RIGHT_OF: 3,
            RelationDefinition.SUPPORTS: 2,
            RelationDefinition.UPRIGHT: 1,
            RelationDefinition.CABIN_AT_LEVEL: 2,
            RelationDefinition.DOOR_CLOSED: 1,
            RelationDefinition.DOOR_OPEN: 1,
            RelationDefinition.ENTRY_CLEAR: 3,
            RelationDefinition.EXIT_CLEAR: 3,
            RelationDefinition.FACILITY_SERVICE_AVAILABLE: 3,
            RelationDefinition.IN_REGION: 2,
            RelationDefinition.INSIDE_CABIN: 2,
            RelationDefinition.MOTION_CAPABILITY_AVAILABLE: 1,
            RelationDefinition.NAVIGABLE_TO: 3,
            RelationDefinition.NAVIGATION_FAULT: 2,
            RelationDefinition.ON_LEVEL: 2,
            RelationDefinition.OUTSIDE_CABIN: 2,
            RelationDefinition.ROUTE_FOLLOWED: 2,
            RelationDefinition.ROUTE_TRAVERSABLE_BY: 3,
            RelationDefinition.AT_TARGET: 2,
            RelationDefinition.CLEAR_OF_SUPPORT: 2,
            RelationDefinition.GRASP_FAILED: 2,
            RelationDefinition.HOLD_LOST: 2,
            RelationDefinition.HOLD_MAINTAINED: 2,
            RelationDefinition.HOLDS: 2,
            RelationDefinition.MANIPULATOR_CLEAR: 2,
            RelationDefinition.POSE_MAINTAINED: 2,
            RelationDefinition.REACHABLE_BY: 2,
            RelationDefinition.RELEASE_BLOCKED: 2,
            RelationDefinition.STABLE_ON_SUPPORT: 2,
            RelationDefinition.SUPPORT_UNSTABLE: 2,
            RelationDefinition.UNEXPECTED_CONTACT: 2,
            RelationDefinition.ACTUATION_ENGAGED: 2,
            RelationDefinition.CLOSED_CONFIGURATION: 2,
            RelationDefinition.LATCH_RELEASED: 1,
            RelationDefinition.LATCH_SECURED: 1,
            RelationDefinition.MECHANISM_FAULT: 2,
            RelationDefinition.MECHANISM_READY: 2,
            RelationDefinition.OPEN_CONFIGURATION: 2,
            RelationDefinition.PATH_CLEAR: 2,
            RelationDefinition.ATTENTION_DIRECTED: 2,
            RelationDefinition.CANDIDATE_REPORTED: 3,
            RelationDefinition.IDENTITY_RESOLVED: 3,
            RelationDefinition.OBSERVATION_READY: 3,
            RelationDefinition.PERCEPTION_CAPABILITY_AVAILABLE: 1,
            RelationDefinition.PERCEPTION_FAULT: 2,
            RelationDefinition.SEARCH_EXHAUSTED: 3,
            RelationDefinition.SEARCH_SUCCEEDED: 3,
            RelationDefinition.VISIBILITY_RESOLVED: 3,
            RelationDefinition.EFFECT_OBSERVED: 2,
            RelationDefinition.TOOL_ALIGNED: 2,
            RelationDefinition.TOOL_CLEAR: 2,
            RelationDefinition.TOOL_FAULT: 2,
            RelationDefinition.TOOL_FUNCTIONAL: 1,
            RelationDefinition.TOOL_HELD: 2,
            RelationDefinition.FLOWING_INTO: 2,
            RelationDefinition.FLOWING_OUT_OF: 2,
            RelationDefinition.TRANSFER_FAULT: 2,
            RelationDefinition.TRANSFER_READY: 3,
        }[self]

    @property
    def has_argument_definition(self) -> tuple[ArgumentDefinition, ...]:
        """
        Ordered signature entries.
        """
        return {
            RelationDefinition.ACCESSIBLE: (ArgumentDefinition.ACCESSIBLE_ARGUMENT1,),
            RelationDefinition.BEYOND: (
                ArgumentDefinition.BEYOND_ARGUMENT1,
                ArgumentDefinition.BEYOND_ARGUMENT2,
                ArgumentDefinition.BEYOND_ARGUMENT3,
            ),
            RelationDefinition.CONTAINED_IN: (
                ArgumentDefinition.CONTAINED_IN_ARGUMENT1,
                ArgumentDefinition.CONTAINED_IN_ARGUMENT2,
            ),
            RelationDefinition.CONTROLS: (
                ArgumentDefinition.CONTROLS_ARGUMENT1,
                ArgumentDefinition.CONTROLS_ARGUMENT2,
            ),
            RelationDefinition.DIRTY: (ArgumentDefinition.DIRTY_ARGUMENT1,),
            RelationDefinition.EMPTY: (ArgumentDefinition.EMPTY_ARGUMENT1,),
            RelationDefinition.GRASPABLE: (ArgumentDefinition.GRASPABLE_ARGUMENT1,),
            RelationDefinition.IN_CONTACT_WITH: (
                ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT1,
                ArgumentDefinition.IN_CONTACT_WITH_ARGUMENT2,
            ),
            RelationDefinition.IN_FRONT_OF: (
                ArgumentDefinition.IN_FRONT_OF_ARGUMENT1,
                ArgumentDefinition.IN_FRONT_OF_ARGUMENT2,
            ),
            RelationDefinition.LEFT_OF: (
                ArgumentDefinition.LEFT_OF_ARGUMENT1,
                ArgumentDefinition.LEFT_OF_ARGUMENT2,
                ArgumentDefinition.LEFT_OF_ARGUMENT3,
            ),
            RelationDefinition.RIGHT_OF: (
                ArgumentDefinition.RIGHT_OF_ARGUMENT1,
                ArgumentDefinition.RIGHT_OF_ARGUMENT2,
                ArgumentDefinition.RIGHT_OF_ARGUMENT3,
            ),
            RelationDefinition.SUPPORTS: (
                ArgumentDefinition.SUPPORTS_ARGUMENT1,
                ArgumentDefinition.SUPPORTS_ARGUMENT2,
            ),
            RelationDefinition.UPRIGHT: (ArgumentDefinition.UPRIGHT_ARGUMENT1,),
            RelationDefinition.CABIN_AT_LEVEL: (
                ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT1,
                ArgumentDefinition.CABIN_AT_LEVEL_ARGUMENT2,
            ),
            RelationDefinition.DOOR_CLOSED: (ArgumentDefinition.DOOR_CLOSED_ARGUMENT1,),
            RelationDefinition.DOOR_OPEN: (ArgumentDefinition.DOOR_OPEN_ARGUMENT1,),
            RelationDefinition.ENTRY_CLEAR: (
                ArgumentDefinition.ENTRY_CLEAR_ARGUMENT1,
                ArgumentDefinition.ENTRY_CLEAR_ARGUMENT2,
                ArgumentDefinition.ENTRY_CLEAR_ARGUMENT3,
            ),
            RelationDefinition.EXIT_CLEAR: (
                ArgumentDefinition.EXIT_CLEAR_ARGUMENT1,
                ArgumentDefinition.EXIT_CLEAR_ARGUMENT2,
                ArgumentDefinition.EXIT_CLEAR_ARGUMENT3,
            ),
            RelationDefinition.FACILITY_SERVICE_AVAILABLE: (
                ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT1,
                ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT2,
                ArgumentDefinition.FACILITY_SERVICE_AVAILABLE_ARGUMENT3,
            ),
            RelationDefinition.IN_REGION: (
                ArgumentDefinition.IN_REGION_ARGUMENT1,
                ArgumentDefinition.IN_REGION_ARGUMENT2,
            ),
            RelationDefinition.INSIDE_CABIN: (
                ArgumentDefinition.INSIDE_CABIN_ARGUMENT1,
                ArgumentDefinition.INSIDE_CABIN_ARGUMENT2,
            ),
            RelationDefinition.MOTION_CAPABILITY_AVAILABLE: (
                ArgumentDefinition.MOTION_CAPABILITY_AVAILABLE_ARGUMENT1,
            ),
            RelationDefinition.NAVIGABLE_TO: (
                ArgumentDefinition.NAVIGABLE_TO_ARGUMENT1,
                ArgumentDefinition.NAVIGABLE_TO_ARGUMENT2,
                ArgumentDefinition.NAVIGABLE_TO_ARGUMENT3,
            ),
            RelationDefinition.NAVIGATION_FAULT: (
                ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT1,
                ArgumentDefinition.NAVIGATION_FAULT_ARGUMENT2,
            ),
            RelationDefinition.ON_LEVEL: (
                ArgumentDefinition.ON_LEVEL_ARGUMENT1,
                ArgumentDefinition.ON_LEVEL_ARGUMENT2,
            ),
            RelationDefinition.OUTSIDE_CABIN: (
                ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT1,
                ArgumentDefinition.OUTSIDE_CABIN_ARGUMENT2,
            ),
            RelationDefinition.ROUTE_FOLLOWED: (
                ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT1,
                ArgumentDefinition.ROUTE_FOLLOWED_ARGUMENT2,
            ),
            RelationDefinition.ROUTE_TRAVERSABLE_BY: (
                ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT1,
                ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT2,
                ArgumentDefinition.ROUTE_TRAVERSABLE_BY_ARGUMENT3,
            ),
            RelationDefinition.AT_TARGET: (
                ArgumentDefinition.AT_TARGET_ARGUMENT1,
                ArgumentDefinition.AT_TARGET_ARGUMENT2,
            ),
            RelationDefinition.CLEAR_OF_SUPPORT: (
                ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT1,
                ArgumentDefinition.CLEAR_OF_SUPPORT_ARGUMENT2,
            ),
            RelationDefinition.GRASP_FAILED: (
                ArgumentDefinition.GRASP_FAILED_ARGUMENT1,
                ArgumentDefinition.GRASP_FAILED_ARGUMENT2,
            ),
            RelationDefinition.HOLD_LOST: (
                ArgumentDefinition.HOLD_LOST_ARGUMENT1,
                ArgumentDefinition.HOLD_LOST_ARGUMENT2,
            ),
            RelationDefinition.HOLD_MAINTAINED: (
                ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT1,
                ArgumentDefinition.HOLD_MAINTAINED_ARGUMENT2,
            ),
            RelationDefinition.HOLDS: (
                ArgumentDefinition.HOLDS_ARGUMENT1,
                ArgumentDefinition.HOLDS_ARGUMENT2,
            ),
            RelationDefinition.MANIPULATOR_CLEAR: (
                ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT1,
                ArgumentDefinition.MANIPULATOR_CLEAR_ARGUMENT2,
            ),
            RelationDefinition.POSE_MAINTAINED: (
                ArgumentDefinition.POSE_MAINTAINED_ARGUMENT1,
                ArgumentDefinition.POSE_MAINTAINED_ARGUMENT2,
            ),
            RelationDefinition.REACHABLE_BY: (
                ArgumentDefinition.REACHABLE_BY_ARGUMENT1,
                ArgumentDefinition.REACHABLE_BY_ARGUMENT2,
            ),
            RelationDefinition.RELEASE_BLOCKED: (
                ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT1,
                ArgumentDefinition.RELEASE_BLOCKED_ARGUMENT2,
            ),
            RelationDefinition.STABLE_ON_SUPPORT: (
                ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT1,
                ArgumentDefinition.STABLE_ON_SUPPORT_ARGUMENT2,
            ),
            RelationDefinition.SUPPORT_UNSTABLE: (
                ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT1,
                ArgumentDefinition.SUPPORT_UNSTABLE_ARGUMENT2,
            ),
            RelationDefinition.UNEXPECTED_CONTACT: (
                ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT1,
                ArgumentDefinition.UNEXPECTED_CONTACT_ARGUMENT2,
            ),
            RelationDefinition.ACTUATION_ENGAGED: (
                ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT1,
                ArgumentDefinition.ACTUATION_ENGAGED_ARGUMENT2,
            ),
            RelationDefinition.CLOSED_CONFIGURATION: (
                ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT1,
                ArgumentDefinition.CLOSED_CONFIGURATION_ARGUMENT2,
            ),
            RelationDefinition.LATCH_RELEASED: (
                ArgumentDefinition.LATCH_RELEASED_ARGUMENT1,
            ),
            RelationDefinition.LATCH_SECURED: (
                ArgumentDefinition.LATCH_SECURED_ARGUMENT1,
            ),
            RelationDefinition.MECHANISM_FAULT: (
                ArgumentDefinition.MECHANISM_FAULT_ARGUMENT1,
                ArgumentDefinition.MECHANISM_FAULT_ARGUMENT2,
            ),
            RelationDefinition.MECHANISM_READY: (
                ArgumentDefinition.MECHANISM_READY_ARGUMENT1,
                ArgumentDefinition.MECHANISM_READY_ARGUMENT2,
            ),
            RelationDefinition.OPEN_CONFIGURATION: (
                ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT1,
                ArgumentDefinition.OPEN_CONFIGURATION_ARGUMENT2,
            ),
            RelationDefinition.PATH_CLEAR: (
                ArgumentDefinition.PATH_CLEAR_ARGUMENT1,
                ArgumentDefinition.PATH_CLEAR_ARGUMENT2,
            ),
            RelationDefinition.ATTENTION_DIRECTED: (
                ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT1,
                ArgumentDefinition.ATTENTION_DIRECTED_ARGUMENT2,
            ),
            RelationDefinition.CANDIDATE_REPORTED: (
                ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT1,
                ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT2,
                ArgumentDefinition.CANDIDATE_REPORTED_ARGUMENT3,
            ),
            RelationDefinition.IDENTITY_RESOLVED: (
                ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT1,
                ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT2,
                ArgumentDefinition.IDENTITY_RESOLVED_ARGUMENT3,
            ),
            RelationDefinition.OBSERVATION_READY: (
                ArgumentDefinition.OBSERVATION_READY_ARGUMENT1,
                ArgumentDefinition.OBSERVATION_READY_ARGUMENT2,
                ArgumentDefinition.OBSERVATION_READY_ARGUMENT3,
            ),
            RelationDefinition.PERCEPTION_CAPABILITY_AVAILABLE: (
                ArgumentDefinition.PERCEPTION_CAPABILITY_AVAILABLE_ARGUMENT1,
            ),
            RelationDefinition.PERCEPTION_FAULT: (
                ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT1,
                ArgumentDefinition.PERCEPTION_FAULT_ARGUMENT2,
            ),
            RelationDefinition.SEARCH_EXHAUSTED: (
                ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT1,
                ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT2,
                ArgumentDefinition.SEARCH_EXHAUSTED_ARGUMENT3,
            ),
            RelationDefinition.SEARCH_SUCCEEDED: (
                ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT1,
                ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT2,
                ArgumentDefinition.SEARCH_SUCCEEDED_ARGUMENT3,
            ),
            RelationDefinition.VISIBILITY_RESOLVED: (
                ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT1,
                ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT2,
                ArgumentDefinition.VISIBILITY_RESOLVED_ARGUMENT3,
            ),
            RelationDefinition.EFFECT_OBSERVED: (
                ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT1,
                ArgumentDefinition.EFFECT_OBSERVED_ARGUMENT2,
            ),
            RelationDefinition.TOOL_ALIGNED: (
                ArgumentDefinition.TOOL_ALIGNED_ARGUMENT1,
                ArgumentDefinition.TOOL_ALIGNED_ARGUMENT2,
            ),
            RelationDefinition.TOOL_CLEAR: (
                ArgumentDefinition.TOOL_CLEAR_ARGUMENT1,
                ArgumentDefinition.TOOL_CLEAR_ARGUMENT2,
            ),
            RelationDefinition.TOOL_FAULT: (
                ArgumentDefinition.TOOL_FAULT_ARGUMENT1,
                ArgumentDefinition.TOOL_FAULT_ARGUMENT2,
            ),
            RelationDefinition.TOOL_FUNCTIONAL: (
                ArgumentDefinition.TOOL_FUNCTIONAL_ARGUMENT1,
            ),
            RelationDefinition.TOOL_HELD: (
                ArgumentDefinition.TOOL_HELD_ARGUMENT1,
                ArgumentDefinition.TOOL_HELD_ARGUMENT2,
            ),
            RelationDefinition.FLOWING_INTO: (
                ArgumentDefinition.FLOWING_INTO_ARGUMENT1,
                ArgumentDefinition.FLOWING_INTO_ARGUMENT2,
            ),
            RelationDefinition.FLOWING_OUT_OF: (
                ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT1,
                ArgumentDefinition.FLOWING_OUT_OF_ARGUMENT2,
            ),
            RelationDefinition.TRANSFER_FAULT: (
                ArgumentDefinition.TRANSFER_FAULT_ARGUMENT1,
                ArgumentDefinition.TRANSFER_FAULT_ARGUMENT2,
            ),
            RelationDefinition.TRANSFER_READY: (
                ArgumentDefinition.TRANSFER_READY_ARGUMENT1,
                ArgumentDefinition.TRANSFER_READY_ARGUMENT2,
                ArgumentDefinition.TRANSFER_READY_ARGUMENT3,
            ),
        }[self]

    @property
    def located_argument(self) -> ArgumentDefinition | None:
        """
        The argument whose entity the relation says the place of, by the entities of its other arguments.
        """
        return {
            RelationDefinition.BEYOND: ArgumentDefinition.BEYOND_ARGUMENT1,
            RelationDefinition.CONTAINED_IN: ArgumentDefinition.CONTAINED_IN_ARGUMENT1,
            RelationDefinition.IN_FRONT_OF: ArgumentDefinition.IN_FRONT_OF_ARGUMENT1,
            RelationDefinition.LEFT_OF: ArgumentDefinition.LEFT_OF_ARGUMENT1,
            RelationDefinition.RIGHT_OF: ArgumentDefinition.RIGHT_OF_ARGUMENT1,
            RelationDefinition.SUPPORTS: ArgumentDefinition.SUPPORTS_ARGUMENT2,
        }.get(self)

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            RelationDefinition.ACCESSIBLE: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.BEYOND: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.CONTAINED_IN: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.CONTROLS: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.DIRTY: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.EMPTY: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.GRASPABLE: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.IN_CONTACT_WITH: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.IN_FRONT_OF: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.LEFT_OF: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.RIGHT_OF: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.SUPPORTS: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.UPRIGHT: "http://aicor.knowledge/ontologies/participants-relations.owl",
            RelationDefinition.CABIN_AT_LEVEL: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.DOOR_CLOSED: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.DOOR_OPEN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.ENTRY_CLEAR: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.EXIT_CLEAR: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.FACILITY_SERVICE_AVAILABLE: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.IN_REGION: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.INSIDE_CABIN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.MOTION_CAPABILITY_AVAILABLE: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.NAVIGABLE_TO: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.NAVIGATION_FAULT: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.ON_LEVEL: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.OUTSIDE_CABIN: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.ROUTE_FOLLOWED: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.ROUTE_TRAVERSABLE_BY: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            RelationDefinition.AT_TARGET: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.CLEAR_OF_SUPPORT: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.GRASP_FAILED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.HOLD_LOST: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.HOLD_MAINTAINED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.HOLDS: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.MANIPULATOR_CLEAR: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.POSE_MAINTAINED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.REACHABLE_BY: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.RELEASE_BLOCKED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.STABLE_ON_SUPPORT: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.SUPPORT_UNSTABLE: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.UNEXPECTED_CONTACT: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            RelationDefinition.ACTUATION_ENGAGED: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.CLOSED_CONFIGURATION: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.LATCH_RELEASED: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.LATCH_SECURED: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.MECHANISM_FAULT: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.MECHANISM_READY: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.OPEN_CONFIGURATION: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.PATH_CLEAR: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            RelationDefinition.ATTENTION_DIRECTED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.CANDIDATE_REPORTED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.IDENTITY_RESOLVED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.OBSERVATION_READY: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.PERCEPTION_CAPABILITY_AVAILABLE: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.PERCEPTION_FAULT: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.SEARCH_EXHAUSTED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.SEARCH_SUCCEEDED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.VISIBILITY_RESOLVED: "http://aicor.knowledge/ontologies/perception-attention.owl",
            RelationDefinition.EFFECT_OBSERVED: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.TOOL_ALIGNED: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.TOOL_CLEAR: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.TOOL_FAULT: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.TOOL_FUNCTIONAL: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.TOOL_HELD: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            RelationDefinition.FLOWING_INTO: "http://aicor.knowledge/ontologies/material-transfer.owl",
            RelationDefinition.FLOWING_OUT_OF: "http://aicor.knowledge/ontologies/material-transfer.owl",
            RelationDefinition.TRANSFER_FAULT: "http://aicor.knowledge/ontologies/material-transfer.owl",
            RelationDefinition.TRANSFER_READY: "http://aicor.knowledge/ontologies/material-transfer.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class AgentRole(action_description_core.ParticipantRole):
    """
    Agent role, without requiring any particular robot. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#AgentRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ArgumentBinding(DescriptionEntity):
    """
    Associates one signature position with an entity specification in a relation pattern.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#ArgumentBinding",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/participants-relations.owl#bindsArgument",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ArgumentDefinition"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/participants-relations.owl#bindsEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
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

    binds_argument: ArgumentDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#bindsArgument",
            functional=True,
        ).as_dict(),
    )
    """
    Signature position assigned by this binding.
    """

    binds_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#bindsEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Conceptual entity specification filling this position.
    """


@dataclass(eq=False, kw_only=True)
class DestinationRole(action_description_core.ParticipantRole):
    """
    Intended recipient or destination. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#DestinationRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class InstrumentRole(action_description_core.ParticipantRole):
    """
    Means used to carry out an action. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#InstrumentRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ManipulatorRole(action_description_core.ParticipantRole):
    """
    Manipulator that holds, moves or operates an entity, such as a robot arm. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class RelationPattern(action_description_core.ActionComponent):
    """
    Application of a relation symbol to conceptual entity specifications. Not an asserted world relation.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/participants-relations.owl#hasArgumentBinding",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ArgumentBinding"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/participants-relations.owl#usesRelation",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationDefinition"
                    ),
                ),
            ),
            definition=None,
        )

    has_argument_binding: list[ArgumentBinding] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#hasArgumentBinding",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/participants-relations.owl#ArgumentBinding",
        ).as_dict(),
    )
    """
    Argument bindings of a symbolic relation pattern.
    """

    uses_relation: RelationDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#usesRelation",
            functional=True,
        ).as_dict(),
    )
    """
    Predicate used by a symbolic relation pattern.
    """


@dataclass(eq=False, kw_only=True)
class SourceRole(action_description_core.ParticipantRole):
    """
    Origin in a transfer or transformation. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#SourceRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class SupportRole(action_description_core.ParticipantRole):
    """
    Supporting entity role. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#SupportRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ThemeRole(action_description_core.ParticipantRole):
    """
    Entity acted on or transferred. Role subclasses are not mutually disjoint: a conceptual role may serve multiple functions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#ThemeRole",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    classifies: list[ExternalIndividual] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
            functional=False,
        ).as_dict(),
    )
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class BindsEntityProperty(ObjectPropertyDescriptor):
    """
    Conceptual entity specification filling this position.
    """


@dataclass(kw_only=True, eq=False)
class HasArgumentBindingProperty(ObjectPropertyDescriptor):
    """
    Argument bindings of a symbolic relation pattern.
    """


@dataclass(kw_only=True, eq=False)
class HasRelationPatternProperty(action_description_core.HasComponentProperty):
    """
    Relation pattern available in this action description.
    """


# %% descriptor attachments

ArgumentBinding.requires_capability = (
    action_description_core.RequiresCapabilityProperty(
        domain=ArgumentBinding, field_name="requires_capability"
    )
)
ArgumentBinding.binds_entity = BindsEntityProperty(
    domain=ArgumentBinding, field_name="binds_entity"
)
RelationPattern.has_argument_binding = HasArgumentBindingProperty(
    domain=RelationPattern, field_name="has_argument_binding"
)
action_description_core.ActionDescription.has_relation_pattern = (
    HasRelationPatternProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_relation_pattern",
    )
)
