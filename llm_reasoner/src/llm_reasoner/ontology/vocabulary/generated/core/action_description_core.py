"""
World-independent action descriptions and versioned evidence-bearing records; no executable semantics is supplied by this ontology.

Generated from ``action-description-core.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING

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

if TYPE_CHECKING:
    from llm_reasoner.ontology.vocabulary.generated.planning import (
        capabilities_strategies,
    )
    from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
    from llm_reasoner.ontology.vocabulary.generated.planning import failure_diagnosis
    from llm_reasoner.ontology.vocabulary.generated.core import knowledge_context
    from llm_reasoner.ontology.vocabulary.generated.domains import mobility_navigation
    from llm_reasoner.ontology.vocabulary.generated.observation import (
        monitoring_requirements,
    )
    from llm_reasoner.ontology.vocabulary.generated.planning import objectives_tradeoffs
    from llm_reasoner.ontology.vocabulary.generated.structure import (
        participants_relations,
    )
    from llm_reasoner.ontology.vocabulary.generated.structure import phases_transitions
    from llm_reasoner.ontology.vocabulary.generated.physics_control import (
        physical_models,
    )
    from llm_reasoner.ontology.vocabulary.generated.domains import robot_motion
    from llm_reasoner.ontology.vocabulary.generated.observation import (
        sensorimotor_events,
    )
    from llm_reasoner.ontology.vocabulary.generated.entities_transfer import (
        transfer_contracts,
    )

# %% value partitions


class ActionKind(OpenValuePartition):
    """
    A task concept identifying the kind of action described. No actual action occurrence is required.
    """

    CARTESIAN_POSITIONING = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#CartesianPositioning"
    )
    """
    Cartesian positioning
    """

    GRIPPER_APERTURE_CHANGE = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#GripperApertureChange"
    )
    """
    Gripper aperture change
    """

    GRIPPER_CONFIGURATION_CHANGE = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#GripperConfigurationChange"
    )
    """
    Gripper configuration change
    """

    JOINT_REPOSITIONING = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#JointRepositioning"
    )
    """
    Joint repositioning
    """

    POSE_PATH_FOLLOWING = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#PosePathFollowing"
    )
    """
    Pose path following
    """

    STOWING = "http://aicor.knowledge/ontologies/robot-motion.owl#Stowing"
    """
    Stowing
    """

    CHANGING_LEVEL = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ChangingLevel"
    )
    """
    Changing level
    """

    FACING_TARGET = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#FacingTarget"
    )
    """
    Facing target
    """

    FOLLOWING_ROUTE = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#FollowingRoute"
    )
    """
    Following route
    """

    NAVIGATING = "http://aicor.knowledge/ontologies/mobility-navigation.owl#Navigating"
    """
    Navigating
    """

    POSITIONING_TO_REACH = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#PositioningToReach"
    )
    """
    Positioning to reach
    """

    USING_ELEVATOR = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#UsingElevator"
    )
    """
    Using elevator
    """

    FIXATING = "http://aicor.knowledge/ontologies/object-manipulation.owl#Fixating"
    """
    Fixating
    """

    GRASP_ACQUISITION = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#GraspAcquisition"
    )
    """
    Grasp acquisition
    """

    HOLDING = "http://aicor.knowledge/ontologies/object-manipulation.owl#Holding"
    """
    Holding
    """

    PICKING_UP = "http://aicor.knowledge/ontologies/object-manipulation.owl#PickingUp"
    """
    Picking up
    """

    PLACING = "http://aicor.knowledge/ontologies/object-manipulation.owl#Placing"
    """
    Placing
    """

    REACHING = "http://aicor.knowledge/ontologies/object-manipulation.owl#Reaching"
    """
    Reaching
    """

    RELEASING = "http://aicor.knowledge/ontologies/object-manipulation.owl#Releasing"
    """
    Releasing
    """

    CLOSING_MECHANISM = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ClosingMechanism"
    )
    """
    Closing mechanism
    """

    CONFIGURING_MECHANISM = "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ConfiguringMechanism"
    """
    Configuring mechanism
    """

    OPENING_MECHANISM = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpeningMechanism"
    )
    """
    Opening mechanism
    """

    RELEASING_LATCH = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ReleasingLatch"
    )
    """
    Releasing latch
    """

    SECURING_LATCH = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#SecuringLatch"
    )
    """
    Securing latch
    """

    ASSESSING_VISIBILITY = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#AssessingVisibility"
    )
    """
    Assessing visibility
    """

    DETECTING = "http://aicor.knowledge/ontologies/perception-attention.owl#Detecting"
    """
    Detecting
    """

    DIRECTING_ATTENTION = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#DirectingAttention"
    )
    """
    Directing attention
    """

    IDENTIFYING = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#Identifying"
    )
    """
    Identifying
    """

    SEARCHING = "http://aicor.knowledge/ontologies/perception-attention.owl#Searching"
    """
    Searching
    """

    CARRYING = "http://aicor.knowledge/ontologies/composite-actions.owl#Carrying"
    """
    Driving the robot's base to a pose while the objects held keep upright.
    """

    FACING_AND_LOOKING_AT = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#FacingAndLookingAt"
    )
    """
    Turning the robot's base towards a target, then directing the camera at it.
    """

    LOOKING_AND_DETECTING = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#LookingAndDetecting"
    )
    """
    Directing the camera at a place, then detecting an object while looking there.
    """

    MOVING_AND_OPENING = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndOpening"
    )
    """
    Driving to where the robot stands to open a container, facing and looking at its handle, then opening it.
    """

    MOVING_AND_PICKING_UP = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPickingUp"
    )
    """
    Driving to where the robot stands to pick an object up, facing and looking at it, then picking it up.
    """

    MOVING_AND_PLACING = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPlacing"
    )
    """
    Carrying a held object to where the robot stands to place it, facing and looking at the target, then placing the object there.
    """

    PICKING_AND_PLACING = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#PickingAndPlacing"
    )
    """
    Picking an object up, then placing it, without moving the robot's base.
    """

    TRANSPORTING = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#Transporting"
    )
    """
    Moving to an object and picking it up, then moving to a target and placing the object there.
    """

    CUTTING = "http://aicor.knowledge/ontologies/tool-interaction.owl#Cutting"
    """
    Dividing an object with a blade.
    """

    DISENGAGING_TOOL = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#DisengagingTool"
    )
    """
    Disengaging tool
    """

    ENGAGING_TOOL = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#EngagingTool"
    )
    """
    Engaging tool
    """

    MIXING = "http://aicor.knowledge/ontologies/tool-interaction.owl#Mixing"
    """
    Stirring the contents of a container with a tool.
    """

    POSITIONING_TOOL = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#PositioningTool"
    )
    """
    Positioning tool
    """

    USING_TOOL = "http://aicor.knowledge/ontologies/tool-interaction.owl#UsingTool"
    """
    Using tool
    """

    WIPING = "http://aicor.knowledge/ontologies/tool-interaction.owl#Wiping"
    """
    Moving a tool over a surface to clean it or spread something on it.
    """

    COMPLETE_MATERIAL_TRANSFER = "http://aicor.knowledge/ontologies/material-transfer.owl#CompleteMaterialTransfer"
    """
    Complete material transfer
    """

    PARTIAL_MATERIAL_TRANSFER = "http://aicor.knowledge/ontologies/material-transfer.owl#PartialMaterialTransfer"
    """
    Partial material transfer
    """

    POURING = "http://aicor.knowledge/ontologies/material-transfer.owl#Pouring"
    """
    Pouring
    """

    @property
    def executing_classes(self) -> tuple[ExecutedActionClass, ...]:
        """
        The classes of executed action the ontologies state to carry out the member.
        """
        return {
            ActionKind.CARTESIAN_POSITIONING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveManipulatorAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
            ),
            ActionKind.GRIPPER_APERTURE_CHANGE: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveFingersToWidthAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl",
                ),
            ),
            ActionKind.GRIPPER_CONFIGURATION_CHANGE: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#SetGripperAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl",
                ),
            ),
            ActionKind.JOINT_REPOSITIONING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveTorsoAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/joint-repositioning-action.owl",
                ),
            ),
            ActionKind.POSE_PATH_FOLLOWING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#FollowToolCenterPointPathAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pose-path-following-action.owl",
                ),
            ),
            ActionKind.STOWING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#ParkArmsAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/stowing-action.owl",
                ),
            ),
            ActionKind.FACING_TARGET: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#FaceAtAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/facing-action.owl",
                ),
            ),
            ActionKind.NAVIGATING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#ElevatorNavigation",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#NavigateAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/navigating-action.owl",
                ),
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#PathPlanningNavigateAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/planned-path-navigating-action.owl",
                ),
            ),
            ActionKind.POSITIONING_TO_REACH: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveToReach",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
            ),
            ActionKind.FIXATING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#FixateObjectAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/fixating-action.owl",
                ),
            ),
            ActionKind.GRASP_ACQUISITION: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#GraspingAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
            ),
            ActionKind.PICKING_UP: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#PickUpAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pickup-action.owl",
                ),
            ),
            ActionKind.PLACING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#PlaceAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
            ),
            ActionKind.REACHING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#ReachAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/reaching-action.owl",
                ),
            ),
            ActionKind.CLOSING_MECHANISM: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#CloseAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
            ),
            ActionKind.OPENING_MECHANISM: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#OpenAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/opening-action.owl",
                ),
            ),
            ActionKind.DETECTING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#DetectAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
            ),
            ActionKind.DIRECTING_ATTENTION: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#LookAtAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/directing-attention-action.owl",
                ),
            ),
            ActionKind.SEARCHING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#SearchAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/searching-action.owl",
                ),
            ),
            ActionKind.CARRYING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#CarryAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/carrying-action.owl",
                ),
            ),
            ActionKind.FACING_AND_LOOKING_AT: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#FaceAndLookAtAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl",
                ),
            ),
            ActionKind.LOOKING_AND_DETECTING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#LookAtAndDetectAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl",
                ),
            ),
            ActionKind.MOVING_AND_OPENING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveAndOpenAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl",
                ),
            ),
            ActionKind.MOVING_AND_PICKING_UP: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveAndPickUpAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl",
                ),
            ),
            ActionKind.MOVING_AND_PLACING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MoveAndPlaceAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl",
                ),
            ),
            ActionKind.PICKING_AND_PLACING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#PickAndPlaceAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl",
                ),
            ),
            ActionKind.TRANSPORTING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#TransportAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/transporting-action.owl",
                ),
            ),
            ActionKind.CUTTING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#CuttingAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cutting-action.owl",
                ),
            ),
            ActionKind.MIXING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#MixingAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/mixing-action.owl",
                ),
            ),
            ActionKind.WIPING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#WipingAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/wiping-action.owl",
                ),
            ),
            ActionKind.POURING: (
                ExecutedActionClass(
                    iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#PouringAction",
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
        }.get(self, ())

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ActionKind.CARTESIAN_POSITIONING: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.GRIPPER_APERTURE_CHANGE: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.GRIPPER_CONFIGURATION_CHANGE: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.JOINT_REPOSITIONING: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.POSE_PATH_FOLLOWING: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.STOWING: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ActionKind.CHANGING_LEVEL: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.FACING_TARGET: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.FOLLOWING_ROUTE: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.NAVIGATING: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.POSITIONING_TO_REACH: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.USING_ELEVATOR: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ActionKind.FIXATING: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.GRASP_ACQUISITION: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.HOLDING: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.PICKING_UP: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.PLACING: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.REACHING: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.RELEASING: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ActionKind.CLOSING_MECHANISM: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ActionKind.CONFIGURING_MECHANISM: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ActionKind.OPENING_MECHANISM: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ActionKind.RELEASING_LATCH: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ActionKind.SECURING_LATCH: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ActionKind.ASSESSING_VISIBILITY: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ActionKind.DETECTING: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ActionKind.DIRECTING_ATTENTION: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ActionKind.IDENTIFYING: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ActionKind.SEARCHING: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ActionKind.CARRYING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.FACING_AND_LOOKING_AT: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.LOOKING_AND_DETECTING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.MOVING_AND_OPENING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.MOVING_AND_PICKING_UP: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.MOVING_AND_PLACING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.PICKING_AND_PLACING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.TRANSPORTING: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ActionKind.CUTTING: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.DISENGAGING_TOOL: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.ENGAGING_TOOL: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.MIXING: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.POSITIONING_TOOL: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.USING_TOOL: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.WIPING: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ActionKind.COMPLETE_MATERIAL_TRANSFER: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ActionKind.PARTIAL_MATERIAL_TRANSFER: "http://aicor.knowledge/ontologies/material-transfer.owl",
            ActionKind.POURING: "http://aicor.knowledge/ontologies/material-transfer.owl",
        }[self]


class EpistemicStatus(OpenValuePartition):
    """
    Workflow status of a claim, distinct from probability or physical truth.
    """

    DISPUTED = "http://aicor.knowledge/ontologies/action-description-core.owl#Disputed"
    """
    Disputed
    """

    PROPOSED = "http://aicor.knowledge/ontologies/action-description-core.owl#Proposed"
    """
    Proposed
    """

    REJECTED = "http://aicor.knowledge/ontologies/action-description-core.owl#Rejected"
    """
    Rejected
    """

    SUPPORTED = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#Supported"
    )
    """
    Supported
    """

    UNKNOWN = "http://aicor.knowledge/ontologies/action-description-core.owl#Unknown"
    """
    Unknown
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            EpistemicStatus.DISPUTED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EpistemicStatus.PROPOSED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EpistemicStatus.REJECTED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EpistemicStatus.SUPPORTED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EpistemicStatus.UNKNOWN: "http://aicor.knowledge/ontologies/action-description-core.owl",
        }[self]


class EvidenceKind(OpenValuePartition):
    """
    Kind of evidence, not a guarantee of correctness.
    """

    CURATED_EXAMPLE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#CuratedExample"
    )
    """
    Curated Example
    """

    DOCUMENT_SOURCE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#DocumentSource"
    )
    """
    Document Source
    """

    GEOMETRIC_MEASUREMENT = "http://aicor.knowledge/ontologies/action-description-core.owl#GeometricMeasurement"
    """
    Measured on shapes, poses and kinematics alone, without forces or material behaviour.
    """

    LLM_GENERATION = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#LLMGeneration"
    )
    """
    LLM Generation
    """

    LEARNED_PREDICTION = "http://aicor.knowledge/ontologies/action-description-core.owl#LearnedPrediction"
    """
    Predicted from recorded runs of other cases by a relation fitted to them.
    """

    LOGICAL_DERIVATION = "http://aicor.knowledge/ontologies/action-description-core.owl#LogicalDerivation"
    """
    Logical Derivation
    """

    MOTION_TRIAL_RESULT = "http://aicor.knowledge/ontologies/action-description-core.owl#MotionTrialResult"
    """
    The outcome of performing the action in a simulation of the plan without physics.
    """

    OBSERVATION = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#Observation"
    )
    """
    Observation
    """

    PHYSICS_SIMULATION_RESULT = "http://aicor.knowledge/ontologies/action-description-core.owl#PhysicsSimulationResult"
    """
    Computed by simulating forces, contact and material behaviour over time.
    """

    TASK_REQUEST = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#TaskRequest"
    )
    """
    Stated in the request the action is described for.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            EvidenceKind.CURATED_EXAMPLE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.DOCUMENT_SOURCE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.GEOMETRIC_MEASUREMENT: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.LLM_GENERATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.LEARNED_PREDICTION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.LOGICAL_DERIVATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.MOTION_TRIAL_RESULT: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.OBSERVATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.PHYSICS_SIMULATION_RESULT: "http://aicor.knowledge/ontologies/action-description-core.owl",
            EvidenceKind.TASK_REQUEST: "http://aicor.knowledge/ontologies/action-description-core.owl",
        }[self]


class ParameterDefinition(OpenValuePartition):
    """
    A named quantity an action description gives a value for, with the origin that value must have; it classifies the values of that quantity.
    """

    ACTION_TECHNIQUE = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#ActionTechnique"
    )
    """
    The named way an action is carried out, such as slicing, sawing or halving for a cut, or looking for every object or for objects of one type for a detection; a name, so without a unit.
    """

    FINGERTIP_SEPARATION = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#FingertipSeparation"
    )
    """
    How far apart the facing surfaces of a gripper's fingertips are to stand.
    """

    FINGERTIP_SQUEEZE_DEPTH = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#FingertipSqueezeDepth"
    )
    """
    How far past the fingertip separation each fingertip is sent, so the fingers press into an object rather than merely touch it.
    """

    TORSO_HEIGHT_SETTING = (
        "http://aicor.knowledge/ontologies/robot-motion.owl#TorsoHeightSetting"
    )
    """
    The named height a robot's torso is to be brought to, such as high, middle or low; a name, so without a unit.
    """

    EXIT_CLEARANCE = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#ExitClearance"
    )
    """
    The distance the robot keeps from an elevator's opening after driving out, on top of half the cabin's depth.
    """

    HIP_ROTATION = (
        "http://aicor.knowledge/ontologies/mobility-navigation.owl#HipRotation"
    )
    """
    The yaw added to the orientation in which the robot's base faces its target directly.
    """

    APPROACH_CLEARANCE = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#ApproachClearance"
    )
    """
    The gap between the object and the gripper at the pose the gripper reaches before closing in on the grasp.
    """

    MAXIMUM_FINAL_APPROACH_SPEED = "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumFinalApproachSpeed"
    """
    The highest linear speed of the gripper while it closes in from the pose before the grasp onto the grasp.
    """

    MAXIMUM_GRASP_CLOSING_SPEED = "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumGraspClosingSpeed"
    """
    The highest speed of the finger joints while the gripper closes onto the object.
    """

    MAXIMUM_LIFT_SPEED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumLiftSpeed"
    )
    """
    The highest linear speed of the gripper while it lifts the grasped object clear of its support.
    """

    MAXIMUM_PLACING_SPEED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPlacingSpeed"
    )
    """
    The highest linear speed of the gripper during the final descent onto the target.
    """

    MAXIMUM_PRE_APPROACH_SPEED = "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumPreApproachSpeed"
    """
    The highest linear speed of the gripper on its way to the pose before the grasp.
    """

    MAXIMUM_RELEASE_OPENING_SPEED = "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumReleaseOpeningSpeed"
    """
    The highest speed of the finger joints while the gripper opens to release the object.
    """

    MAXIMUM_RETRACT_SPEED = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumRetractSpeed"
    )
    """
    The highest linear speed of the gripper while it moves away from the placed object.
    """

    MAXIMUM_TRANSPORT_SPEED = "http://aicor.knowledge/ontologies/object-manipulation.owl#MaximumTransportSpeed"
    """
    The highest linear speed of the gripper while it carries the held object above the target, before the final descent.
    """

    OBJECT_SLIDING_FRICTION = "http://aicor.knowledge/ontologies/object-manipulation.owl#ObjectSlidingFriction"
    """
    The sliding friction coefficient between the gripper and the object it grasps.
    """

    RETREAT_DISTANCE = (
        "http://aicor.knowledge/ontologies/object-manipulation.owl#RetreatDistance"
    )
    """
    How far the gripper rises when it leaves a grasp or a placed object.
    """

    RELEASE_CLEARANCE = (
        "http://aicor.knowledge/ontologies/articulated-mechanisms.owl#ReleaseClearance"
    )
    """
    How far the gripper backs off once it has let go of the handle, past where it leaves the bounding box of the body the mechanism moves.
    """

    DETECTED_OBJECT_TYPE = (
        "http://aicor.knowledge/ontologies/perception-attention.owl#DetectedObjectType"
    )
    """
    The type of the objects a detection looks for, such as cups; a name of a type, so without a unit.
    """

    UPRIGHT_TOLERANCE = (
        "http://aicor.knowledge/ontologies/composite-actions.owl#UprightTolerance"
    )
    """
    The largest angle between a carried object's vertical axis and the world's vertical axis at which the object still counts as upright.
    """

    MIXING_DURATION = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#MixingDuration"
    )
    """
    How long the tool stirs the contents.
    """

    NUMBER_OF_CUTS = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#NumberOfCuts"
    )
    """
    How many cuts a cutting makes along the object.
    """

    SLICE_THICKNESS = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#SliceThickness"
    )
    """
    The thickness of each slice a cutting cuts off.
    """

    SWEEP_CYCLE_COUNT = (
        "http://aicor.knowledge/ontologies/tool-interaction.owl#SweepCycleCount"
    )
    """
    How many sweep cycles a wiping makes.
    """

    SWEEP_LENGTH = "http://aicor.knowledge/ontologies/tool-interaction.owl#SweepLength"
    """
    The length of one sweep of the tool over the surface.
    """

    CONTACT_FRICTION = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#ContactFriction"
    )
    """
    The friction coefficient between the manipulator and the source where it is held.
    """

    DELIVERED_AMOUNT = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#DeliveredAmount"
    )
    """
    The amount of material that ends up in the destination.
    """

    DESTINATION_CAPACITY = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#DestinationCapacity"
    )
    """
    The amount of material the destination can hold.
    """

    DESTINATION_RIM_HEIGHT = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#DestinationRimHeight"
    )
    """
    The height of the destination's rim above the surface it stands on.
    """

    FLOW_ONSET_TILT_ANGLE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#FlowOnsetTiltAngle"
    )
    """
    The tilt of the source at which material starts to leave it.
    """

    FLOW_RATE = "http://aicor.knowledge/ontologies/pouring-action.owl#FlowRate"
    """
    The amount of material leaving the source per unit of time during steady flow.
    """

    GRIP_FORCE = "http://aicor.knowledge/ontologies/pouring-action.owl#GripForce"
    """
    The force the manipulator holds the source with.
    """

    HOLDING_HEIGHT_ABOVE_DESTINATION = "http://aicor.knowledge/ontologies/pouring-action.owl#HoldingHeightAboveDestination"
    """
    The height of the gripper's tool frame above the destination's origin, the same in the pre-pour pose and while the source is tilted.
    """

    MATERIAL_DENSITY = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#MaterialDensity"
    )
    """
    The density of the poured material.
    """

    MATERIAL_VISCOSITY = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#MaterialViscosity"
    )
    """
    The viscosity of the poured material.
    """

    MAXIMUM_TILT_ANGLE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#MaximumTiltAngle"
    )
    """
    The largest tilt of the source reached during the pouring.
    """

    MINIMUM_CLEARANCE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#MinimumClearance"
    )
    """
    The smallest distance kept between the source and everything it must not touch.
    """

    OBJECTIVE_WEIGHT = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#ObjectiveWeight"
    )
    """
    The weight an objective has against the other objectives of the pouring.
    """

    POUR_DURATION = "http://aicor.knowledge/ontologies/pouring-action.owl#PourDuration"
    """
    The time from the first to the last material leaving the source.
    """

    POUR_POINT_APPROACH_OFFSET = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#PourPointApproachOffset"
    )
    """
    The distance the gripper's tool frame lies back from the destination's origin toward the robot, along the direction from the robot to the destination turned to the destination's nearest horizontal axis.
    """

    POUR_POINT_SIDE_OFFSET = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#PourPointSideOffset"
    )
    """
    The sideways distance of the gripper's tool frame from the destination's origin, toward the pour side and across the direction from the robot to the destination, beyond the distance the tilt itself requires: the sine of the tilt angle times the height of the source's mouth above the tool frame.
    """

    POURING_TILT_ANGLE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#PouringTiltAngle"
    )
    """
    The angle the gripper turns the held source by, from its upright pre-pour pose to the pour pose, about the horizontal axis across the line from the gripper to the destination's origin, so that the source leans toward the destination.
    """

    REACH_DISTANCE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#ReachDistance"
    )
    """
    The distance from the base of the manipulator to the pouring pose.
    """

    RETRY_BUDGET = "http://aicor.knowledge/ontologies/pouring-action.owl#RetryBudget"
    """
    How many times a recovery may be attempted.
    """

    SOURCE_CAPACITY = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SourceCapacity"
    )
    """
    The amount of material the source can hold.
    """

    SOURCE_EMPTY_MASS = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SourceEmptyMass"
    )
    """
    The mass of the source without material.
    """

    SOURCE_HEIGHT = "http://aicor.knowledge/ontologies/pouring-action.owl#SourceHeight"
    """
    The height of the source from its base to its mouth.
    """

    SOURCE_INITIAL_FILL = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SourceInitialFill"
    )
    """
    The amount of material in the source before the pouring.
    """

    SOURCE_MOUTH_HEIGHT_ABOVE_HAND = "http://aicor.knowledge/ontologies/pouring-action.owl#SourceMouthHeightAboveHand"
    """
    How far the source's mouth lies above the point the hand holds it at.
    """

    SPILL_AMOUNT = "http://aicor.knowledge/ontologies/pouring-action.owl#SpillAmount"
    """
    The amount of material that leaves the source and misses the destination.
    """

    SPILL_TOLERANCE = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SpillTolerance"
    )
    """
    The largest spill amount the pouring still counts as a success with.
    """

    SPOUT_HEIGHT_ABOVE_RIM = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SpoutHeightAboveRim"
    )
    """
    The vertical distance from the outlet of the source to the rim of the destination.
    """

    SPOUT_HORIZONTAL_OFFSET = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#SpoutHorizontalOffset"
    )
    """
    The horizontal distance from the outlet of the source to the centre of the destination opening.
    """

    TARGET_AMOUNT = "http://aicor.knowledge/ontologies/pouring-action.owl#TargetAmount"
    """
    The amount of material the pouring is asked to deliver to the destination.
    """

    TILT_RATE = "http://aicor.knowledge/ontologies/pouring-action.owl#TiltRate"
    """
    How fast the tilt of the source changes while tilting.
    """

    WRIST_TORQUE = "http://aicor.knowledge/ontologies/pouring-action.owl#WristTorque"
    """
    The torque at the wrist when the source is at its maximum tilt.
    """

    @property
    def canonical_unit(self) -> Unit | None:
        """
        The unit a value of this quantity is given in by default; a value may be given in any other unit of the same kind of quantity.
        """
        return {
            ParameterDefinition.FINGERTIP_SEPARATION: Unit.METRE,
            ParameterDefinition.FINGERTIP_SQUEEZE_DEPTH: Unit.METRE,
            ParameterDefinition.EXIT_CLEARANCE: Unit.METRE,
            ParameterDefinition.HIP_ROTATION: Unit.RADIAN,
            ParameterDefinition.APPROACH_CLEARANCE: Unit.METRE,
            ParameterDefinition.MAXIMUM_FINAL_APPROACH_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_GRASP_CLOSING_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_LIFT_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_PLACING_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_PRE_APPROACH_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_RELEASE_OPENING_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_RETRACT_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.MAXIMUM_TRANSPORT_SPEED: Unit.METRE_PER_SECOND,
            ParameterDefinition.OBJECT_SLIDING_FRICTION: Unit.UNITLESS,
            ParameterDefinition.RETREAT_DISTANCE: Unit.METRE,
            ParameterDefinition.RELEASE_CLEARANCE: Unit.METRE,
            ParameterDefinition.UPRIGHT_TOLERANCE: Unit.RADIAN,
            ParameterDefinition.MIXING_DURATION: Unit.SECOND,
            ParameterDefinition.NUMBER_OF_CUTS: Unit.NUMBER,
            ParameterDefinition.SLICE_THICKNESS: Unit.METRE,
            ParameterDefinition.SWEEP_CYCLE_COUNT: Unit.NUMBER,
            ParameterDefinition.SWEEP_LENGTH: Unit.METRE,
            ParameterDefinition.CONTACT_FRICTION: Unit.UNITLESS,
            ParameterDefinition.DELIVERED_AMOUNT: Unit.CUBIC_METRE,
            ParameterDefinition.DESTINATION_CAPACITY: Unit.CUBIC_METRE,
            ParameterDefinition.DESTINATION_RIM_HEIGHT: Unit.METRE,
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE: Unit.RADIAN,
            ParameterDefinition.FLOW_RATE: Unit.CUBIC_METRE_PER_SECOND,
            ParameterDefinition.GRIP_FORCE: Unit.NEWTON,
            ParameterDefinition.HOLDING_HEIGHT_ABOVE_DESTINATION: Unit.METRE,
            ParameterDefinition.MATERIAL_DENSITY: Unit.KILOGRAM_PER_CUBIC_METRE,
            ParameterDefinition.MATERIAL_VISCOSITY: Unit.PASCAL_SECOND,
            ParameterDefinition.MAXIMUM_TILT_ANGLE: Unit.RADIAN,
            ParameterDefinition.MINIMUM_CLEARANCE: Unit.METRE,
            ParameterDefinition.OBJECTIVE_WEIGHT: Unit.UNITLESS,
            ParameterDefinition.POUR_DURATION: Unit.SECOND,
            ParameterDefinition.POUR_POINT_APPROACH_OFFSET: Unit.METRE,
            ParameterDefinition.POUR_POINT_SIDE_OFFSET: Unit.METRE,
            ParameterDefinition.POURING_TILT_ANGLE: Unit.RADIAN,
            ParameterDefinition.REACH_DISTANCE: Unit.METRE,
            ParameterDefinition.RETRY_BUDGET: Unit.NUMBER,
            ParameterDefinition.SOURCE_CAPACITY: Unit.CUBIC_METRE,
            ParameterDefinition.SOURCE_EMPTY_MASS: Unit.KILOGRAM,
            ParameterDefinition.SOURCE_HEIGHT: Unit.METRE,
            ParameterDefinition.SOURCE_INITIAL_FILL: Unit.CUBIC_METRE,
            ParameterDefinition.SOURCE_MOUTH_HEIGHT_ABOVE_HAND: Unit.METRE,
            ParameterDefinition.SPILL_AMOUNT: Unit.CUBIC_METRE,
            ParameterDefinition.SPILL_TOLERANCE: Unit.CUBIC_METRE,
            ParameterDefinition.SPOUT_HEIGHT_ABOVE_RIM: Unit.METRE,
            ParameterDefinition.SPOUT_HORIZONTAL_OFFSET: Unit.METRE,
            ParameterDefinition.TARGET_AMOUNT: Unit.CUBIC_METRE,
            ParameterDefinition.TILT_RATE: Unit.RADIAN_PER_SECOND,
            ParameterDefinition.WRIST_TORQUE: Unit.NEWTON_METRE,
        }.get(self)

    @property
    def depends_on_parameter(self) -> tuple[ParameterDefinition, ...]:
        """
        The value of this quantity follows from the value of that one.
        """
        return {
            ParameterDefinition.ACTION_TECHNIQUE: (),
            ParameterDefinition.FINGERTIP_SEPARATION: (),
            ParameterDefinition.FINGERTIP_SQUEEZE_DEPTH: (),
            ParameterDefinition.TORSO_HEIGHT_SETTING: (),
            ParameterDefinition.EXIT_CLEARANCE: (),
            ParameterDefinition.HIP_ROTATION: (),
            ParameterDefinition.APPROACH_CLEARANCE: (),
            ParameterDefinition.MAXIMUM_FINAL_APPROACH_SPEED: (),
            ParameterDefinition.MAXIMUM_GRASP_CLOSING_SPEED: (),
            ParameterDefinition.MAXIMUM_LIFT_SPEED: (),
            ParameterDefinition.MAXIMUM_PLACING_SPEED: (),
            ParameterDefinition.MAXIMUM_PRE_APPROACH_SPEED: (),
            ParameterDefinition.MAXIMUM_RELEASE_OPENING_SPEED: (),
            ParameterDefinition.MAXIMUM_RETRACT_SPEED: (),
            ParameterDefinition.MAXIMUM_TRANSPORT_SPEED: (),
            ParameterDefinition.OBJECT_SLIDING_FRICTION: (),
            ParameterDefinition.RETREAT_DISTANCE: (),
            ParameterDefinition.RELEASE_CLEARANCE: (),
            ParameterDefinition.DETECTED_OBJECT_TYPE: (),
            ParameterDefinition.UPRIGHT_TOLERANCE: (),
            ParameterDefinition.MIXING_DURATION: (),
            ParameterDefinition.NUMBER_OF_CUTS: (),
            ParameterDefinition.SLICE_THICKNESS: (),
            ParameterDefinition.SWEEP_CYCLE_COUNT: (),
            ParameterDefinition.SWEEP_LENGTH: (),
            ParameterDefinition.CONTACT_FRICTION: (),
            ParameterDefinition.DELIVERED_AMOUNT: (),
            ParameterDefinition.DESTINATION_CAPACITY: (),
            ParameterDefinition.DESTINATION_RIM_HEIGHT: (),
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE: (),
            ParameterDefinition.FLOW_RATE: (),
            ParameterDefinition.GRIP_FORCE: (),
            ParameterDefinition.HOLDING_HEIGHT_ABOVE_DESTINATION: (
                ParameterDefinition.DESTINATION_RIM_HEIGHT,
                ParameterDefinition.SOURCE_HEIGHT,
                ParameterDefinition.SOURCE_MOUTH_HEIGHT_ABOVE_HAND,
            ),
            ParameterDefinition.MATERIAL_DENSITY: (),
            ParameterDefinition.MATERIAL_VISCOSITY: (),
            ParameterDefinition.MAXIMUM_TILT_ANGLE: (),
            ParameterDefinition.MINIMUM_CLEARANCE: (),
            ParameterDefinition.OBJECTIVE_WEIGHT: (),
            ParameterDefinition.POUR_DURATION: (),
            ParameterDefinition.POUR_POINT_APPROACH_OFFSET: (),
            ParameterDefinition.POUR_POINT_SIDE_OFFSET: (),
            ParameterDefinition.POURING_TILT_ANGLE: (
                ParameterDefinition.SOURCE_CAPACITY,
                ParameterDefinition.SOURCE_HEIGHT,
                ParameterDefinition.SOURCE_INITIAL_FILL,
                ParameterDefinition.TARGET_AMOUNT,
            ),
            ParameterDefinition.REACH_DISTANCE: (),
            ParameterDefinition.RETRY_BUDGET: (),
            ParameterDefinition.SOURCE_CAPACITY: (),
            ParameterDefinition.SOURCE_EMPTY_MASS: (),
            ParameterDefinition.SOURCE_HEIGHT: (),
            ParameterDefinition.SOURCE_INITIAL_FILL: (),
            ParameterDefinition.SOURCE_MOUTH_HEIGHT_ABOVE_HAND: (),
            ParameterDefinition.SPILL_AMOUNT: (),
            ParameterDefinition.SPILL_TOLERANCE: (),
            ParameterDefinition.SPOUT_HEIGHT_ABOVE_RIM: (),
            ParameterDefinition.SPOUT_HORIZONTAL_OFFSET: (),
            ParameterDefinition.TARGET_AMOUNT: (),
            ParameterDefinition.TILT_RATE: (),
            ParameterDefinition.WRIST_TORQUE: (),
        }[self]

    @property
    def required_origin(self) -> EvidenceKind:
        """
        The kind of evidence the value a description gives of this quantity must be obtained by.
        """
        return {
            ParameterDefinition.ACTION_TECHNIQUE: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.FINGERTIP_SEPARATION: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.FINGERTIP_SQUEEZE_DEPTH: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.TORSO_HEIGHT_SETTING: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.EXIT_CLEARANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.HIP_ROTATION: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.APPROACH_CLEARANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_FINAL_APPROACH_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_GRASP_CLOSING_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_LIFT_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_PLACING_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_PRE_APPROACH_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_RELEASE_OPENING_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_RETRACT_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MAXIMUM_TRANSPORT_SPEED: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.OBJECT_SLIDING_FRICTION: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.RETREAT_DISTANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.RELEASE_CLEARANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.DETECTED_OBJECT_TYPE: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.UPRIGHT_TOLERANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MIXING_DURATION: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.NUMBER_OF_CUTS: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.SLICE_THICKNESS: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.SWEEP_CYCLE_COUNT: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.SWEEP_LENGTH: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.CONTACT_FRICTION: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.DELIVERED_AMOUNT: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.DESTINATION_CAPACITY: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.DESTINATION_RIM_HEIGHT: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.FLOW_RATE: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.GRIP_FORCE: EvidenceKind.LOGICAL_DERIVATION,
            ParameterDefinition.HOLDING_HEIGHT_ABOVE_DESTINATION: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.MATERIAL_DENSITY: EvidenceKind.DOCUMENT_SOURCE,
            ParameterDefinition.MATERIAL_VISCOSITY: EvidenceKind.DOCUMENT_SOURCE,
            ParameterDefinition.MAXIMUM_TILT_ANGLE: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.MINIMUM_CLEARANCE: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.OBJECTIVE_WEIGHT: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.POUR_DURATION: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.POUR_POINT_APPROACH_OFFSET: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.POUR_POINT_SIDE_OFFSET: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.POURING_TILT_ANGLE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.REACH_DISTANCE: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.RETRY_BUDGET: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.SOURCE_CAPACITY: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SOURCE_EMPTY_MASS: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SOURCE_HEIGHT: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SOURCE_INITIAL_FILL: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SOURCE_MOUTH_HEIGHT_ABOVE_HAND: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SPILL_AMOUNT: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.SPILL_TOLERANCE: EvidenceKind.LLM_GENERATION,
            ParameterDefinition.SPOUT_HEIGHT_ABOVE_RIM: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.SPOUT_HORIZONTAL_OFFSET: EvidenceKind.GEOMETRIC_MEASUREMENT,
            ParameterDefinition.TARGET_AMOUNT: EvidenceKind.TASK_REQUEST,
            ParameterDefinition.TILT_RATE: EvidenceKind.PHYSICS_SIMULATION_RESULT,
            ParameterDefinition.WRIST_TORQUE: EvidenceKind.LOGICAL_DERIVATION,
        }[self]

    @property
    def field_links(self) -> tuple[FieldLink, ...]:
        """
        The fields of the executed action the ontologies tie the member to.
        """
        return {
            ParameterDefinition.FINGERTIP_SEPARATION: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasWidth"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl",
                ),
            ),
            ParameterDefinition.FINGERTIP_SQUEEZE_DEPTH: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasSqueeze"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-aperture-change-action.owl",
                ),
            ),
            ParameterDefinition.TORSO_HEIGHT_SETTING: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTorsoState"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/joint-repositioning-action.owl",
                ),
            ),
            ParameterDefinition.EXIT_CLEARANCE: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasExitClearance"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
            ),
            ParameterDefinition.HIP_ROTATION: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasHipRotation"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
            ),
            ParameterDefinition.DETECTED_OBJECT_TYPE: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasObjectSemAnnotation"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/detecting-action.owl",
                ),
            ),
            ParameterDefinition.UPRIGHT_TOLERANCE: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasUprightThreshold"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/carrying-action.owl",
                ),
            ),
            ParameterDefinition.MIXING_DURATION: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasMixDuration"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/mixing-action.owl",
                ),
            ),
            ParameterDefinition.NUMBER_OF_CUTS: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasNumberOfCutsOnLocalXAxis"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cutting-action.owl",
                ),
            ),
            ParameterDefinition.SLICE_THICKNESS: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasSliceThickness"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cutting-action.owl",
                ),
            ),
            ParameterDefinition.SWEEP_CYCLE_COUNT: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasCycles"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/wiping-action.owl",
                ),
            ),
            ParameterDefinition.SWEEP_LENGTH: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasLength"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/wiping-action.owl",
                ),
            ),
            ParameterDefinition.HOLDING_HEIGHT_ABOVE_DESTINATION: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPourHeight"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
            ParameterDefinition.POUR_POINT_APPROACH_OFFSET: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPourApproachOffset"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
            ParameterDefinition.POUR_POINT_SIDE_OFFSET: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPourSideOffset"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
            ParameterDefinition.POURING_TILT_ANGLE: (
                FieldLink(
                    kind=FieldLinkKind.GIVES_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTiltAngle"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
        }.get(self, ())

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ParameterDefinition.ACTION_TECHNIQUE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            ParameterDefinition.FINGERTIP_SEPARATION: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ParameterDefinition.FINGERTIP_SQUEEZE_DEPTH: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ParameterDefinition.TORSO_HEIGHT_SETTING: "http://aicor.knowledge/ontologies/robot-motion.owl",
            ParameterDefinition.EXIT_CLEARANCE: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ParameterDefinition.HIP_ROTATION: "http://aicor.knowledge/ontologies/mobility-navigation.owl",
            ParameterDefinition.APPROACH_CLEARANCE: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_FINAL_APPROACH_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_GRASP_CLOSING_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_LIFT_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_PLACING_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_PRE_APPROACH_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_RELEASE_OPENING_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_RETRACT_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.MAXIMUM_TRANSPORT_SPEED: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.OBJECT_SLIDING_FRICTION: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.RETREAT_DISTANCE: "http://aicor.knowledge/ontologies/object-manipulation.owl",
            ParameterDefinition.RELEASE_CLEARANCE: "http://aicor.knowledge/ontologies/articulated-mechanisms.owl",
            ParameterDefinition.DETECTED_OBJECT_TYPE: "http://aicor.knowledge/ontologies/perception-attention.owl",
            ParameterDefinition.UPRIGHT_TOLERANCE: "http://aicor.knowledge/ontologies/composite-actions.owl",
            ParameterDefinition.MIXING_DURATION: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ParameterDefinition.NUMBER_OF_CUTS: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ParameterDefinition.SLICE_THICKNESS: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ParameterDefinition.SWEEP_CYCLE_COUNT: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ParameterDefinition.SWEEP_LENGTH: "http://aicor.knowledge/ontologies/tool-interaction.owl",
            ParameterDefinition.CONTACT_FRICTION: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.DELIVERED_AMOUNT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.DESTINATION_CAPACITY: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.DESTINATION_RIM_HEIGHT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.FLOW_ONSET_TILT_ANGLE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.FLOW_RATE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.GRIP_FORCE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.HOLDING_HEIGHT_ABOVE_DESTINATION: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.MATERIAL_DENSITY: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.MATERIAL_VISCOSITY: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.MAXIMUM_TILT_ANGLE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.MINIMUM_CLEARANCE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.OBJECTIVE_WEIGHT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.POUR_DURATION: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.POUR_POINT_APPROACH_OFFSET: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.POUR_POINT_SIDE_OFFSET: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.POURING_TILT_ANGLE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.REACH_DISTANCE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.RETRY_BUDGET: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SOURCE_CAPACITY: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SOURCE_EMPTY_MASS: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SOURCE_HEIGHT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SOURCE_INITIAL_FILL: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SOURCE_MOUTH_HEIGHT_ABOVE_HAND: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SPILL_AMOUNT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SPILL_TOLERANCE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SPOUT_HEIGHT_ABOVE_RIM: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.SPOUT_HORIZONTAL_OFFSET: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.TARGET_AMOUNT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.TILT_RATE: "http://aicor.knowledge/ontologies/pouring-action.owl",
            ParameterDefinition.WRIST_TORQUE: "http://aicor.knowledge/ontologies/pouring-action.owl",
        }[self]


class QuantityKind(OpenValuePartition):
    """
    A kind of quantity, such as volume or plane angle, that values given in units of it can be compared and converted in.
    """

    ANGULAR_ACCELERATION = "http://qudt.org/vocab/quantitykind/AngularAcceleration"
    """
    angular acceleration
    """

    ANGULAR_VELOCITY = "http://qudt.org/vocab/quantitykind/AngularVelocity"
    """
    angular velocity
    """

    COUNT = "http://qudt.org/vocab/quantitykind/Count"
    """
    count
    """

    DENSITY = "http://qudt.org/vocab/quantitykind/Density"
    """
    density
    """

    DIMENSIONLESS = "http://qudt.org/vocab/quantitykind/Dimensionless"
    """
    dimensionless
    """

    DYNAMIC_VISCOSITY = "http://qudt.org/vocab/quantitykind/DynamicViscosity"
    """
    dynamic viscosity
    """

    FORCE = "http://qudt.org/vocab/quantitykind/Force"
    """
    force
    """

    LENGTH = "http://qudt.org/vocab/quantitykind/Length"
    """
    length
    """

    LINEAR_ACCELERATION = "http://qudt.org/vocab/quantitykind/LinearAcceleration"
    """
    linear acceleration
    """

    MASS = "http://qudt.org/vocab/quantitykind/Mass"
    """
    mass
    """

    PLANE_ANGLE = "http://qudt.org/vocab/quantitykind/PlaneAngle"
    """
    plane angle
    """

    SPEED = "http://qudt.org/vocab/quantitykind/Speed"
    """
    speed
    """

    TIME = "http://qudt.org/vocab/quantitykind/Time"
    """
    time
    """

    TORQUE = "http://qudt.org/vocab/quantitykind/Torque"
    """
    torque
    """

    VOLUME = "http://qudt.org/vocab/quantitykind/Volume"
    """
    volume
    """

    VOLUME_FLOW_RATE = "http://qudt.org/vocab/quantitykind/VolumeFlowRate"
    """
    volume flow rate
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            QuantityKind.ANGULAR_ACCELERATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.ANGULAR_VELOCITY: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.COUNT: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.DENSITY: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.DIMENSIONLESS: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.DYNAMIC_VISCOSITY: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.FORCE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.LENGTH: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.LINEAR_ACCELERATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.MASS: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.PLANE_ANGLE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.SPEED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.TIME: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.TORQUE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.VOLUME: "http://aicor.knowledge/ontologies/action-description-core.owl",
            QuantityKind.VOLUME_FLOW_RATE: "http://aicor.knowledge/ontologies/action-description-core.owl",
        }[self]


class RelationAnswerer(OpenValuePartition):
    """
    Who answers whether a relation holds: a computation over the world or a question to a language model.
    """

    MODEL_QUESTION = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#ModelQuestion"
    )
    """
    Whether the relation holds is asked of a language model, and its checked answer kept as a hypothesis.
    """

    WORLD_COMPUTATION = (
        "http://aicor.knowledge/ontologies/action-description-core.owl#WorldComputation"
    )
    """
    Whether the relation holds is computed from the world, such as by inverse kinematics or a camera's view.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            RelationAnswerer.MODEL_QUESTION: "http://aicor.knowledge/ontologies/action-description-core.owl",
            RelationAnswerer.WORLD_COMPUTATION: "http://aicor.knowledge/ontologies/action-description-core.owl",
        }[self]


class Unit(OpenValuePartition):
    """
    A unit of measurement the value of a quantity is given in.
    """

    CENTIMETRE = "http://qudt.org/vocab/unit/CentiM"
    """
    centimetre
    """

    CENTIPOISE = "http://qudt.org/vocab/unit/CentiPOISE"
    """
    centipoise
    """

    DEGREE = "http://qudt.org/vocab/unit/DEG"
    """
    degree
    """

    DEGREE_PER_SECOND = "http://qudt.org/vocab/unit/DEG-PER-SEC"
    """
    degree per second
    """

    GRAM = "http://qudt.org/vocab/unit/GM"
    """
    gram
    """

    GRAM_PER_CUBIC_CENTIMETRE = "http://qudt.org/vocab/unit/GM-PER-CentiM3"
    """
    gram per cubic centimetre
    """

    GRAM_PER_MILLILITRE = "http://qudt.org/vocab/unit/GM-PER-MilliL"
    """
    gram per millilitre
    """

    KILOGRAM = "http://qudt.org/vocab/unit/KiloGM"
    """
    kilogram
    """

    KILOGRAM_PER_LITRE = "http://qudt.org/vocab/unit/KiloGM-PER-L"
    """
    kilogram per litre
    """

    KILOGRAM_PER_CUBIC_METRE = "http://qudt.org/vocab/unit/KiloGM-PER-M3"
    """
    kilogram per cubic metre
    """

    LITRE = "http://qudt.org/vocab/unit/L"
    """
    litre
    """

    LITRE_PER_SECOND = "http://qudt.org/vocab/unit/L-PER-SEC"
    """
    litre per second
    """

    METRE = "http://qudt.org/vocab/unit/M"
    """
    metre
    """

    METRE_PER_SECOND = "http://qudt.org/vocab/unit/M-PER-SEC"
    """
    metre per second
    """

    METRE_PER_SECOND_SQUARED = "http://qudt.org/vocab/unit/M-PER-SEC2"
    """
    metre per second squared
    """

    CUBIC_METRE = "http://qudt.org/vocab/unit/M3"
    """
    cubic metre
    """

    CUBIC_METRE_PER_SECOND = "http://qudt.org/vocab/unit/M3-PER-SEC"
    """
    cubic metre per second
    """

    MILLILITRE = "http://qudt.org/vocab/unit/MilliL"
    """
    millilitre
    """

    MILLILITRE_PER_SECOND = "http://qudt.org/vocab/unit/MilliL-PER-SEC"
    """
    millilitre per second
    """

    MILLIMETRE = "http://qudt.org/vocab/unit/MilliM"
    """
    millimetre
    """

    MILLINEWTON = "http://qudt.org/vocab/unit/MilliN"
    """
    millinewton
    """

    MILLIPASCAL_SECOND = "http://qudt.org/vocab/unit/MilliPA-SEC"
    """
    millipascal second
    """

    NEWTON = "http://qudt.org/vocab/unit/N"
    """
    newton
    """

    NEWTON_CENTIMETRE = "http://qudt.org/vocab/unit/N-CentiM"
    """
    newton centimetre
    """

    NEWTON_METRE = "http://qudt.org/vocab/unit/N-M"
    """
    newton metre
    """

    NUMBER = "http://qudt.org/vocab/unit/NUM"
    """
    number
    """

    PASCAL_SECOND = "http://qudt.org/vocab/unit/PA-SEC"
    """
    pascal second
    """

    RADIAN = "http://qudt.org/vocab/unit/RAD"
    """
    radian
    """

    RADIAN_PER_SECOND = "http://qudt.org/vocab/unit/RAD-PER-SEC"
    """
    radian per second
    """

    RADIAN_PER_SECOND_SQUARED = "http://qudt.org/vocab/unit/RAD-PER-SEC2"
    """
    radian per second squared
    """

    SECOND = "http://qudt.org/vocab/unit/SEC"
    """
    second
    """

    UNITLESS = "http://qudt.org/vocab/unit/UNITLESS"
    """
    unitless
    """

    @property
    def has_quantity_kind(self) -> QuantityKind:
        """
        The kind of quantity the unit measures; units of one kind convert into each other.
        """
        return {
            Unit.CENTIMETRE: QuantityKind.LENGTH,
            Unit.CENTIPOISE: QuantityKind.DYNAMIC_VISCOSITY,
            Unit.DEGREE: QuantityKind.PLANE_ANGLE,
            Unit.DEGREE_PER_SECOND: QuantityKind.ANGULAR_VELOCITY,
            Unit.GRAM: QuantityKind.MASS,
            Unit.GRAM_PER_CUBIC_CENTIMETRE: QuantityKind.DENSITY,
            Unit.GRAM_PER_MILLILITRE: QuantityKind.DENSITY,
            Unit.KILOGRAM: QuantityKind.MASS,
            Unit.KILOGRAM_PER_LITRE: QuantityKind.DENSITY,
            Unit.KILOGRAM_PER_CUBIC_METRE: QuantityKind.DENSITY,
            Unit.LITRE: QuantityKind.VOLUME,
            Unit.LITRE_PER_SECOND: QuantityKind.VOLUME_FLOW_RATE,
            Unit.METRE: QuantityKind.LENGTH,
            Unit.METRE_PER_SECOND: QuantityKind.SPEED,
            Unit.METRE_PER_SECOND_SQUARED: QuantityKind.LINEAR_ACCELERATION,
            Unit.CUBIC_METRE: QuantityKind.VOLUME,
            Unit.CUBIC_METRE_PER_SECOND: QuantityKind.VOLUME_FLOW_RATE,
            Unit.MILLILITRE: QuantityKind.VOLUME,
            Unit.MILLILITRE_PER_SECOND: QuantityKind.VOLUME_FLOW_RATE,
            Unit.MILLIMETRE: QuantityKind.LENGTH,
            Unit.MILLINEWTON: QuantityKind.FORCE,
            Unit.MILLIPASCAL_SECOND: QuantityKind.DYNAMIC_VISCOSITY,
            Unit.NEWTON: QuantityKind.FORCE,
            Unit.NEWTON_CENTIMETRE: QuantityKind.TORQUE,
            Unit.NEWTON_METRE: QuantityKind.TORQUE,
            Unit.NUMBER: QuantityKind.COUNT,
            Unit.PASCAL_SECOND: QuantityKind.DYNAMIC_VISCOSITY,
            Unit.RADIAN: QuantityKind.PLANE_ANGLE,
            Unit.RADIAN_PER_SECOND: QuantityKind.ANGULAR_VELOCITY,
            Unit.RADIAN_PER_SECOND_SQUARED: QuantityKind.ANGULAR_ACCELERATION,
            Unit.SECOND: QuantityKind.TIME,
            Unit.UNITLESS: QuantityKind.DIMENSIONLESS,
        }[self]

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            Unit.CENTIMETRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.CENTIPOISE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.DEGREE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.DEGREE_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.GRAM: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.GRAM_PER_CUBIC_CENTIMETRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.GRAM_PER_MILLILITRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.KILOGRAM: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.KILOGRAM_PER_LITRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.KILOGRAM_PER_CUBIC_METRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.LITRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.LITRE_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.METRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.METRE_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.METRE_PER_SECOND_SQUARED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.CUBIC_METRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.CUBIC_METRE_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.MILLILITRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.MILLILITRE_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.MILLIMETRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.MILLINEWTON: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.MILLIPASCAL_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.NEWTON: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.NEWTON_CENTIMETRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.NEWTON_METRE: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.NUMBER: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.PASCAL_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.RADIAN: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.RADIAN_PER_SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.RADIAN_PER_SECOND_SQUARED: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.SECOND: "http://aicor.knowledge/ontologies/action-description-core.owl",
            Unit.UNITLESS: "http://aicor.knowledge/ontologies/action-description-core.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ActionComponent(DescriptionEntity):
    """
    Reusable descriptive component of action knowledge.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(),
            definition=None,
        )

    requires_capability: list[CapabilityRequirement] = field(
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

    has_monitoring_requirement: list[monitoring_requirements.MonitoringRequirement] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#hasMonitoringRequirement",
                functional=False,
                range_iri="http://aicor.knowledge/ontologies/monitoring-requirements.owl#MonitoringRequirement",
            ).as_dict(),
        )
    )
    """
    Monitor attached to a phase or transition specification.
    """


@dataclass(eq=False, kw_only=True)
class ActionDescription(DescriptionEntity):
    """
    Conceptual description of an action, not an occurring action. Partial descriptions are permitted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionKind"
                    ),
                ),
            ),
            definition=None,
        )

    describes_action: list[ExternalIndividual] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#describesAction",
            functional=False,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Action",
        ).as_dict(),
    )
    """
    An executed or planned action this description describes, named by the IRI its own ontology gives it.
    """

    has_action_kind: ActionKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
            functional=True,
        ).as_dict(),
    )
    """
    The kind of action this description describes.
    """

    has_capability_requirement: list[CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasCapabilityRequirement",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    An ability the action requires of whoever carries it out; no robot or implementation is named.
    """

    has_causal_model: list[CausalSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasCausalModel",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CausalSpecification",
        ).as_dict(),
    )
    """
    A proposed explanation of how the action brings about its outcome.
    """

    has_component: list[ActionComponent] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasComponent",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent",
        ).as_dict(),
    )
    """
    A reusable component of knowledge that belongs to this description.
    """

    has_constraint: list[ConstraintSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasConstraint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConstraintSpecification",
        ).as_dict(),
    )
    """
    A requirement restricting the actions, states or parameter values permitted while the action is carried out.
    """

    has_control: list[ControlSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasControl",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ControlSpecification",
        ).as_dict(),
    )
    """
    An abstract specification of how the action is controlled.
    """

    has_failure_criterion: FailureCriterion | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasFailureCriterion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#FailureCriterion",
        ).as_dict(),
    )
    """
    The criterion by which failure of the action is recognized.
    """

    has_goal: GoalSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasGoal",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#GoalSpecification",
        ).as_dict(),
    )
    """
    The outcome the action is meant to bring about.
    """

    has_narrowing: list[NarrowingSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasNarrowing",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#NarrowingSpecification",
        ).as_dict(),
    )
    """
    What the description sets aside of the description of the action in general, for a narrower kind of the action.
    """

    has_objective: list[ObjectiveSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasObjective",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ObjectiveSpecification",
        ).as_dict(),
    )
    """
    A preference to optimize while carrying out the action; unlike a constraint it may be traded off.
    """

    has_parameter: list[ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    A parameter of the action, with an optional value, unit and bounds.
    """

    has_perspective: list[PerspectiveDescription] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasPerspective",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PerspectiveDescription",
        ).as_dict(),
    )
    """
    A view of the action, such as a frame, an image schema or a force-dynamic description.
    """

    has_phase: list[PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasPhase",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    A phase the action is described to go through.
    """

    has_physical_model: list[PhysicalModelSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasPhysicalModel",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhysicalModelSpecification",
        ).as_dict(),
    )
    """
    A physical model said to apply to the action, with its assumptions and applicability.
    """

    has_precondition: PreconditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasPrecondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PreconditionSpecification",
        ).as_dict(),
    )
    """
    The condition required to hold before the action starts.
    """

    has_recovery: list[RecoverySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRecovery",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#RecoverySpecification",
        ).as_dict(),
    )
    """
    A response described for a failure condition of the action.
    """

    has_role_specification: list[RoleSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#RoleSpecification",
        ).as_dict(),
    )
    """
    The assignment of a participant role of the action to an entity specification.
    """

    has_sub_action_description: list[ActionDescription] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasSubActionDescription",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    The description of an action that is part of this action.
    """

    has_success_criterion: SuccessCriterion | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasSuccessCriterion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#SuccessCriterion",
        ).as_dict(),
    )
    """
    The criterion by which success of the action is judged.
    """

    requires_capability: list[CapabilityRequirement] = field(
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

    has_capability_profile: list[capabilities_strategies.CapabilityProfile] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#hasCapabilityProfile",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#CapabilityProfile",
        ).as_dict(),
    )
    """
    Capability requirements for this action.
    """

    has_strategy: list[capabilities_strategies.ExecutionStrategy] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#hasStrategy",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#ExecutionStrategy",
        ).as_dict(),
    )
    """
    Candidate strategy.
    """

    has_outcome: list[conditions_outcomes.OutcomeSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasOutcome",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification",
        ).as_dict(),
    )
    """
    Transition specification for an action.
    """

    has_failure_profile: list[failure_diagnosis.FailureProfile] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#hasFailureProfile",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureProfile",
        ).as_dict(),
    )
    """
    What can go wrong with the action, why, and what can be done about it.
    """

    evaluation_context: knowledge_context.KnowledgeContext | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#evaluationContext",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#KnowledgeContext",
        ).as_dict(),
    )
    """
    The context in which the conditions and quantities of a description are evaluated.
    """

    has_objective_set: list[objectives_tradeoffs.ObjectiveSet] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#hasObjectiveSet",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveSet",
        ).as_dict(),
    )
    """
    Objective configuration for this action.
    """

    has_relation_pattern: list[participants_relations.RelationPattern] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/participants-relations.owl#hasRelationPattern",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern",
        ).as_dict(),
    )
    """
    Relation pattern available in this action description.
    """

    has_phase_structure: list[phases_transitions.PhaseStructure] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasPhaseStructure",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseStructure",
        ).as_dict(),
    )
    """
    Links a shared action description to a phase graph.
    """

    has_physical_property: list[physical_models.PhysicalPropertySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#hasPhysicalProperty",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalPropertySpecification",
        ).as_dict(),
    )
    """
    Property descriptions available to this action.
    """

    has_simulation_study: list[physical_models.SimulationStudySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#hasSimulationStudy",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#SimulationStudySpecification",
        ).as_dict(),
    )
    """
    A simulation study proposed to obtain or test values of this action.
    """

    has_control_point: list[sensorimotor_events.ControlPointSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#hasControlPoint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#ControlPointSpecification",
        ).as_dict(),
    )
    """
    A point at which what is sensed is compared with what is expected.
    """

    has_event_boundary: list[sensorimotor_events.EventBoundarySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#hasEventBoundary",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/sensorimotor-events.owl#EventBoundarySpecification",
        ).as_dict(),
    )
    """
    A boundary between two phases at which the action is expected to change.
    """

    has_transfer_contract: transfer_contracts.TransferContract | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#hasTransferContract",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#TransferContract",
        ).as_dict(),
    )
    """
    The contract binding the transferred quantities to the source, destination and substance the description's roles name.
    """


@dataclass(eq=False, kw_only=True)
class AnnotationRecord(DescriptionEntity):
    """
    Record of an annotator contribution; an information record, not the computation event.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#AnnotationRecord",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#annotatesDescription",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#contributesClaim",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#producerIdentifier",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    annotates_description: ActionDescription | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#annotatesDescription",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    Annotates Description
    """

    contributes_claim: list[KnowledgeClaim] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#contributesClaim",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    Contributes Claim
    """

    created_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#createdAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    Created At
    """

    producer_identifier: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#producerIdentifier",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Producer Identifier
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


@dataclass(eq=False, kw_only=True)
class ConditionSpecification(ActionComponent):
    """
    A condition described symbolically. Does not assert that the condition holds.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressionLanguage",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    expression_language: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressionLanguage",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Language the expression or equation is written in.
    """

    lexical_expression: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#lexicalExpression",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Lexical Expression
    """

    has_expression: list[conditions_outcomes.BooleanExpression] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasExpression",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression",
        ).as_dict(),
    )
    """
    Root expression for a condition specification.
    """


@dataclass(eq=False, kw_only=True)
class ApplicabilitySpecification(ConditionSpecification):
    """
    Conditions limiting the scope of a claim or model.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class BindingRecord(DescriptionEntity):
    """
    Binding of an entity specification to the world individual filling it, within one knowledge context.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#BindingRecord",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindingContextIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindingTarget",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindsSpecification",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    binding_context_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindingContextIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Binding Context IRI
    """

    binding_target: DescriptionEntity | ConceptReference | ExternalIndividual | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindingTarget",
                functional=True,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    The world individual filling the bound entity specification, named by the IRI the world's own ontology gives it.
    """

    binds_specification: EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#bindsSpecification",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Binds Specification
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


@dataclass(eq=False, kw_only=True)
class CapabilityRequirement(ActionComponent):
    """
    Abstract required ability; no robot or implementation is required.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    required_minimum: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#requiredMinimum",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    The smallest value, in the requirement's unit, a quality of the required kind may have to meet the requirement.
    """

    required_property_kind: physical_models.PropertyKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#requiredPropertyKind",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PropertyKind",
        ).as_dict(),
    )
    """
    The kind of quality a thing must have to meet the requirement.
    """

    required_unit: Unit | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/capabilities-strategies.owl#requiredUnit",
            functional=True,
        ).as_dict(),
    )
    """
    The unit the requirement's minimum is given in.
    """


@dataclass(eq=False, kw_only=True)
class CausalSpecification(ActionComponent):
    """
    Proposed explanatory or causal model, whose support is recorded in claims.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#CausalSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Claim(DescriptionEntity):
    """
    Evidence-bearing assertion of a statement about anything, such as an individual of a world; its statement is not automatically asserted as a fact.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#Claim",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasStatement",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#Statement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasStatus",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EpistemicStatus"
                    ),
                ),
            ),
            definition=None,
        )

    has_evidence: list[EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasEvidence",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    Has Evidence
    """

    has_statement: Statement | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasStatement",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#Statement",
        ).as_dict(),
    )
    """
    Has Statement
    """

    has_status: EpistemicStatus | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasStatus",
            functional=True,
        ).as_dict(),
    )
    """
    Has Status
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


@dataclass(eq=False, kw_only=True)
class ConstraintSpecification(ConditionSpecification):
    """
    Requirement restricting permissible actions, states or parameters.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConstraintSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ControlSpecification(ActionComponent):
    """
    Optional abstract control specification without mandatory robot joints or actuators.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ControlSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ParameterSpecification(ActionComponent):
    """
    Description of a parameter, including an optional value, unit and bounds. Absence means unspecified.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
            ),
            definition=None,
        )

    has_parameter_definition: ParameterDefinition | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
            functional=True,
        ).as_dict(),
    )
    """
    The named quantity the parameter gives a value for.
    """

    has_value_evidence: EvidenceRecord | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasValueEvidence",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    The record of how the parameter's value was obtained.
    """

    lower_bound: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#lowerBound",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    Lower Bound
    """

    numeric_value: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#numericValue",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    Numeric Value
    """

    unit_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Unit identifier. No implicit conversion.
    """

    upper_bound: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#upperBound",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    Upper Bound
    """

    error_coordinate: list[robot_motion.CoordinateSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#errorCoordinate",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/robot-motion.owl#CoordinateSpecification",
        ).as_dict(),
    )
    """
    Error coordinate
    """

    error_target: list[ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#errorTarget",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Error reference target
    """


@dataclass(eq=False, kw_only=True)
class DefinedParameter(ParameterSpecification):
    """
    A parameter giving a value for a named quantity: it states the value, its bounds, its unit and how the value was obtained.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#DefinedParameter",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasValueEvidence",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#lowerBound",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#decimal"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#numericValue",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#decimal"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#upperBound",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#decimal"),
                ),
            ),
            definition=IntersectionOf(
                operands=(
                    NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                    PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.SOME,
                        filler=NamedClass(
                            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterDefinition"
                        ),
                    ),
                )
            ),
        )


@dataclass(eq=False, kw_only=True)
class EntitySpecification(ActionComponent):
    """
    Intensional specification of the entity filling a role, by the kinds of entity that may fill it; a binding record names the world individual filling it in a scene.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    handle_of: list[EntitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#handleOf",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Handle of
    """

    manipulator_of: list[EntitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#manipulatorOf",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Manipulator of
    """

    working_part_of: list[EntitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/tool-interaction.owl#workingPartOf",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Working part of
    """


@dataclass(eq=False, kw_only=True)
class EvidenceRecord(DescriptionEntity):
    """
    Record of a source or result supporting or challenging a claim.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#evidenceKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
            ),
            definition=None,
        )

    evidence_kind: EvidenceKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#evidenceKind",
            functional=True,
        ).as_dict(),
    )
    """
    Evidence Kind
    """

    evidence_text: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#evidenceText",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Evidence Text
    """

    source_iri: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#sourceIRI",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Source IRI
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

    source_snapshot: list[knowledge_context.SourceSnapshot] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sourceSnapshot",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/knowledge-context.owl#SourceSnapshot",
        ).as_dict(),
    )
    """
    Source Snapshot
    """


@dataclass(eq=False, kw_only=True)
class FailureCriterion(ConditionSpecification):
    """
    Criterion used to recognize failure.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#FailureCriterion",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class GoalSpecification(ConditionSpecification):
    """
    Desired outcome specification; does not imply an actual agent or achieved state.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#GoalSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class KnowledgeClaim(Claim):
    """
    Evidence-bearing assertion about descriptive content; its statement is not automatically asserted as a world fact.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#aboutComponent",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    about_component: list[ActionComponent] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#aboutComponent",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent",
        ).as_dict(),
    )
    """
    About Component
    """

    has_applicability: list[ApplicabilitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
        ).as_dict(),
    )
    """
    Domain of applicability, not a universal guarantee.
    """


@dataclass(eq=False, kw_only=True)
class KnowledgeRecord(DescriptionEntity):
    """
    Versioned information artifact expressing a shared action description, with claims and annotation history.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressesDescription",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#recordVersion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    expresses_description: ActionDescription | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressesDescription",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    Expresses Description
    """

    has_annotation: list[AnnotationRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasAnnotation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#AnnotationRecord",
        ).as_dict(),
    )
    """
    Has Annotation
    """

    has_binding: list[BindingRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasBinding",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#BindingRecord",
        ).as_dict(),
    )
    """
    Has Binding
    """

    has_claim: list[KnowledgeClaim] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasClaim",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeClaim",
        ).as_dict(),
    )
    """
    Has Claim
    """

    previous_version: list[KnowledgeRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#previousVersion",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#KnowledgeRecord",
        ).as_dict(),
    )
    """
    Previous Version
    """

    record_version: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#recordVersion",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Record Version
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


@dataclass(eq=False, kw_only=True)
class NarrowingSpecification(ActionComponent):
    """
    What the description of a narrower kind of an action says of a part of the description of the action in general: that the part does not hold for the narrower action, and what holds in its place where something does.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#NarrowingSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#setsAside",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent"
                    ),
                ),
            ),
            definition=None,
        )

    holds_instead: list[ActionComponent] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#holdsInstead",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent",
        ).as_dict(),
    )
    """
    A part that holds for the narrower action in place of what is set aside.
    """

    sets_aside: list[ActionComponent] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#setsAside",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionComponent",
        ).as_dict(),
    )
    """
    A part of the description of the action in general that does not hold for the narrower action.
    """


@dataclass(eq=False, kw_only=True)
class ObjectiveSpecification(ActionComponent):
    """
    Optimization preference; distinct from a hard constraint.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ObjectiveSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    objective_direction: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#objectiveDirection",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Objective Direction
    """

    priority: list[int] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#priority",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#integer",
        ).as_dict(),
    )
    """
    Priority
    """


@dataclass(eq=False, kw_only=True)
class ParticipantRole(DescriptionEntity):
    """
    Role defined by an action description, such as source, destination or manipulated object.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParticipantRole",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Role",
            ),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PerspectiveDescription(ActionComponent):
    """
    Extension point for frames, image schemas, force dynamics and other views.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#PerspectiveDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PhaseSpecification(ActionComponent):
    """
    Description of a phase; not an event occurrence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    stage_role: list[mobility_navigation.MobilityStageRole] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#stageRole",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/mobility-navigation.owl#MobilityStageRole",
        ).as_dict(),
    )
    """
    Stage role
    """

    entry_condition: ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#entryCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Declared phase-entry requirement; guard assessment alone does not enforce it.
    """

    exit_condition: ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#exitCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Declared phase-completion requirement.
    """

    expected_outcome: list[conditions_outcomes.OutcomeSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#expectedOutcome",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification",
        ).as_dict(),
    )
    """
    Intended outcome using the existing conditions/outcomes module.
    """

    has_phase_kind: phases_transitions.PhaseKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasPhaseKind",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseKind",
        ).as_dict(),
    )
    """
    The kind of phase this phase specification describes.
    """

    invariant_condition: list[ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#invariantCondition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition intended to hold during a phase; observations do not prove continuous validity.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalModelSpecification(ActionComponent):
    """
    Description of a physical model with assumptions and applicability; not physics validation.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhysicalModelSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PreconditionSpecification(ConditionSpecification):
    """
    Condition required before an action or phase.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#PreconditionSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class QuantityValue(DescriptionEntity):
    """
    The value a quality of a thing has: a number, its data value, in a unit.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#QuantityValue",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Region",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#Unit"
                    ),
                ),
            ),
            definition=None,
        )

    has_unit: Unit | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
            functional=True,
        ).as_dict(),
    )
    """
    The unit the number of a quantity value is given in.
    """


@dataclass(eq=False, kw_only=True)
class RecoverySpecification(ActionComponent):
    """
    Description of a response to a failure condition.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#RecoverySpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class RoleSpecification(ActionComponent):
    """
    Associates a conceptual participant role with an entity specification in this description.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#RoleSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasEntitySpecification",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParticipantRole"
                    ),
                ),
            ),
            definition=None,
        )

    has_entity_specification: EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasEntitySpecification",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Has Entity Specification
    """

    specifies_role: ParticipantRole | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParticipantRole",
        ).as_dict(),
    )
    """
    Specifies Role
    """


@dataclass(eq=False, kw_only=True)
class Statement(DescriptionEntity):
    """
    Reified subject/predicate/object statement. The predicate is encoded as an IRI literal; no RDF assertion is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#Statement",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementPredicateIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementSubject",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity"
                    ),
                ),
            ),
            definition=None,
        )

    statement_literal: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementLiteral",
            functional=False,
        ).as_dict(),
    )
    """
    Statement Literal
    """

    statement_object: list[
        DescriptionEntity | ConceptReference | ExternalIndividual
    ] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementObject",
            functional=False,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
        ).as_dict(),
    )
    """
    Statement Object
    """

    statement_predicate_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementPredicateIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Statement Predicate IRI
    """

    statement_subject: (
        DescriptionEntity | ConceptReference | ExternalIndividual | None
    ) = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#statementSubject",
            functional=True,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
        ).as_dict(),
    )
    """
    Statement Subject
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


@dataclass(eq=False, kw_only=True)
class SuccessCriterion(ConditionSpecification):
    """
    Criterion used to judge success; not a report of success.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#SuccessCriterion",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AboutComponentProperty(ObjectPropertyDescriptor):
    """
    About Component
    """


@dataclass(kw_only=True, eq=False)
class AnnotatesDescriptionProperty(ObjectPropertyDescriptor):
    """
    Annotates Description
    """


@dataclass(kw_only=True, eq=False)
class AppliesDuringProperty(ObjectPropertyDescriptor):
    """
    Optional phase it applies during.
    """


@dataclass(kw_only=True, eq=False)
class BindsSpecificationProperty(ObjectPropertyDescriptor):
    """
    Binds Specification
    """


@dataclass(kw_only=True, eq=False)
class ContributesClaimProperty(ObjectPropertyDescriptor):
    """
    Contributes Claim
    """


@dataclass(kw_only=True, eq=False)
class ExpressesDescriptionProperty(ObjectPropertyDescriptor):
    """
    Expresses Description
    """


@dataclass(kw_only=True, eq=False)
class HasAnnotationProperty(ObjectPropertyDescriptor):
    """
    Has Annotation
    """


@dataclass(kw_only=True, eq=False)
class HasApplicabilityProperty(ObjectPropertyDescriptor):
    """
    Domain of applicability, not a universal guarantee.
    """


@dataclass(kw_only=True, eq=False)
class HasBindingProperty(ObjectPropertyDescriptor):
    """
    Has Binding
    """


@dataclass(kw_only=True, eq=False)
class HasComponentProperty(ObjectPropertyDescriptor):
    """
    A reusable component of knowledge that belongs to this description.
    """


@dataclass(kw_only=True, eq=False)
class RequiresCapabilityProperty(ObjectPropertyDescriptor):
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """


@dataclass(kw_only=True, eq=False)
class HasCapabilityRequirementProperty(
    HasComponentProperty, RequiresCapabilityProperty
):
    """
    An ability the action requires of whoever carries it out; no robot or implementation is named.
    """


@dataclass(kw_only=True, eq=False)
class HasCausalModelProperty(HasComponentProperty):
    """
    A proposed explanation of how the action brings about its outcome.
    """


@dataclass(kw_only=True, eq=False)
class HasClaimProperty(ObjectPropertyDescriptor):
    """
    Has Claim
    """


@dataclass(kw_only=True, eq=False)
class HasConstraintProperty(HasComponentProperty):
    """
    A requirement restricting the actions, states or parameter values permitted while the action is carried out.
    """


@dataclass(kw_only=True, eq=False)
class HasControlProperty(HasComponentProperty):
    """
    An abstract specification of how the action is controlled.
    """


@dataclass(kw_only=True, eq=False)
class HasEntitySpecificationProperty(ObjectPropertyDescriptor):
    """
    Has Entity Specification
    """


@dataclass(kw_only=True, eq=False)
class HasEvidenceProperty(ObjectPropertyDescriptor):
    """
    Has Evidence
    """


@dataclass(kw_only=True, eq=False)
class HasFailureCriterionProperty(HasComponentProperty):
    """
    The criterion by which failure of the action is recognized.
    """


@dataclass(kw_only=True, eq=False)
class HasGoalProperty(HasComponentProperty):
    """
    The outcome the action is meant to bring about.
    """


@dataclass(kw_only=True, eq=False)
class HasNarrowingProperty(HasComponentProperty):
    """
    What the description sets aside of the description of the action in general, for a narrower kind of the action.
    """


@dataclass(kw_only=True, eq=False)
class HasObjectiveProperty(HasComponentProperty):
    """
    A preference to optimize while carrying out the action; unlike a constraint it may be traded off.
    """


@dataclass(kw_only=True, eq=False)
class HasParameterProperty(HasComponentProperty):
    """
    A parameter of the action, with an optional value, unit and bounds.
    """


@dataclass(kw_only=True, eq=False)
class HasPerspectiveProperty(HasComponentProperty):
    """
    A view of the action, such as a frame, an image schema or a force-dynamic description.
    """


@dataclass(kw_only=True, eq=False)
class HasPhaseProperty(HasComponentProperty):
    """
    A phase the action is described to go through.
    """


@dataclass(kw_only=True, eq=False)
class HasPhysicalModelProperty(HasComponentProperty):
    """
    A physical model said to apply to the action, with its assumptions and applicability.
    """


@dataclass(kw_only=True, eq=False)
class HasPreconditionProperty(HasComponentProperty):
    """
    The condition required to hold before the action starts.
    """


@dataclass(kw_only=True, eq=False)
class HasRecoveryProperty(HasComponentProperty):
    """
    A response described for a failure condition of the action.
    """


@dataclass(kw_only=True, eq=False)
class HasRoleSpecificationProperty(HasComponentProperty):
    """
    The assignment of a participant role of the action to an entity specification.
    """


@dataclass(kw_only=True, eq=False)
class HasStatementProperty(ObjectPropertyDescriptor):
    """
    Has Statement
    """


@dataclass(kw_only=True, eq=False)
class HasSubActionDescriptionProperty(ObjectPropertyDescriptor):
    """
    The description of an action that is part of this action.
    """


@dataclass(kw_only=True, eq=False)
class HasSuccessCriterionProperty(HasComponentProperty):
    """
    The criterion by which success of the action is judged.
    """


@dataclass(kw_only=True, eq=False)
class HasValueEvidenceProperty(ObjectPropertyDescriptor):
    """
    The record of how the parameter's value was obtained.
    """


@dataclass(kw_only=True, eq=False)
class HoldsInsteadProperty(ObjectPropertyDescriptor):
    """
    A part that holds for the narrower action in place of what is set aside.
    """


@dataclass(kw_only=True, eq=False)
class PreviousVersionProperty(ObjectPropertyDescriptor):
    """
    Previous Version
    """


@dataclass(kw_only=True, eq=False)
class SetsAsideProperty(ObjectPropertyDescriptor):
    """
    A part of the description of the action in general that does not hold for the narrower action.
    """


@dataclass(kw_only=True, eq=False)
class SpecifiesRoleProperty(ObjectPropertyDescriptor):
    """
    Specifies Role
    """


# %% descriptor attachments

KnowledgeClaim.about_component = AboutComponentProperty(
    domain=KnowledgeClaim, field_name="about_component"
)
AnnotationRecord.annotates_description = AnnotatesDescriptionProperty(
    domain=AnnotationRecord, field_name="annotates_description"
)
BindingRecord.binds_specification = BindsSpecificationProperty(
    domain=BindingRecord, field_name="binds_specification"
)
AnnotationRecord.contributes_claim = ContributesClaimProperty(
    domain=AnnotationRecord, field_name="contributes_claim"
)
KnowledgeRecord.expresses_description = ExpressesDescriptionProperty(
    domain=KnowledgeRecord, field_name="expresses_description"
)
KnowledgeRecord.has_annotation = HasAnnotationProperty(
    domain=KnowledgeRecord, field_name="has_annotation"
)
KnowledgeClaim.has_applicability = HasApplicabilityProperty(
    domain=KnowledgeClaim, field_name="has_applicability"
)
KnowledgeRecord.has_binding = HasBindingProperty(
    domain=KnowledgeRecord, field_name="has_binding"
)
ActionDescription.has_capability_requirement = HasCapabilityRequirementProperty(
    domain=ActionDescription, field_name="has_capability_requirement"
)
ActionDescription.has_causal_model = HasCausalModelProperty(
    domain=ActionDescription, field_name="has_causal_model"
)
KnowledgeRecord.has_claim = HasClaimProperty(
    domain=KnowledgeRecord, field_name="has_claim"
)
ActionDescription.has_component = HasComponentProperty(
    domain=ActionDescription, field_name="has_component"
)
ActionDescription.has_constraint = HasConstraintProperty(
    domain=ActionDescription, field_name="has_constraint"
)
ActionDescription.has_control = HasControlProperty(
    domain=ActionDescription, field_name="has_control"
)
RoleSpecification.has_entity_specification = HasEntitySpecificationProperty(
    domain=RoleSpecification, field_name="has_entity_specification"
)
Claim.has_evidence = HasEvidenceProperty(domain=Claim, field_name="has_evidence")
ActionDescription.has_failure_criterion = HasFailureCriterionProperty(
    domain=ActionDescription, field_name="has_failure_criterion"
)
ActionDescription.has_goal = HasGoalProperty(
    domain=ActionDescription, field_name="has_goal"
)
ActionDescription.has_narrowing = HasNarrowingProperty(
    domain=ActionDescription, field_name="has_narrowing"
)
ActionDescription.has_objective = HasObjectiveProperty(
    domain=ActionDescription, field_name="has_objective"
)
ActionDescription.has_parameter = HasParameterProperty(
    domain=ActionDescription, field_name="has_parameter"
)
ActionDescription.has_perspective = HasPerspectiveProperty(
    domain=ActionDescription, field_name="has_perspective"
)
ActionDescription.has_phase = HasPhaseProperty(
    domain=ActionDescription, field_name="has_phase"
)
ActionDescription.has_physical_model = HasPhysicalModelProperty(
    domain=ActionDescription, field_name="has_physical_model"
)
ActionDescription.has_precondition = HasPreconditionProperty(
    domain=ActionDescription, field_name="has_precondition"
)
ActionDescription.has_recovery = HasRecoveryProperty(
    domain=ActionDescription, field_name="has_recovery"
)
ActionDescription.has_role_specification = HasRoleSpecificationProperty(
    domain=ActionDescription, field_name="has_role_specification"
)
Claim.has_statement = HasStatementProperty(domain=Claim, field_name="has_statement")
ActionDescription.has_sub_action_description = HasSubActionDescriptionProperty(
    domain=ActionDescription, field_name="has_sub_action_description"
)
ActionDescription.has_success_criterion = HasSuccessCriterionProperty(
    domain=ActionDescription, field_name="has_success_criterion"
)
ParameterSpecification.has_value_evidence = HasValueEvidenceProperty(
    domain=ParameterSpecification, field_name="has_value_evidence"
)
NarrowingSpecification.holds_instead = HoldsInsteadProperty(
    domain=NarrowingSpecification, field_name="holds_instead"
)
KnowledgeRecord.previous_version = PreviousVersionProperty(
    domain=KnowledgeRecord, field_name="previous_version"
)
ActionComponent.requires_capability = RequiresCapabilityProperty(
    domain=ActionComponent, field_name="requires_capability"
)
ActionDescription.requires_capability = RequiresCapabilityProperty(
    domain=ActionDescription, field_name="requires_capability"
)
NarrowingSpecification.sets_aside = SetsAsideProperty(
    domain=NarrowingSpecification, field_name="sets_aside"
)
RoleSpecification.specifies_role = SpecifiesRoleProperty(
    domain=RoleSpecification, field_name="specifies_role"
)
