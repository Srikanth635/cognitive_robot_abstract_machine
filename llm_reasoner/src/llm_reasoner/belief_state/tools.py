"""
The tools a language model asks the belief state by: one per capability, each taking
handles and kind names and answering handles and graded values as data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from llm_reasoner.belief_state.exceptions import (
    GripperWithoutTwoFingers,
    HandleNamesOtherKind,
    UnknownKind,
    NothingSupportsTheBody,
)
from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.grasp_measures import (
    FingerSurface,
    FingertipShape,
    GraspMeasureMethod,
)
from llm_reasoner.belief_state.grasp_kinds import GraspParameter
from llm_reasoner.belief_state.grasp_outcomes import GraspOutcomeMethod
from llm_reasoner.belief_state.grasps import (
    GraspMethod,
    GraspStrategyMethod,
    PlacedGraspCandidate,
)
from llm_reasoner.belief_state.resting_spots import RestingSpotMethod
from llm_reasoner.belief_state.standing_poses import StandingPoseMethod
from llm_reasoner.belief_state.support_edges import SupportEdgeFinder
from llm_reasoner.belief_state.poses import PoseKey
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, GradedValueKey, ValueSetup
from llm_reasoner.exceptions import LLMReasonerError
from llm_reasoner.tools import Tool, ToolDefinition, ToolOutcome
from llm_reasoner.world.exceptions import FactNotKnown
from llm_reasoner.world.facts import WorldFact


# %% names
class BeliefStateToolFile(PathEnumeration):
    """
    The files defining the belief state's tools, each named for the tool it defines.
    """

    LIST_KINDS = Path(__file__).parent / "tool_definitions" / "list_kinds.json"
    """
    The kinds of individual the world holds.
    """

    LIST_INDIVIDUALS = (
        Path(__file__).parent / "tool_definitions" / "list_individuals.json"
    )
    """
    The individuals of a kind.
    """

    DESCRIBE_INDIVIDUAL = (
        Path(__file__).parent / "tool_definitions" / "describe_individual.json"
    )
    """
    The physical facts of one individual.
    """

    LIST_SUPPORTING_BODIES = (
        Path(__file__).parent / "tool_definitions" / "list_supporting_bodies.json"
    )
    """
    The bodies an individual rests on.
    """

    LIST_THINGS_RESTING_ON = (
        Path(__file__).parent / "tool_definitions" / "list_things_resting_on.json"
    )
    """
    The things resting on a body.
    """

    LIST_ENCLOSING_BODIES = (
        Path(__file__).parent / "tool_definitions" / "list_enclosing_bodies.json"
    )
    """
    The bodies an individual lies inside.
    """

    LIST_CONTAINED_THINGS = (
        Path(__file__).parent / "tool_definitions" / "list_contained_things.json"
    )
    """
    The things lying inside a body.
    """

    LIST_THINGS_HELD_BY_ROBOT = (
        Path(__file__).parent / "tool_definitions" / "list_things_held_by_robot.json"
    )
    """
    The things a robot holds.
    """

    LIST_THINGS_HELD_BY_GRIPPER = (
        Path(__file__).parent / "tool_definitions" / "list_things_held_by_gripper.json"
    )
    """
    The things one gripper holds.
    """

    LIST_POUR_DESTINATIONS = (
        Path(__file__).parent / "tool_definitions" / "list_pour_destinations.json"
    )
    """
    The containers a thing can be poured into.
    """

    LIST_GRASP_CANDIDATES = (
        Path(__file__).parent / "tool_definitions" / "list_grasp_candidates.json"
    )
    """
    Answers the grasps a graspable thing offers.
    """

    DESCRIBE_GRASP_STRATEGY = (
        Path(__file__).parent / "tool_definitions" / "describe_grasp_strategy.json"
    )
    """
    Answers where a graspable thing may be grasped: the kind of grasp and the range of
    each of its parameters.
    """

    PROPOSE_GRASP = Path(__file__).parent / "tool_definitions" / "propose_grasp.json"
    """
    Places a grasp on a graspable thing from the parameter values a model states.
    """

    MEASURE_GRASP = Path(__file__).parent / "tool_definitions" / "measure_grasp.json"
    """
    Answers what a grasp meets where it takes hold, and the measures of an arm's
    gripper.
    """

    DESCRIBE_SUPPORT_EDGE = (
        Path(__file__).parent / "tool_definitions" / "describe_support_edge.json"
    )
    """
    Answers what a thing rests on and the edge of that support's top nearest it.
    """

    LIST_STANDING_POSES = (
        Path(__file__).parent / "tool_definitions" / "list_standing_poses.json"
    )
    """
    Answers where the robot could stand to reach a thing or a place with an arm.
    """

    LIST_RESTING_SPOTS = (
        Path(__file__).parent / "tool_definitions" / "list_resting_spots.json"
    )
    """
    Answers the spots offered for putting a thing down.
    """

    DERIVE_CONTAINER_CAPACITY = (
        Path(__file__).parent / "tool_definitions" / "derive_container_capacity.json"
    )
    """
    The volume a container holds.
    """

    DERIVE_FILL_VOLUME = (
        Path(__file__).parent / "tool_definitions" / "derive_fill_volume.json"
    )
    """
    How much a container holds now.
    """

    DERIVE_CONTAINER_HEIGHT = (
        Path(__file__).parent / "tool_definitions" / "derive_container_height.json"
    )
    """
    How tall a container is.
    """

    DERIVE_MOUTH_HEIGHT_ABOVE_HAND = (
        Path(__file__).parent
        / "tool_definitions"
        / "derive_mouth_height_above_hand.json"
    )
    """
    How far a held container's mouth lies above the hand.
    """

    DERIVE_REACH_DISTANCE = (
        Path(__file__).parent / "tool_definitions" / "derive_reach_distance.json"
    )
    """
    How far a container's opening is from an agent.
    """

    DERIVE_FLOW_ONSET_TILT = (
        Path(__file__).parent / "tool_definitions" / "derive_flow_onset_tilt.json"
    )
    """
    The tilt from which a container lets its contents out.
    """


class BeliefStateInputKey(StrEnum):
    """
    The keys of the inputs the belief state's tools take.
    """

    KIND = "kind"
    """
    The name of a kind of individual.
    """

    HANDLE = "handle"
    """
    The handle of the individual asked about.
    """

    AGENT_HANDLE = "agent_handle"
    """
    The handle of the agent a distance is measured from.
    """

    ARM_HANDLE = "arm_handle"
    """
    The handle of the arm something is reached with.
    """

    GRAVITY_AZIMUTH = "gravity_azimuth"
    """
    The direction toward which a container is tilted.
    """

    PARAMETERS = "parameters"
    """
    The values a grasp is proposed with, by parameter.
    """


class BeliefStateResultKey(StrEnum):
    """
    The keys of what the belief state's tools answer.
    """

    KINDS = "kinds"
    """
    The kinds of individual the world holds.
    """

    KIND = "kind"
    """
    The name of a kind, or of the kind of an individual.
    """

    INDIVIDUAL_COUNT = "individual_count"
    """
    How many individuals are of a kind.
    """

    INDIVIDUALS = "individuals"
    """
    The individuals answered.
    """

    HANDLE = "handle"
    """
    The handle of an individual.
    """

    NAME = "name"
    """
    The name the world gives an individual.
    """

    SHAPE_DIGEST = "shape_digest"
    """
    The digest naming the surface of an individual.
    """

    POSE = "pose"
    """
    Where an individual is and how it is turned.
    """

    EXTENT = "extent"
    """
    How far the surface of an individual reaches along each axis of its own frame.
    """

    MASS = "mass"
    """
    The mass of an individual.
    """

    MATERIAL = "material"
    """
    The material the scene states an individual holds.
    """

    FILL_SHARE = "fill_share"
    """
    How full the scene states an individual is.
    """

    HELD_AT = "held_at"
    """
    The pose of the hand holding an individual.
    """

    GRASPS = "grasps"
    """
    The grasps a thing offers.
    """

    GRASPABLE = "graspable"
    """
    The handle of the thing a grasp takes hold of.
    """

    GRASP_POSE = "grasp_pose"
    """
    Where the gripper takes hold, in the frame of the thing it takes hold of.
    """

    PARAMETERS = "parameters"
    """
    The value of each parameter a grasp was placed by.
    """

    GRASP_STRATEGY = "grasp_strategy"
    """
    The name of the strategy saying where a thing may be grasped.
    """

    GRASP_KIND = "grasp_kind"
    """
    The name of the kind of grasp a strategy allows.
    """

    PARAMETERS_OUTSIDE_RANGES = "parameters_outside_ranges"
    """
    The parameters a grasp was placed by whose value lies outside the range the thing's
    strategy allows.
    """

    OUTCOMES_TRIED = "outcomes_tried"
    """
    What the pick-ups tried by a grasp did to the thing, in the order they were tried.
    """

    PARAMETER_RANGES = "parameter_ranges"
    """
    The range a strategy allows each parameter of a grasp on a thing.
    """

    GRASP_MEASURES = "grasp_measures"
    """
    What a grasp meets where it takes hold.
    """

    MATERIAL_BETWEEN_FINGERS = "material_between_fingers"
    """
    How much material of the thing lies between the fingers of a grasp.
    """

    MATERIAL_SEARCHED = "material_searched"
    """
    How far to either side of a grasp point material of the thing was looked for.
    """

    ROOM_SEARCHED = "room_searched"
    """
    How far behind a surface a finger meets something else was looked for.
    """

    FINGER_SURFACES = "finger_surfaces"
    """
    The surface each finger of a grasp meets.
    """

    SIDE = "side"
    """
    The side of the grasp point a finger stands on.
    """

    ELEVATION = "elevation"
    """
    How far the direction from the grasp point to a finger points above the horizontal.
    """

    DISTANCE_FROM_GRASP_POINT = "distance_from_grasp_point"
    """
    How far from the grasp point the surface a finger meets lies.
    """

    ANGLE_OFF_SQUARE = "angle_off_square"
    """
    The angle between the surface a finger meets and a finger pad square to the closing
    axis.
    """

    ROOM_BEHIND = "room_behind"
    """
    How far behind the surface a finger meets the finger has room.
    """

    BODY_BEHIND = "body_behind"
    """
    The handle of the body that ends the room behind a surface.
    """

    GRIPPER_MEASURES = "gripper_measures"
    """
    The measures of a gripper that a grasp has to fit.
    """

    OPENING = "opening"
    """
    How far apart the fingertips of a gripper stand when it is open.
    """

    FINGERTIP_THICKNESS = "fingertip_thickness"
    """
    How thick the fingertips of a gripper are beyond the point where its fingers meet.
    """

    FINGERTIP_END_THICKNESS = "fingertip_end_thickness"
    """
    How thick the fingertips of a gripper are near their end.
    """

    FINGERTIP_END_DEPTH = "fingertip_end_depth"
    """
    How much of a fingertip, from its foremost point back, counts as its end.
    """

    FINGERTIP_REACH = "fingertip_reach"
    """
    How far the fingertips of a gripper stand beyond the point where its fingers meet.
    """

    THING = "thing"
    """
    The handle of the thing asked about.
    """

    SUPPORT_EDGE = "support_edge"
    """
    The edge of a support's top nearest a thing resting on it.
    """

    SUPPORT = "support"
    """
    The handle of the body a thing rests on.
    """

    TOP_HEIGHT = "top_height"
    """
    The height of a support's top in the world.
    """

    EDGE_POINT = "edge_point"
    """
    The point of a support's top outline nearest a thing.
    """

    DIRECTION = "direction"
    """
    The unit direction from a thing to the edge of its support.
    """

    GAP = "gap"
    """
    How far a thing's outermost point lies from the edge of its support.
    """

    STANDING_POSES = "standing_poses"
    """
    Where the robot could stand, each a pose on the floor of the world.
    """

    GRASP = "grasp"
    """
    The handle of the grasp a standing pose was tried with.
    """

    RESTING_SPOTS = "resting_spots"
    """
    The spots offered for putting a thing down.
    """

    DISTANCE_TO_WHAT_LOCATES_IT = "distance_to_what_locates_it"
    """
    How far a spot is from the things its thing is to lie by, in metres.
    """

    MISSING = "missing"
    """
    The facts of an individual that are not known.
    """

    NOTE = "note"
    """
    Why a quantity has no value.
    """


# %% what a tool takes
@dataclass(frozen=True, kw_only=True)
class HandleInput:
    """
    An input of a tool that names an individual by its handle, with what the tool needs
    of that individual to answer.
    """

    key: BeliefStateInputKey
    """
    The key the handle is given under.
    """

    accepted_kinds: tuple[type, ...] = (object,)
    """
    The kinds the individual may be of; every kind unless a tool narrows them.
    """

    needed_facts: tuple[WorldFact, ...] = ()
    """
    The facts of the individual the answer rests on.
    """


# %% the tools' common ground
@dataclass(kw_only=True)
class BeliefStateTool(Tool, ABC):
    """
    A tool answering from the belief state.

    Before it answers it checks every handle its call gives, and a call it cannot answer
    returns the error answering would raise, as data the model can correct.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it now, which the tool answers from.
    """

    @classproperty
    @abstractmethod
    def definition_file(cls) -> BeliefStateToolFile:
        """
        The file defining the tool.
        """

    @classproperty
    @abstractmethod
    def handle_inputs(cls) -> list[HandleInput]:
        """
        The inputs of the tool that name individuals by handle.
        """

    @classproperty
    def measured_input(cls) -> HandleInput | None:
        """
        The input naming the individual the tool measures, for a tool whose answer
        tells what trying that individual would meet; none unless a tool says
        otherwise.
        """
        return None

    @abstractmethod
    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        """
        :param arguments: The input of a call whose every handle names an individual
            the tool can answer about.
        :return: What the tool answers.
        """

    @cached_property
    def definition(self) -> ToolDefinition:
        return ToolDefinition.from_file(path=self.definition_file)

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        for handle_input in self.handle_inputs:
            error = self._handle_error(
                handle_input=handle_input, handle=arguments[handle_input.key]
            )
            if error is not None:
                return ToolOutcome.from_exception(error=error)
        return self.answer_checked_call(arguments=arguments)

    def _handle_error(
        self, *, handle_input: HandleInput, handle: str
    ) -> LLMReasonerError | None:
        """
        :param handle_input: The input the handle was given for.
        :param handle: The handle given.
        :return: Why the tool cannot answer about what the handle names, or ``None``
            when it can.
        """
        naming_error = self.belief_state.handles.naming_error(handle=handle)
        if naming_error is not None:
            return naming_error
        individual = self.belief_state.handles.individual_of(handle=handle)
        if not isinstance(individual, handle_input.accepted_kinds):
            return HandleNamesOtherKind(
                handle=handle,
                kind_name=type(individual).__name__,
                accepted_kind_names=[
                    kind.__name__ for kind in handle_input.accepted_kinds
                ],
            )
        unknown_facts = self.belief_state.facts.unknown_facts(
            handle=handle, facts=handle_input.needed_facts
        )
        if unknown_facts:
            return FactNotKnown(handle=handle, fact=unknown_facts[0])
        return None

    def _named(self, *, individuals: Iterable[Any]) -> list[dict[str, str]]:
        """
        :param individuals: Individuals of the world.
        :return: Each individual as a tool names it: its handle, with its own kind and
            the name the world gives it.
        """
        return [
            {
                BeliefStateResultKey.HANDLE: self.belief_state.handles.handle_of(
                    individual=individual
                ),
                BeliefStateResultKey.KIND: type(individual).__name__,
                BeliefStateResultKey.NAME: str(individual.name),
            }
            for individual in individuals
        ]


# %% individuals
@dataclass(kw_only=True)
class ListKinds(BeliefStateTool):
    """
    Answers the kinds of individual the world holds, each with how many are of it.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_KINDS

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return []

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        by_kind_name = self.belief_state.source.individuals_by_kind_name()
        return ToolOutcome(
            content={
                BeliefStateResultKey.KINDS: [
                    {
                        BeliefStateResultKey.KIND: kind_name,
                        BeliefStateResultKey.INDIVIDUAL_COUNT: len(individuals),
                    }
                    for kind_name, individuals in by_kind_name.items()
                ]
            }
        )


@dataclass(kw_only=True)
class ListIndividuals(BeliefStateTool):
    """
    Answers the individuals of a kind, giving each a handle.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_INDIVIDUALS

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return []

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        by_kind_name = self.belief_state.source.individuals_by_kind_name()
        kind_name = arguments[BeliefStateInputKey.KIND]
        if kind_name not in by_kind_name:
            return ToolOutcome.from_exception(error=UnknownKind(kind_name=kind_name))
        return ToolOutcome(
            content={
                BeliefStateResultKey.INDIVIDUALS: self._named(
                    individuals=by_kind_name[kind_name]
                )
            }
        )


@dataclass(kw_only=True)
class DescribeIndividual(BeliefStateTool):
    """
    Answers every physical fact known of one individual, graded, and names the facts
    that are not known.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DESCRIBE_INDIVIDUAL

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [HandleInput(key=BeliefStateInputKey.HANDLE)]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        handle = arguments[BeliefStateInputKey.HANDLE]
        described = self.belief_state.facts.describe(handle=handle)
        (named,) = self._named(
            individuals=[self.belief_state.handles.individual_of(handle=handle)]
        )
        graded_facts: dict[BeliefStateResultKey, GradedValue | None] = {
            BeliefStateResultKey.POSE: described.pose,
            BeliefStateResultKey.EXTENT: described.extent,
            BeliefStateResultKey.MASS: described.mass,
            BeliefStateResultKey.MATERIAL: described.material,
            BeliefStateResultKey.FILL_SHARE: described.fill_share,
            BeliefStateResultKey.HELD_AT: described.held_at,
        }
        return ToolOutcome(
            content={
                **named,
                BeliefStateResultKey.SHAPE_DIGEST: described.shape_digest,
                **{
                    key: fact.to_statement()
                    for key, fact in graded_facts.items()
                    if fact is not None
                },
                BeliefStateResultKey.MISSING: list(described.missing),
            }
        )


# %% relations
@dataclass(kw_only=True)
class RelationTool(BeliefStateTool, ABC):
    """
    A tool answering which individuals stand in one relation to the individual its call
    names.
    """

    @abstractmethod
    def related_individuals(self, *, individual: Any) -> list[Any]:
        """
        :param individual: The individual the call names.
        :return: The individuals standing in the tool's relation to it.
        """

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        individual = self.belief_state.handles.individual_of(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )
        return ToolOutcome(
            content={
                BeliefStateResultKey.INDIVIDUALS: self._named(
                    individuals=self.related_individuals(individual=individual)
                )
            }
        )


@dataclass(kw_only=True)
class BodyRelationTool(RelationTool, ABC):
    """
    A tool answering a relation of bodies. Its call names a body, or a thing, which is
    asked about as the body it stands on.
    """

    @abstractmethod
    def individuals_related_to_body(self, *, body: Body) -> list[Any]:
        """
        :param body: The body the call names, or the one the thing it names stands on.
        :return: The individuals standing in the tool's relation to the body.
        """

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE, accepted_kinds=(Body, HasRootBody)
            )
        ]

    def related_individuals(self, *, individual: Any) -> list[Any]:
        return self.individuals_related_to_body(
            body=BodyFacts.root_body(individual=individual)
        )


@dataclass(kw_only=True)
class ListSupportingBodies(BodyRelationTool):
    """
    Answers the bodies a body rests on.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_SUPPORTING_BODIES

    def individuals_related_to_body(self, *, body: Body) -> list[Any]:
        return self.belief_state.relations.supporting_bodies(body=body)


@dataclass(kw_only=True)
class ListThingsRestingOn(BodyRelationTool):
    """
    Answers the things resting on a body.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_THINGS_RESTING_ON

    def individuals_related_to_body(self, *, body: Body) -> list[Any]:
        return self.belief_state.relations.things_resting_on(support=body)


@dataclass(kw_only=True)
class ListEnclosingBodies(BodyRelationTool):
    """
    Answers the other bodies a body lies inside.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_ENCLOSING_BODIES

    def individuals_related_to_body(self, *, body: Body) -> list[Any]:
        return self.belief_state.relations.enclosing_bodies(body=body)


@dataclass(kw_only=True)
class ListContainedThings(BodyRelationTool):
    """
    Answers the things lying inside a body.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_CONTAINED_THINGS

    def individuals_related_to_body(self, *, body: Body) -> list[Any]:
        return self.belief_state.relations.contained_things(container=body)


@dataclass(kw_only=True)
class ListThingsHeldByRobot(RelationTool):
    """
    Answers the graspable things a robot holds in one of its grippers.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(AbstractRobot,))
        ]

    def related_individuals(self, *, individual: Any) -> list[Any]:
        return self.belief_state.relations.things_held_by_robot(robot=individual)


@dataclass(kw_only=True)
class ListThingsHeldByGripper(RelationTool):
    """
    Answers the graspable things one gripper holds.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_THINGS_HELD_BY_GRIPPER

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(EndEffector,))
        ]

    def related_individuals(self, *, individual: Any) -> list[Any]:
        return self.belief_state.relations.things_held_by_gripper(gripper=individual)


@dataclass(kw_only=True)
class ListPourDestinations(RelationTool):
    """
    Answers the containers a thing can be poured into.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_POUR_DESTINATIONS

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(HasRootBody,))
        ]

    def related_individuals(self, *, individual: Any) -> list[Any]:
        return self.belief_state.composites.pour_destinations(source=individual)


# %% grasps
@dataclass(kw_only=True)
class GraspTool(BeliefStateTool, ABC):
    """
    A tool that tells grasps kept by the belief state.
    """

    def _told_grasp(self, *, candidate: GraspCandidate) -> dict[str, Any]:
        """
        :param candidate: A grasp kept by the belief state.
        :return: The grasp as a model is told it, graded as it came to be; the
            parameters it was placed by, those of them outside the ranges of the
            thing's strategy, and what pick-ups tried by it did are told only where
            there are any.
        """
        grasps = self.belief_state.grasps
        origin = grasps.grasp_origin(grasp=candidate)
        told = {
            BeliefStateResultKey.HANDLE: self.belief_state.handles.handle_of(
                individual=candidate
            ),
            BeliefStateResultKey.GRASPABLE: self.belief_state.handles.handle_of(
                individual=candidate.graspable
            ),
            BeliefStateResultKey.GRASP_POSE: GradedValue(
                value=self.belief_state.statement_form.state_value(
                    value=candidate.grasp_pose
                ),
                grade=origin.grade,
                setup=ValueSetup(method=origin.method),
            ).to_statement(),
        }
        parameter_values = grasps.parameter_values(grasp=candidate)
        if parameter_values:
            told[BeliefStateResultKey.PARAMETERS] = parameter_values
        outside_ranges = grasps.parameters_outside_ranges(grasp=candidate)
        if outside_ranges:
            told[BeliefStateResultKey.PARAMETERS_OUTSIDE_RANGES] = outside_ranges
        outcomes = grasps.outcomes_tried(grasp=candidate)
        if outcomes:
            told[BeliefStateResultKey.OUTCOMES_TRIED] = GradedValue(
                value=[
                    grasps.told_outcome(grasp=candidate, outcome=outcome)
                    for outcome in outcomes
                ],
                grade=EvidenceGrade.MEASURED,
                setup=ValueSetup(method=GraspOutcomeMethod.PICK_UP_TRIED_IN_SIMULATION),
            ).to_statement()
        return told


@dataclass(kw_only=True)
class ListGraspCandidates(GraspTool):
    """
    Answers the grasps a graspable thing offers, each pose in the frame of the root body
    of what it takes hold of, graded and told as the way its grasps are taken says.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_GRASP_CANDIDATES

    @classproperty
    def default_grasp_method(cls) -> GraspMethod:
        """
        How the grasps an object's kind offers by default are taken.
        """
        return GraspMethod.OFFERED_BY_THE_KIND

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(IsGraspable,))
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        graspable = self.belief_state.handles.individual_of(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )
        return ToolOutcome(
            content={
                BeliefStateResultKey.GRASPS: [
                    self._told_grasp(candidate=candidate)
                    for candidate in self.belief_state.grasps.grasps_of(
                        graspable=graspable
                    )
                ]
            }
        )


@dataclass(kw_only=True)
class ProposeGrasp(GraspTool):
    """
    Places a grasp on a graspable thing from the parameter values a model states and
    answers it as the grasps of a thing are listed, graded *Generated*: a hypothesis.
    Proposed like a grasp already placed, it keeps the values not stated anew.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.PROPOSE_GRASP

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE,
                accepted_kinds=(IsGraspable, PlacedGraspCandidate),
            )
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        named = self.belief_state.handles.individual_of(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )
        stated = {
            GraspParameter(parameter): value
            for parameter, value in arguments[BeliefStateInputKey.PARAMETERS].items()
        }
        grasps = self.belief_state.grasps
        graspable, parameter_values = named, stated
        if isinstance(named, PlacedGraspCandidate):
            graspable = grasps.graspable_offering(grasp=named)
            parameter_values = {**grasps.parameter_values(grasp=named), **stated}
        proposals = self.belief_state.proposals
        problem = proposals.proposal_problem(
            graspable=graspable, parameter_values=parameter_values
        )
        if problem is not None:
            return ToolOutcome.from_exception(error=problem)
        return ToolOutcome(
            content=self._told_grasp(
                candidate=proposals.propose_grasp(
                    graspable=graspable, parameter_values=parameter_values
                )
            )
        )


@dataclass(kw_only=True)
class DescribeGraspStrategy(BeliefStateTool):
    """
    Answers where a graspable thing may be grasped: the strategy its grasps are taken
    by, the kind of grasp that strategy allows, and the range of each parameter of such
    a grasp on the thing, graded *Conventional*.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DESCRIBE_GRASP_STRATEGY

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(IsGraspable,))
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        graspable = self.belief_state.handles.individual_of(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )
        applied = self.belief_state.grasps.applied_strategy(graspable=graspable)
        return ToolOutcome(
            content={
                BeliefStateResultKey.GRASPABLE: self.belief_state.handles.handle_of(
                    individual=applied.grasped_part
                ),
                BeliefStateResultKey.GRASP_STRATEGY: type(applied.strategy).__name__,
                BeliefStateResultKey.GRASP_KIND: applied.grasp_kind.grasp_type.__name__,
                BeliefStateResultKey.PARAMETER_RANGES: GradedValue(
                    value={
                        parameter: asdict(bounds)
                        for parameter, bounds in applied.parameter_ranges.items()
                    },
                    grade=EvidenceGrade.CONVENTIONAL,
                    setup=ValueSetup(method=GraspStrategyMethod.RANGES_ON_THE_SHAPE),
                ).to_statement(),
            }
        )


@dataclass(kw_only=True)
class MeasureGrasp(BeliefStateTool):
    """
    Answers what a grasp meets where it takes hold, measured on the collision shapes of
    the believed world, and the measures of an arm's gripper it has to fit, both graded
    *Derived*.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.MEASURE_GRASP

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE, accepted_kinds=(GraspCandidate,)
            ),
            HandleInput(key=BeliefStateInputKey.ARM_HANDLE, accepted_kinds=(Arm,)),
        ]

    @classproperty
    def measured_input(cls) -> HandleInput | None:
        """
        The grasp, which the gripper of the arm given beside it is measured against.
        """
        (grasp_input, _) = cls.handle_inputs
        return grasp_input

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        handles = self.belief_state.handles
        grasp_handle = arguments[BeliefStateInputKey.HANDLE]
        arm_handle = arguments[BeliefStateInputKey.ARM_HANDLE]
        gripper = handles.individual_of(handle=arm_handle).end_effector
        if not isinstance(gripper, HasTwoFingers):
            return ToolOutcome.from_exception(
                error=GripperWithoutTwoFingers(arm_handle=arm_handle)
            )
        grasp_geometry = self.belief_state.grasp_geometry
        measures = grasp_geometry.measure_grasp(
            grasp=handles.individual_of(handle=grasp_handle)
        )
        fingertips = FingertipShape.from_gripper(gripper=gripper)
        return ToolOutcome(
            content={
                BeliefStateResultKey.GRASP: grasp_handle,
                BeliefStateResultKey.GRASP_MEASURES: GradedValue(
                    value={
                        BeliefStateResultKey.MATERIAL_BETWEEN_FINGERS: (
                            measures.material_between_fingers
                        ),
                        BeliefStateResultKey.MATERIAL_SEARCHED: (
                            grasp_geometry.material_searched
                        ),
                        BeliefStateResultKey.ROOM_SEARCHED: (
                            grasp_geometry.room_searched
                        ),
                        BeliefStateResultKey.FINGER_SURFACES: [
                            self._told_finger_surface(surface=surface)
                            for surface in measures.finger_surfaces
                        ],
                    },
                    grade=EvidenceGrade.DERIVED,
                    setup=ValueSetup(method=GraspMeasureMethod.ON_THE_COLLISION_SHAPES),
                ).to_statement(),
                BeliefStateResultKey.GRIPPER_MEASURES: GradedValue(
                    value={
                        BeliefStateResultKey.OPENING: gripper.separation_when_open,
                        BeliefStateResultKey.FINGERTIP_THICKNESS: (
                            fingertips.thickness_beyond_meeting_point
                        ),
                        BeliefStateResultKey.FINGERTIP_END_THICKNESS: (
                            fingertips.thickness_near_end
                        ),
                        BeliefStateResultKey.FINGERTIP_END_DEPTH: fingertips.end_depth,
                        BeliefStateResultKey.FINGERTIP_REACH: (
                            fingertips.reach_beyond_meeting_point
                        ),
                    },
                    grade=EvidenceGrade.DERIVED,
                    setup=ValueSetup(method=GraspMeasureMethod.ON_THE_FINGERTIPS),
                ).to_statement(),
            }
        )

    def _told_finger_surface(self, *, surface: FingerSurface) -> dict[str, Any]:
        """
        :param surface: The surface a finger of a grasp meets.
        :return: The surface as a model is told it, the body behind it by its handle.
        """
        return {
            BeliefStateResultKey.SIDE: surface.side,
            BeliefStateResultKey.ELEVATION: surface.elevation,
            BeliefStateResultKey.DISTANCE_FROM_GRASP_POINT: (
                surface.distance_from_grasp_point
            ),
            BeliefStateResultKey.ANGLE_OFF_SQUARE: surface.angle_off_square,
            BeliefStateResultKey.ROOM_BEHIND: surface.room_behind,
            BeliefStateResultKey.BODY_BEHIND: (
                None
                if surface.body_behind is None
                else self.belief_state.handles.handle_of(individual=surface.body_behind)
            ),
        }


# %% standing poses
@dataclass(kw_only=True)
class ListStandingPoses(BeliefStateTool):
    """
    Answers where the robot could stand to pick a graspable thing up with an arm, or
    to put the thing that arm holds down at a place, each pose tried on a copy of the
    world; for anything else, poses sampled and not tried. Every pose is on the floor
    of the world and graded *Derived*.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_STANDING_POSES

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE, accepted_kinds=(HasRootBody, Pose)
            ),
            HandleInput(key=BeliefStateInputKey.ARM_HANDLE, accepted_kinds=(Arm,)),
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        handles = self.belief_state.handles
        reached = handles.individual_of(handle=arguments[BeliefStateInputKey.HANDLE])
        arm = handles.individual_of(handle=arguments[BeliefStateInputKey.ARM_HANDLE])
        standing = self.belief_state.standing
        held = self.belief_state.relations.things_held_by_gripper(
            gripper=arm.end_effector
        )
        if isinstance(reached, IsGraspable):
            entries = [
                {
                    **self._pose_entry(
                        pose=each.pose,
                        method=StandingPoseMethod.TRIED_PICKING_THE_THING_UP,
                    ),
                    BeliefStateResultKey.GRASP: handles.handle_of(
                        individual=each.grasp
                    ),
                }
                for each in standing.picking_up(graspable=reached, arm=arm)
            ]
        elif isinstance(reached, Pose) and held:
            entries = [
                self._pose_entry(
                    pose=pose,
                    method=StandingPoseMethod.TRIED_PUTTING_THE_HELD_THING_DOWN,
                )
                for pose in standing.putting_down(
                    graspable=held[0], arm=arm, goal_pose=reached
                )
            ]
        else:
            entries = [
                self._pose_entry(
                    pose=pose, method=StandingPoseMethod.SAMPLED_AT_THE_REACH_OF_THE_ARM
                )
                for pose in standing.sampled(
                    target_pose=reached
                    if isinstance(reached, Pose)
                    else Pose(reference_frame=reached.root),
                    arm=arm,
                    pose_count=standing.poses_offered,
                )
            ]
        return ToolOutcome(content={BeliefStateResultKey.STANDING_POSES: entries})

    def _pose_entry(
        self, *, pose: Pose2D, method: StandingPoseMethod
    ) -> dict[str, Any]:
        """
        :return: The pose as the tool lists it: stated as the belief state states
            poses, graded *Derived*, with how it was taken.
        """
        return {
            BeliefStateResultKey.POSE: GradedValue(
                value=self.belief_state.statement_form.state_value(value=pose),
                grade=EvidenceGrade.DERIVED,
                setup=ValueSetup(method=method),
            ).to_statement()
        }


# %% resting spots
@dataclass(kw_only=True)
class ListRestingSpots(BeliefStateTool):
    """
    Answers the spots offered for putting a thing down, each with a handle of its own,
    its pose in the world graded *Derived*, the nearest to what the thing is to lie by
    first.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.LIST_RESTING_SPOTS

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(HasRootBody,))
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        thing = self.belief_state.handles.individual_of(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )
        return ToolOutcome(
            content={
                BeliefStateResultKey.RESTING_SPOTS: [
                    {
                        BeliefStateResultKey.HANDLE: self.belief_state.handles.handle_of(
                            individual=spot.pose
                        ),
                        BeliefStateResultKey.POSE: GradedValue(
                            value=self.belief_state.statement_form.state_value(
                                value=spot.pose
                            ),
                            grade=EvidenceGrade.DERIVED,
                            setup=ValueSetup(
                                method=RestingSpotMethod.TRIED_ON_A_GRID_OVER_THE_SUPPORT
                            ),
                        ).to_statement(),
                        BeliefStateResultKey.DISTANCE_TO_WHAT_LOCATES_IT: (
                            spot.distance_to_what_locates_it
                        ),
                    }
                    for spot in self.belief_state.spots.spots_offered(thing=thing)
                ]
            }
        )


# %% derived quantities
@dataclass(kw_only=True)
class DerivedQuantityTool(BeliefStateTool, ABC):
    """
    A tool answering one quantity derived from the facts of the individuals its call
    names, graded with its unit and how it was obtained.
    """

    @abstractmethod
    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        """
        :param arguments: The input of a call whose handles name individuals with every
            fact the quantity rests on.
        :return: The quantity.
        """

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        return ToolOutcome(
            content=self.derived_quantity(arguments=arguments).to_statement()
        )


@dataclass(kw_only=True)
class DeriveContainerCapacity(DerivedQuantityTool):
    """
    Answers the volume a container holds upright below its lowest lip.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_CONTAINER_CAPACITY

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, needed_facts=(WorldFact.SHAPE,))
        ]

    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        return self.belief_state.derived.container_capacity(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )


@dataclass(kw_only=True)
class DeriveFillVolume(DerivedQuantityTool):
    """
    Answers how much a container holds now.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_FILL_VOLUME

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE,
                needed_facts=(WorldFact.SHAPE, WorldFact.CONTENTS),
            )
        ]

    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        return self.belief_state.derived.fill_volume(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )


@dataclass(kw_only=True)
class DeriveContainerHeight(DerivedQuantityTool):
    """
    Answers how far a container's mesh reaches along its up axis.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_CONTAINER_HEIGHT

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, needed_facts=(WorldFact.SHAPE,))
        ]

    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        return self.belief_state.derived.container_height(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )


@dataclass(kw_only=True)
class DeriveMouthHeightAboveHand(DerivedQuantityTool):
    """
    Answers how far a held container's mouth lies above the hand holding it.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_MOUTH_HEIGHT_ABOVE_HAND

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE,
                needed_facts=(WorldFact.SHAPE, WorldFact.POSE, WorldFact.HELD_AT),
            )
        ]

    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        return self.belief_state.derived.mouth_height_above_hand(
            handle=arguments[BeliefStateInputKey.HANDLE]
        )


@dataclass(kw_only=True)
class DeriveReachDistance(DerivedQuantityTool):
    """
    Answers how far the centre of a container's opening is from an agent on the floor.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_REACH_DISTANCE

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE,
                needed_facts=(WorldFact.SHAPE, WorldFact.POSE),
            ),
            HandleInput(
                key=BeliefStateInputKey.AGENT_HANDLE, needed_facts=(WorldFact.POSE,)
            ),
        ]

    def derived_quantity(self, *, arguments: Mapping[str, Any]) -> GradedValue[float]:
        return self.belief_state.derived.reach_distance(
            handle=arguments[BeliefStateInputKey.HANDLE],
            agent_handle=arguments[BeliefStateInputKey.AGENT_HANDLE],
        )


@dataclass(kw_only=True)
class DeriveFlowOnsetTilt(BeliefStateTool):
    """
    Answers the smallest tilt at which a container no longer keeps what the scene states
    it holds, or that it has none.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DERIVE_FLOW_ONSET_TILT

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(
                key=BeliefStateInputKey.HANDLE,
                needed_facts=(WorldFact.SHAPE, WorldFact.CONTENTS),
            )
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        onset = self.belief_state.derived.flow_onset_tilt(
            handle=arguments[BeliefStateInputKey.HANDLE],
            gravity_azimuth=arguments[BeliefStateInputKey.GRAVITY_AZIMUTH],
        )
        if onset is not None:
            return ToolOutcome(content=onset.to_statement())
        return ToolOutcome(
            content={
                GradedValueKey.VALUE: None,
                BeliefStateResultKey.NOTE: "the container holds nothing, or keeps "
                "what it holds at every tilt",
            }
        )


# %% the catalogue
# %% the edge of a support
class SupportEdgeMethod(StrEnum):
    """
    How the edge of a support is found, in the words a model is told.
    """

    ON_THE_COLLISION_SHAPES = (
        "found on the collision shapes: the support is what the thing rests on, its top "
        "the part within a few millimetres of its highest point, and the edge the point "
        "of that top's outline, seen from above, nearest the thing's origin"
    )
    """
    Found on the collision shapes of the thing and of its support.
    """


@dataclass(kw_only=True)
class DescribeSupportEdge(BeliefStateTool):
    """
    Answers what a thing rests on and where the edge of that support's top nearest the
    thing lies, graded *Derived*.
    """

    @classproperty
    def definition_file(cls) -> BeliefStateToolFile:
        return BeliefStateToolFile.DESCRIBE_SUPPORT_EDGE

    @classproperty
    def handle_inputs(cls) -> list[HandleInput]:
        return [
            HandleInput(key=BeliefStateInputKey.HANDLE, accepted_kinds=(HasRootBody,))
        ]

    def answer_checked_call(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        handles = self.belief_state.handles
        thing_handle = arguments[BeliefStateInputKey.HANDLE]
        body = handles.individual_of(handle=thing_handle).root
        finder = SupportEdgeFinder(world=self.belief_state.world)
        if finder.support(body=body) is None:
            return ToolOutcome.from_exception(
                error=NothingSupportsTheBody(body_name=body.name.name)
            )
        edge = finder.edge_nearest(body=body)
        return ToolOutcome(
            content={
                BeliefStateResultKey.THING: thing_handle,
                BeliefStateResultKey.SUPPORT_EDGE: GradedValue(
                    value={
                        BeliefStateResultKey.SUPPORT: handles.handle_of(
                            individual=edge.support
                        ),
                        BeliefStateResultKey.TOP_HEIGHT: edge.top_height,
                        BeliefStateResultKey.EDGE_POINT: {
                            PoseKey.X: float(edge.edge_point[0]),
                            PoseKey.Y: float(edge.edge_point[1]),
                        },
                        BeliefStateResultKey.DIRECTION: {
                            PoseKey.X: float(edge.direction[0]),
                            PoseKey.Y: float(edge.direction[1]),
                        },
                        BeliefStateResultKey.GAP: edge.gap,
                    },
                    grade=EvidenceGrade.DERIVED,
                    setup=ValueSetup(method=SupportEdgeMethod.ON_THE_COLLISION_SHAPES),
                ).to_statement(),
            }
        )


@dataclass(kw_only=True)
class BeliefStateToolCatalogue:
    """
    Every tool the belief state is asked by, over one belief state.
    """

    belief_state: BeliefState
    """
    The belief state the tools answer from.
    """

    def tools(self) -> list[BeliefStateTool]:
        """
        :return: One tool per capability of the belief state, in the order of the files
            defining them.
        """
        tool_classes: list[type[BeliefStateTool]] = [
            ListKinds,
            ListIndividuals,
            DescribeIndividual,
            ListSupportingBodies,
            ListThingsRestingOn,
            ListEnclosingBodies,
            ListContainedThings,
            ListThingsHeldByRobot,
            ListThingsHeldByGripper,
            ListPourDestinations,
            ListGraspCandidates,
            DescribeGraspStrategy,
            ProposeGrasp,
            MeasureGrasp,
            DescribeSupportEdge,
            ListStandingPoses,
            ListRestingSpots,
            DeriveContainerCapacity,
            DeriveFillVolume,
            DeriveContainerHeight,
            DeriveMouthHeightAboveHand,
            DeriveReachDistance,
            DeriveFlowOnsetTilt,
        ]
        return [
            tool_class(belief_state=self.belief_state) for tool_class in tool_classes
        ]
