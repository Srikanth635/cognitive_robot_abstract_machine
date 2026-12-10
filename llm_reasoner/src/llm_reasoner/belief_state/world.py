"""
The belief state over a semantic digital twin world: the individuals the world holds,
the handles they are named by and the relations between them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property

from semantic_digital_twin.robots.robot_parts import AbstractRobot, AbstractRobotPart
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootKinematicStructureEntity,
    IsGraspable,
)
from semantic_digital_twin.world import World
from typing_extensions import Any

from llm_reasoner.belief_state.composite_queries import CompositeQueries
from llm_reasoner.belief_state.derived_quantities import DerivedQuantities
from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.grasp_measures import GraspGeometry
from llm_reasoner.belief_state.grasp_proposals import GraspProposals
from llm_reasoner.belief_state.grasps import OfferedGrasps
from llm_reasoner.belief_state.kinematic_trials import KinematicTrials
from llm_reasoner.belief_state.offered_spots import OfferedSpots
from llm_reasoner.belief_state.poses import PoseStatementForm
from llm_reasoner.belief_state.position_queries import PositionQueries
from llm_reasoner.belief_state.standing_poses import StandingPoses
from llm_reasoner.belief_state.relation_queries import RelationQueries
from llm_reasoner.world.facts import WorldFacts
from llm_reasoner.world.naming import HandleRegistry
from llm_reasoner.world.sources import WorldSource
from llm_reasoner.world.statements import SceneStatements


# %% individuals
@dataclass(frozen=True, kw_only=True)
class WorldEntities(WorldSource):
    """
    The individuals of one semantic digital twin world: its kinematic structure
    entities, connections, semantic annotations and degrees of freedom, and none of any
    other world living in the process.
    """

    world: World
    """
    The world whose individuals are given.
    """

    def individuals(self) -> list[Any]:
        return [
            *self.world.kinematic_structure_entities,
            *self.world.connections,
            *self.world.semantic_annotations,
            *self.world.degrees_of_freedom,
        ]

    def revision(self) -> str:
        model_version = self.world.get_world_model_manager().version
        return f"{model_version}.{self.world.state.version}"


# %% the belief state
@dataclass(kw_only=True)
class BeliefState:
    """
    A world as the robot believes it now.

    It reads the world and never changes it.
    """

    world: World
    """
    The world believed in, given from outside.
    """

    handles: HandleRegistry = field(default_factory=HandleRegistry)
    """
    Names the world's individuals by handles that stay the same across questions.
    """

    statements: SceneStatements = field(default_factory=SceneStatements)
    """
    What the scene states beyond what :attr:`world` holds, such as what a container
    holds.
    """

    grasps: OfferedGrasps = field(default_factory=OfferedGrasps, init=False)
    """
    The grasps the graspable things of :attr:`world` offer, kept so their handles stay
    the same.
    """

    spots: OfferedSpots = field(default_factory=OfferedSpots, init=False)
    """
    The spots offered for putting things of :attr:`world` down, kept so their handles
    stay the same.
    """

    source: WorldEntities = field(init=False)
    """
    The individuals of :attr:`world`.
    """

    relations: RelationQueries = field(init=False)
    """
    Answers what rests on, lies inside and is held by what in :attr:`world`.
    """

    positions: PositionQueries = field(init=False)
    """
    Answers where a thing of :attr:`world` lies relative to another as seen from a
    viewpoint.
    """

    grasp_geometry: GraspGeometry = field(init=False)
    """
    Measures what a grasp of a thing of :attr:`world` meets where it takes hold.
    """

    proposals: GraspProposals = field(init=False)
    """
    Places the grasps a model proposes for the things of :attr:`world` and keeps them
    with :attr:`grasps`.
    """

    standing: StandingPoses = field(init=False)
    """
    Offers where the robot of :attr:`world` could stand to pick a thing up or to put one
    down, tried on a copy of :attr:`world`.
    """

    composites: CompositeQueries = field(init=False)
    """
    Answers the recurring questions that join several relations of :attr:`world`.
    """

    facts: WorldFacts = field(init=False)
    """
    Gives the physical facts of the individuals of :attr:`world` and what the scene
    states of them, by handle.
    """

    derived: DerivedQuantities = field(init=False)
    """
    Gives the quantities derived from the facts of the things of :attr:`world`.
    """

    def __post_init__(self) -> None:
        """
        Reads the individuals from :attr:`world` and asks the relations about them.
        """
        self.source = WorldEntities(world=self.world)
        self.relations = RelationQueries(source=self.source)
        self.positions = PositionQueries(world=self.world)
        self.grasp_geometry = GraspGeometry(world=self.world)
        self.proposals = GraspProposals(
            offered=self.grasps, geometry=self.grasp_geometry
        )
        self.standing = StandingPoses(
            world=self.world,
            grasps=self.grasps,
            trials=KinematicTrials(world=self.world),
        )
        self.composites = CompositeQueries(relations=self.relations)
        self.facts = WorldFacts(
            handles=self.handles,
            physical=BodyFacts(world=self.world),
            statements=self.statements,
        )
        self.derived = DerivedQuantities(facts=self.facts)

    @cached_property
    def statement_form(self) -> PoseStatementForm:
        """
        How a model states the poses of the world.
        """
        return PoseStatementForm(handles=self.handles, world_frame=self.world.root)

    def referents(self) -> list[Any]:
        """
        :return: Everything a handle may name: the individuals of :attr:`world`, then
            the grasps its graspable things offer, as :attr:`grasps` keeps them.
        """
        individuals = self.source.individuals()
        return [
            *individuals,
            *(
                grasp
                for individual in individuals
                if isinstance(individual, IsGraspable)
                for grasp in self.grasps.grasps_of(graspable=individual)
            ),
        ]

    def things(self) -> list[HasRootKinematicStructureEntity]:
        """
        :return: The things the world holds: every annotated body or region that is no
            robot and no part of one, in the order the world lists them.
        """
        return [
            annotation
            for annotation in self.world.semantic_annotations
            if isinstance(annotation, HasRootKinematicStructureEntity)
            and not isinstance(annotation, (AbstractRobot, AbstractRobotPart))
        ]

    def kinds_of_things(self) -> dict[str, int]:
        """
        :return: How many things the world holds of each kind, by the kind's name; a
            thing is counted under its own kind, not under a more general one.
        """
        return dict(Counter(type(thing).__name__ for thing in self.things()))

    def handles_of(self, *, kind: type) -> list[str]:
        """
        :param kind: A kind of individual.
        :return: The handles of the world's individuals of the kind, in the order the
            world lists them.
        """
        return [
            self.handles.handle_of(individual=individual)
            for individual in self.source.individuals_of(kind=kind)
        ]
