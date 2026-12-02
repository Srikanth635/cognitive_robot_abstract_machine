"""
The belief state over a semantic digital twin world: the individuals the world holds,
the handles they are named by and the relations between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from semantic_digital_twin.world import World
from typing_extensions import Any

from llm_reasoner.belief_state.composite_queries import CompositeQueries
from llm_reasoner.belief_state.derived_quantities import DerivedQuantities
from llm_reasoner.belief_state.facts import BodyFacts
from llm_reasoner.belief_state.poses import PoseStatementForm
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

    source: WorldEntities = field(init=False)
    """
    The individuals of :attr:`world`.
    """

    relations: RelationQueries = field(init=False)
    """
    Answers what rests on, lies inside and is held by what in :attr:`world`.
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
