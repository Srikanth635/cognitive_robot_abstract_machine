"""
What the reasoner and a worker process trying plans for it send each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing.connection import Connection

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from typing_extensions import Self

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedPlan
from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.monitors import WatchedBodies
from llm_reasoner.inner_world.physics_settings import PhysicsSettings
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.simulated_world import SimulatedWorld


# %% the plans
@dataclass(kw_only=True)
class PlansToTry:
    """
    Plans of a robot to try, each in a hypothetical world of its own, with the trials'
    settings of :class:`~llm_reasoner.inner_world.action_trials.ActionTrial`.
    """

    robot: AbstractRobot
    """
    The robot performing the plans, of the believed world.
    """

    watched: WatchedBodies
    """
    What is watched while the plans are tried, of the believed world.
    """

    self_collisions_avoided: bool
    """
    Whether the robot also keeps its own bodies clear of each other, and of what it
    holds, while the plans are tried.
    """

    plans: list[list[Action]]
    """
    The plans, each the actions it tries one after the other, of the believed world.
    """

    def try_plan(
        self, *, actions: list[Action], hypothetical: SimulatedWorld
    ) -> TriedPlan:
        """
        :param actions: One of :attr:`plans`.
        :param hypothetical: A hypothetical world of the believed world, at rest, that
            no plan was tried in yet.
        :return: How the plan went in it.
        """
        return ActionTrial(
            hypothetical=hypothetical,
            robot=self.robot,
            watched=self.watched,
            self_collisions_avoided=self.self_collisions_avoided,
        ).try_plan(actions=actions)


# %% the messages
@dataclass(frozen=True, kw_only=True)
class PlanTrialJob:
    """
    Plans a worker is to try in the believed world, sending back how they went as
    :class:`JobResults`.
    """

    believed_world: SerializedWorld
    """
    The believed world, which every hypothetical world of the job is rebuilt from.
    """

    physics_settings: PhysicsSettings
    """
    How the worker's simulator steps the hypothetical worlds.
    """

    plans_to_try: EntityReferencingPickle
    """
    The :class:`PlansToTry`, referring to the entities of the believed world.
    """


@dataclass(frozen=True, kw_only=True)
class WorkerReady:
    """
    Tells the reasoner a worker is loaded and waits for jobs.
    """

    in_use_bytes: int
    """
    How much host memory the worker takes once loaded, in bytes.
    """


@dataclass(frozen=True, kw_only=True)
class JobResults:
    """
    How the plans of a job went, as a worker sends them back.
    """

    tried_plans: EntityReferencingPickle
    """
    How each plan went, a list of
    :class:`~llm_reasoner.inner_world.action_trials.TriedPlan` in the order of the
    plans, referring to the entities of the believed world.
    """

    in_use_bytes: int
    """
    How much host memory the worker takes once the job is done, in bytes.
    """


@dataclass(frozen=True, kw_only=True)
class StopWorking:
    """
    Tells a worker to end once the jobs sent before are done.
    """


# %% the pipes
@dataclass(frozen=True, kw_only=True)
class WorkerPipes:
    """
    The ends of the pipes a worker process inherits, by their file descriptors.
    """

    requests_descriptor: int
    """
    The end the worker receives its jobs from.
    """

    results_descriptor: int
    """
    The end the worker sends how the plans went through.
    """

    @classmethod
    def from_command_line(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The arguments of the worker's command line, as
            :meth:`to_command_line` writes them.
        """
        requests_descriptor, results_descriptor = arguments
        return cls(
            requests_descriptor=int(requests_descriptor),
            results_descriptor=int(results_descriptor),
        )

    def to_command_line(self) -> list[str]:
        """
        :return: The arguments of the worker's command line that name the pipes.
        """
        return [str(self.requests_descriptor), str(self.results_descriptor)]

    def requests(self) -> Connection:
        """
        :return: The end the worker receives its jobs from, opened in the worker.
        """
        return Connection(self.requests_descriptor, writable=False)

    def results(self) -> Connection:
        """
        :return: The end the worker sends its results through, opened in the worker.
        """
        return Connection(self.results_descriptor, readable=False)
