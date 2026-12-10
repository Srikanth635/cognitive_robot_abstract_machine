"""
What the reasoner and the process of hypothetical worlds send each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from typing_extensions import TYPE_CHECKING, Self

from llm_reasoner.belief_state.grasp_outcomes import GraspOutcome
from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.failure_details import FailureDetail
from llm_reasoner.inner_world.liquid import LiquidFilling, LiquidFlow
from llm_reasoner.inner_world.run_observations import DetectedEvent, FreeObjectMove
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.trajectories import Trajectory

if TYPE_CHECKING:
    from llm_reasoner.inner_world.action_runs import ActionRun


# %% what the reasoner asks for
@dataclass(frozen=True, kw_only=True)
class SpawnHypotheticalWorld:
    """
    Asks the process for a hypothetical world of a mirror, in place of the one it holds.
    """

    scene_file: Path
    """
    The file of the mirror's scene.
    """

    world: SerializedWorld
    """
    The mirror's world, which the scene was written from.
    """

    filling: LiquidFilling | None
    """
    A container of the mirror's world to fill with a liquid first; ``None`` for none.
    """


@dataclass(frozen=True, kw_only=True)
class RobotAction:
    """
    An action and the robot that is to perform it.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    action: Action
    """
    The action.
    """


@dataclass(frozen=True, kw_only=True)
class RunAction:
    """
    Asks the process to run an action in the hypothetical world it holds.
    """

    robot_action: EntityReferencingPickle
    """
    The :class:`RobotAction`, referring to the entities of the mirror's world.
    """


@dataclass(frozen=True, kw_only=True)
class StopServing:
    """
    Tells the process to end.
    """


# %% what the process answers
@dataclass(frozen=True, kw_only=True)
class ProcessReady:
    """
    Tells the reasoner the process is loaded and takes requests.
    """


@dataclass(frozen=True, kw_only=True)
class HypotheticalWorldSpawned:
    """
    Tells the reasoner the hypothetical world asked for stands, at rest.
    """


@dataclass(frozen=True, kw_only=True)
class ActionRunReport:
    """
    How an action went in the hypothetical world of the process.
    """

    failure: FailureDetail | None
    """
    Why the action failed; ``None`` if it succeeded.
    """

    duration: float
    """
    How many simulated seconds the action took from its start to its end.
    """

    trajectory: Trajectory
    """
    Where every degree of freedom of the hypothetical world was while the action ran.
    """

    detected_events: list[DetectedEvent]
    """
    What happened to the objects lying free in the hypothetical world while the action
    ran, in the order it was detected.
    """

    liquid_flow: LiquidFlow | None
    """
    Where the liquid of the hypothetical world was while the action ran; ``None`` if it
    holds none.
    """

    grasp_outcome: GraspOutcome | None = None
    """
    What the action did to the thing it picked up with a gripper of two fingers;
    ``None`` if it picked nothing up so.
    """

    free_object_moves: list[FreeObjectMove] = field(default_factory=list)
    """
    Where each object lying free was as the action started and ended.
    """

    @classmethod
    def from_run(cls, *, run: ActionRun) -> Self:
        """
        :param run: How an action went.
        :return: The run as it is sent to the reasoner.
        """
        return cls(
            failure=run.failure_detail,
            duration=run.duration,
            trajectory=run.trajectory,
            detected_events=run.detected_events,
            liquid_flow=run.liquid_flow,
            grasp_outcome=run.grasp_outcome,
            free_object_moves=run.free_object_moves,
        )

    @property
    def succeeded(self) -> bool:
        """
        Whether the action succeeded.
        """
        return self.failure is None


# %% the pipes
@dataclass(frozen=True, kw_only=True)
class ProcessPipes:
    """
    The ends of the pipes the process inherits, by their file descriptors.
    """

    requests_descriptor: int
    """
    The end the process receives its requests from.
    """

    answers_descriptor: int
    """
    The end the process sends its answers through.
    """

    @classmethod
    def from_command_line(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The arguments of the process's command line, as
            :meth:`to_command_line` writes them.
        """
        requests_descriptor, answers_descriptor = arguments
        return cls(
            requests_descriptor=int(requests_descriptor),
            answers_descriptor=int(answers_descriptor),
        )

    def to_command_line(self) -> list[str]:
        """
        :return: The arguments of the process's command line that name the pipes.
        """
        return [str(self.requests_descriptor), str(self.answers_descriptor)]

    def requests(self) -> Connection:
        """
        :return: The end the process receives its requests from, opened in the process.
        """
        return Connection(self.requests_descriptor, writable=False)

    def answers(self) -> Connection:
        """
        :return: The end the process sends its answers through, opened in the process.
        """
        return Connection(self.answers_descriptor, readable=False)
