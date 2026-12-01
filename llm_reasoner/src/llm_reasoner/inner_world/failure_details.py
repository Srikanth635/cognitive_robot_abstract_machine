"""
Why an action failed in a hypothetical world, as data that refers to the world only by
ids, so it can be read against the believed world in another process.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from uuid import UUID

from coraplex.exceptions import MotionDidNotFinish
from coraplex.plans.failures import (
    EmptyUnderspecified,
    MotionExceededSimulationTimeLimit,
    MotionMadeNoProgress,
    MotionViolatedCollisionAvoidance,
    MotionWasInfeasible,
    PlanFailure,
)
from coraplex.robot_plans.actions.base import Action
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import recursive_subclasses, shortest_inheritance_path_length
from typing_extensions import Generic, Self, TypeVar

GenericPlanFailure = TypeVar("GenericPlanFailure", bound=PlanFailure)


# %% how a node ended
@dataclass(frozen=True, kw_only=True)
class NodeEnding:
    """
    The state a node of a plan was in when the plan stopped.
    """

    node_name: str
    """
    The unique name of the node in its plan.
    """

    life_cycle_state: LifeCycleValue
    """
    The state the node was in.
    """

    @classmethod
    def from_node(cls, *, node: StatechartNode) -> Self:
        """
        :param node: A node of a plan that stopped.
        """
        return cls(node_name=node.unique_name, life_cycle_state=node.life_cycle_state)


# %% causes of failures
@dataclass(kw_only=True)
class FailureCause(Generic[GenericPlanFailure], SubClassSafeGeneric, ABC):
    """
    What a failure of one kind says about why the action failed, beyond its message.
    """

    @classmethod
    def from_failure(cls, *, failure: PlanFailure) -> FailureCause | None:
        """
        :param failure: Why an action failed.
        :return: The cause the subclass bound to the closest kind of the failure reads
            from it; ``None`` if no subclass is bound to a kind of it.
        """
        explaining = [
            subclass
            for subclass in recursive_subclasses(FailureCause)
            if not inspect.isabstract(subclass)
            and isinstance(failure, subclass.explained_failure_type())
        ]
        if not explaining:
            return None
        closest = min(
            explaining,
            key=lambda subclass: shortest_inheritance_path_length(
                type(failure), subclass.explained_failure_type()
            ),
        )
        return closest.explaining(failure=failure)

    @classmethod
    def explained_failure_type(cls) -> type[PlanFailure]:
        """
        :return: The kind of failure this cause is read from.
        """
        return cls.get_type_of_generic_parameter(parameter=GenericPlanFailure)

    @classmethod
    @abstractmethod
    def explaining(cls, *, failure: GenericPlanFailure) -> Self:
        """
        :param failure: A failure of the kind this cause is read from.
        :return: The cause the failure states.
        """


@dataclass(kw_only=True)
class StalledTasks(FailureCause[MotionMadeNoProgress]):
    """
    The motion tasks that stopped approaching their goal.
    """

    task_names: list[str]
    """
    The unique names of the tasks.
    """

    @classmethod
    def explaining(cls, *, failure: MotionMadeNoProgress) -> Self:
        return cls(
            task_names=[task.unique_name for task in failure.no_progress.stalled_tasks]
        )


@dataclass(frozen=True, kw_only=True)
class TooCloseContact:
    """
    Two bodies that came closer to each other than collision avoidance allows.
    """

    body_a_id: UUID
    """
    The id of one body.
    """

    body_b_id: UUID
    """
    The id of the other body.
    """

    distance: float
    """
    How far apart the bodies were, in metres.
    """

    violated_distance: float
    """
    The distance, in metres, below which the bodies count as too close.
    """


@dataclass(kw_only=True)
class BodiesTooClose(FailureCause[MotionViolatedCollisionAvoidance]):
    """
    The bodies that came too close and the degrees of freedom that moved them.
    """

    contacts: list[TooCloseContact]
    """
    Each pair of bodies that came too close.
    """

    moving_degree_of_freedom_ids: list[UUID]
    """
    The ids of the degrees of freedom that move one of the bodies relative to the root
    of the world.
    """

    @classmethod
    def explaining(cls, *, failure: MotionViolatedCollisionAvoidance) -> Self:
        return cls(
            contacts=[
                TooCloseContact(
                    body_a_id=collision.closest_points.body_a.id,
                    body_b_id=collision.closest_points.body_b.id,
                    distance=collision.closest_points.distance,
                    violated_distance=collision.violated_distance,
                )
                for collision in failure.violation.violated_collisions
            ],
            moving_degree_of_freedom_ids=[
                degree_of_freedom.id
                for degree_of_freedom in failure.degrees_of_freedom_moving_colliding_bodies
            ],
        )


@dataclass(kw_only=True)
class InfeasibleMotion(FailureCause[MotionWasInfeasible]):
    """
    What the motion controller's solver reported when it found no motion satisfying
    every constraint.
    """

    solver_status: str
    """
    The solver's own status.
    """

    @classmethod
    def explaining(cls, *, failure: MotionWasInfeasible) -> Self:
        return cls(solver_status=failure.infeasibility.solver_status)


@dataclass(kw_only=True)
class SimulationTimeLimit(FailureCause[MotionExceededSimulationTimeLimit]):
    """
    The simulated time the plan was allowed and ran beyond.
    """

    time_limit: float
    """
    The time, in simulated seconds.
    """

    @classmethod
    def explaining(cls, *, failure: MotionExceededSimulationTimeLimit) -> Self:
        return cls(time_limit=failure.time_limit.total_seconds())


@dataclass(kw_only=True)
class CandidatesExhausted(FailureCause[EmptyUnderspecified]):
    """
    The underspecified step that ran out of actions to try.
    """

    node_name: str
    """
    The unique name of its node.
    """

    @classmethod
    def explaining(cls, *, failure: EmptyUnderspecified) -> Self:
        return cls(node_name=failure.node.unique_name)


@dataclass(kw_only=True)
class UnfinishedNodes(FailureCause[MotionDidNotFinish]):
    """
    The nodes of a plan that ended without succeeding.
    """

    endings: list[NodeEnding]
    """
    How each of them ended.
    """

    @classmethod
    def explaining(cls, *, failure: MotionDidNotFinish) -> Self:
        return cls(
            endings=[
                NodeEnding.from_node(node=node) for node in failure.unfinished_motions
            ]
        )


# %% the detail of a failure
@dataclass(frozen=True, kw_only=True)
class FailureDetail:
    """
    Why an action failed, and where its plan stood when it stopped.
    """

    failure_type: type[PlanFailure]
    """
    The kind of failure.
    """

    failure_message: str
    """
    What the failure says of itself.
    """

    unfinished_actions: list[NodeEnding]
    """
    The actions of the plan that had started but not succeeded when it stopped.
    """

    cause: FailureCause | None
    """
    What the failure says about its cause beyond its message; ``None`` for a kind of
    failure that says nothing more.
    """

    @classmethod
    def from_failure(cls, *, failure: PlanFailure, statechart: Statechart) -> Self:
        """
        :param failure: Why the plan of `statechart` failed.
        :param statechart: The statechart of the plan, as it stopped.
        """
        return cls(
            failure_type=type(failure),
            failure_message=str(failure),
            unfinished_actions=[
                NodeEnding.from_node(node=action)
                for action in statechart.get_nodes_by_type(node_type=Action)
                if action.life_cycle_state
                not in (LifeCycleValue.NOT_STARTED, LifeCycleValue.SUCCEEDED)
            ],
            cause=FailureCause.from_failure(failure=failure),
        )
