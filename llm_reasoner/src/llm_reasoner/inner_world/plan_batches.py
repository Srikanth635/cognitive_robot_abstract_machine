"""
Trying several plans side by side: each in a hypothetical world of its own, in worker
processes forked from this one, as many as fit into the free memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from coraplex.robot_plans.actions.base import Action
from krrood_compute_resources.memory import DeviceMemory, HostMemory
from krrood_compute_resources.workers import WorkerPool
from semantic_digital_twin.robots.robot_parts import AbstractRobot

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedPlan
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies


# %% a worker
@dataclass(frozen=True, kw_only=True)
class PlanWorker:
    """
    A worker process trying a share of the plans of a batch.
    """

    process: BaseProcess
    """
    The process, forked from this one.
    """

    results: Connection
    """
    The end of the pipe the process sends how its plans went through.
    """

    plan_indices: range
    """
    The positions in the batch of the plans the process tries.
    """


# %% the batch
@dataclass(kw_only=True)
class PlanBatch:
    """
    Tries plans of a robot side by side, each in a hypothetical world of the mirror of
    its own, with the trials' settings of :class:`ActionTrial`.
    """

    mirror: PhysicsMirror
    """
    The mirror the hypothetical worlds are taken from.
    """

    robot: AbstractRobot
    """
    The robot performing the plans, of the believed world.
    """

    watched: WatchedBodies
    """
    What is watched while the plans are tried, of the believed world.
    """

    self_collisions_avoided: bool = False
    """
    Whether the robot also keeps its own bodies clear of each other, and of what it
    holds, while the plans are tried.
    """

    max_workers: int = 4
    """
    How many worker processes try plans at once at most.
    """

    memory: DeviceMemory = field(default_factory=HostMemory)
    """
    The memory the workers share.
    """

    def try_plans(self, *, plans: list[list[Action]]) -> list[TriedPlan]:
        """
        :param plans: The plans, each the actions it tries one after the other, of the
            believed world.
        :return: How each plan went, in the order of the plans.
        :raises NotEnoughMemoryForWorkers: If not even one worker fits into
            :attr:`memory`.
        """
        if not plans:
            return []
        number_of_workers = self.count_workers(number_of_plans=len(plans))
        if number_of_workers == 1:
            return [self.try_plan(actions=plan) for plan in plans]
        self.mirror.build_copy()
        workers = [
            self._start_worker(
                plans=plans,
                plan_indices=range(worker, len(plans), number_of_workers),
            )
            for worker in range(number_of_workers)
        ]
        tried_by_index = {
            index: tried
            for worker in workers
            for index, tried in zip(worker.plan_indices, worker.results.recv())
        }
        for worker in workers:
            worker.process.join()
        return [tried_by_index[index] for index in range(len(plans))]

    def count_workers(self, *, number_of_plans: int) -> int:
        """
        :return: How many workers try that many plans: one per plan, at most
            :attr:`max_workers`, and no more than fit into :attr:`memory` with each
            taking up as much as this process does now.
        :raises NotEnoughMemoryForWorkers: If not even one worker fits.
        """
        return WorkerPool(
            number_of_workers=min(number_of_plans, self.max_workers),
            memory_per_worker=HostMemory().in_use_bytes(),
            memory=self.memory,
        ).workers_that_fit()

    def try_plan(self, *, actions: list[Action]) -> TriedPlan:
        """
        :param actions: The actions of the plan, of the believed world.
        :return: How the plan went in a hypothetical world of its own.
        """
        with self.mirror.hypothetical_world() as hypothetical:
            return ActionTrial(
                hypothetical=hypothetical,
                robot=self.robot,
                watched=self.watched,
                self_collisions_avoided=self.self_collisions_avoided,
            ).try_plan(actions=actions)

    def _start_worker(
        self, *, plans: list[list[Action]], plan_indices: range
    ) -> PlanWorker:
        """
        :return: A worker process, started, trying the plans at the positions given.
        """
        context = get_context("fork")
        receiving, sending = context.Pipe(duplex=False)
        process = context.Process(
            target=self._send_tried_plans,
            kwargs={
                "plans": [plans[index] for index in plan_indices],
                "connection": sending,
            },
        )
        process.start()
        sending.close()
        return PlanWorker(process=process, results=receiving, plan_indices=plan_indices)

    def _send_tried_plans(
        self, *, plans: list[list[Action]], connection: Connection
    ) -> None:
        """
        Tries the plans one after the other and sends how they went through the
        connection.
        """
        connection.send([self.try_plan(actions=plan) for plan in plans])
        connection.close()
