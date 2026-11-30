"""
Trying several plans side by side in MuJoCo: each in a hypothetical world of its own, in
worker processes forked from this one, as many as fit into the free memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from coraplex.robot_plans.actions.base import Action
from krrood_compute_resources.memory import DeviceMemory, HostMemory
from krrood_compute_resources.workers import WorkerPool

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.physics_settings import PhysicsSettings
from llm_reasoner.inner_world.trial_messages import PlansToTry
from llm_reasoner.inner_world.trial_simulation import TrialSimulation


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
class PlanBatch(TrialSimulation):
    """
    Tries plans side by side, each in a hypothetical world of the mirror of its own, in
    worker processes forked from this one for each batch.
    """

    mirror: PhysicsMirror
    """
    The mirror the hypothetical worlds are taken from.
    """

    max_workers: int = 4
    """
    How many worker processes try plans at once at most.
    """

    memory: DeviceMemory = field(default_factory=HostMemory)
    """
    The memory the workers share.
    """

    @property
    def physics_settings(self) -> PhysicsSettings:
        return self.mirror.physics_settings

    def try_plans(self, *, plans_to_try: PlansToTry) -> list[TriedPlan]:
        plans = plans_to_try.plans
        if not plans:
            return []
        number_of_workers = self.count_workers(number_of_plans=len(plans))
        if number_of_workers == 1:
            return [
                self.try_plan(plans_to_try=plans_to_try, actions=plan) for plan in plans
            ]
        self.mirror.build_copy()
        workers = [
            self._start_worker(
                plans_to_try=plans_to_try,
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

    def try_plan(self, *, plans_to_try: PlansToTry, actions: list[Action]) -> TriedPlan:
        """
        :param plans_to_try: The plans the plan is one of.
        :param actions: The actions of the plan, of the believed world.
        :return: How the plan went in a hypothetical world of its own.
        """
        with self.mirror.hypothetical_world() as hypothetical:
            return plans_to_try.try_plan(actions=actions, hypothetical=hypothetical)

    def _start_worker(
        self, *, plans_to_try: PlansToTry, plan_indices: range
    ) -> PlanWorker:
        """
        :return: A worker process, started, trying the plans at the positions given.
        """
        context = get_context("fork")
        receiving, sending = context.Pipe(duplex=False)
        process = context.Process(
            target=self._send_tried_plans,
            kwargs={
                "plans_to_try": plans_to_try,
                "plan_indices": plan_indices,
                "connection": sending,
            },
        )
        process.start()
        sending.close()
        return PlanWorker(process=process, results=receiving, plan_indices=plan_indices)

    def _send_tried_plans(
        self, *, plans_to_try: PlansToTry, plan_indices: range, connection: Connection
    ) -> None:
        """
        Tries the plans at the positions given one after the other and sends how they
        went through the connection.
        """
        connection.send(
            [
                self.try_plan(
                    plans_to_try=plans_to_try, actions=plans_to_try.plans[index]
                )
                for index in plan_indices
            ]
        )
        connection.close()
