"""
Worker processes trying plans side by side, kept running from one batch of plans to the
next, as many as fit into the free memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from krrood_compute_resources.memory import DeviceMemory, HostMemory
from krrood_compute_resources.workers import WorkerPool
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.physics_settings import PhysicsSettings
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.trial_messages import PlansToTry, PlanTrialJob
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule
from llm_reasoner.inner_world.trial_workers import (
    TrialWorkerProcess,
    WorkerInterpreter,
)


# %% the memory the workers leave
@dataclass(kw_only=True)
class MemoryWithoutWorkers(DeviceMemory):
    """
    A memory as free as it would be if the running workers took none of it.
    """

    memory: DeviceMemory
    """
    The memory the workers take part of.
    """

    workers_in_use_bytes: int
    """
    How much of it the running workers take, in bytes.
    """

    def free_bytes(self) -> int:
        return self.memory.free_bytes() + self.workers_in_use_bytes


# %% the pool
@dataclass(kw_only=True)
class TrialWorkerPool:
    """
    Worker processes trying the plans of each batch side by side, one job of plans to
    each worker, kept running from one batch to the next.
    """

    interpreter: WorkerInterpreter
    """
    The interpreter the workers run under.
    """

    module: TrialWorkerModule
    """
    The module the workers run, which chooses their simulator.
    """

    physics_settings: PhysicsSettings
    """
    How the workers' simulator steps the hypothetical worlds.
    """

    max_workers: int = 4
    """
    How many workers run at once at most.
    """

    memory: DeviceMemory = field(default_factory=HostMemory)
    """
    The memory the workers share.
    """

    restart_growth_ratio: float = 1.5
    """
    How many times the memory it took once its first job was done a worker may take
    before it is stopped after a batch, to be started anew when needed; the pool counts
    each worker at that size when it decides how many fit.
    """

    workers: list[TrialWorkerProcess] = field(init=False, default_factory=list)
    """
    The workers running, ready for jobs.
    """

    def try_plans(
        self, *, believed_world: World, plans_to_try: PlansToTry
    ) -> list[TriedPlan]:
        """
        :param believed_world: The world the plans refer to.
        :param plans_to_try: The plans and the settings they are tried with.
        :return: How each plan went, in the order of the plans.
        :raises NotEnoughMemoryForWorkers: If not even one worker fits into
            :attr:`memory`.
        """
        plans = plans_to_try.plans
        if not plans:
            return []
        self._start_workers(wanted=min(len(plans), self.max_workers))
        workers = self.workers[: len(plans)]
        sent_world = SerializedWorld.from_world(world=believed_world)
        for worker_index, worker in enumerate(workers):
            share = replace(plans_to_try, plans=plans[worker_index :: len(workers)])
            worker.send(
                job=PlanTrialJob(
                    believed_world=sent_world,
                    physics_settings=self.physics_settings,
                    plans_to_try=EntityReferencingPickle.from_object(written=share),
                )
            )
        tried_by_index = {
            plan_index: tried
            for worker_index, worker in enumerate(workers)
            for plan_index, tried in zip(
                range(worker_index, len(plans), len(workers)),
                worker.receive_tried_plans(believed_world=believed_world),
            )
        }
        self._stop_grown_workers()
        return [tried_by_index[index] for index in range(len(plans))]

    def stop(self) -> None:
        """
        Stop every worker.
        """
        for worker in self.workers:
            worker.stop()
        self.workers.clear()

    def _start_workers(self, *, wanted: int) -> None:
        """
        Start workers until that many run, or as many as fit into :attr:`memory`, each
        counted at the most a worker may take before it is stopped.

        :raises NotEnoughMemoryForWorkers: If not even one worker fits.
        """
        if not self.workers:
            self.workers.append(self._launch_ready_workers(count=1)[0])
        fitting = WorkerPool(
            number_of_workers=wanted,
            memory_per_worker=int(
                max(worker.settled_in_use_bytes for worker in self.workers)
                * self.restart_growth_ratio
            ),
            memory=MemoryWithoutWorkers(
                memory=self.memory,
                workers_in_use_bytes=sum(
                    worker.in_use_bytes for worker in self.workers
                ),
            ),
        ).workers_that_fit()
        self.workers.extend(
            self._launch_ready_workers(count=fitting - len(self.workers))
        )

    def _launch_ready_workers(self, *, count: int) -> list[TrialWorkerProcess]:
        """
        :return: That many workers, started side by side and ready for jobs.
        """
        launched = [
            TrialWorkerProcess.launch(interpreter=self.interpreter, module=self.module)
            for _ in range(count)
        ]
        for worker in launched:
            worker.wait_until_ready()
        return launched

    def _stop_grown_workers(self) -> None:
        """
        Stop the workers that take more than :attr:`restart_growth_ratio` times the
        memory they took once their first job was done.
        """
        grown = [
            worker
            for worker in self.workers
            if worker.takes_more_than(multiple_of_settled=self.restart_growth_ratio)
        ]
        for worker in grown:
            worker.stop()
        self.workers = [worker for worker in self.workers if worker not in grown]
