"""
A process trying plans for the reasoner, each in a hypothetical world of its own, until
the reasoner tells it to stop. Run as a module, it tries them in MuJoCo.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood_compute_resources.memory import HostMemory
from typing_extensions import Generic, Iterator, Self, TypeVar

from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.mirror import HypotheticalWorld
from llm_reasoner.inner_world.physics_settings import (
    MujocoPhysicsSettings,
    PhysicsSettings,
)
from llm_reasoner.inner_world.serialized_world import ReceivedWorld
from llm_reasoner.inner_world.simulated_world import SimulatedWorld
from llm_reasoner.inner_world.trial_messages import (
    JobResults,
    PlansToTry,
    PlanTrialJob,
    WorkerPipes,
    WorkerReady,
)

# %% the worker
SettingsType = TypeVar("SettingsType", bound=PhysicsSettings)
"""
The kind of physics settings a worker's simulator steps its hypothetical worlds with.
"""


@dataclass(kw_only=True)
class TrialWorker(Generic[SettingsType], SubClassSafeGeneric, ABC):
    """
    Tries the plans of each job it receives, in hypothetical worlds of its simulator,
    and sends back how each went.
    """

    requests: Connection
    """
    The end of the pipe the jobs arrive through.
    """

    results: Connection
    """
    The end of the pipe how the plans went is sent through.
    """

    @classmethod
    def from_command_line(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The arguments of the worker's command line, naming its pipes.
        """
        pipes = WorkerPipes.from_command_line(arguments=arguments)
        return cls(requests=pipes.requests(), results=pipes.results())

    def serve(self) -> None:
        """
        Tell the reasoner the worker is ready, then work through the jobs as they
        arrive, until a message that is no job arrives.
        """
        self.results.send(WorkerReady(in_use_bytes=HostMemory().in_use_bytes()))
        while isinstance(job := self.requests.recv(), PlanTrialJob):
            self.work_through(job=job)
        self.requests.close()
        self.results.close()

    def work_through(self, *, job: PlanTrialJob) -> None:
        """
        Try each plan of the job in a hypothetical world rebuilt for it, and send how
        the plans went once all are tried.
        """
        believed_world = ReceivedWorld.from_sent(sent=job.believed_world)
        plans_to_try: PlansToTry = job.plans_to_try.to_object(
            world=believed_world.world
        )
        tried_plans = []
        for plan in plans_to_try.plans:
            with self.hypothetical_world(
                believed_world=believed_world, physics_settings=job.physics_settings
            ) as hypothetical:
                tried_plans.append(
                    plans_to_try.try_plan(actions=plan, hypothetical=hypothetical)
                )
        self.results.send(
            JobResults(
                tried_plans=EntityReferencingPickle.from_object(written=tried_plans),
                in_use_bytes=HostMemory().in_use_bytes(),
            )
        )

    @abstractmethod
    def hypothetical_world(
        self, *, believed_world: ReceivedWorld, physics_settings: SettingsType
    ) -> AbstractContextManager[SimulatedWorld]:
        """
        :param believed_world: The believed world, as it was sent and rebuilt; it is
            left unchanged.
        :param physics_settings: How the simulator is to step the hypothetical world.
        :return: A context giving a hypothetical world of the believed world, at rest,
            that no plan was tried in yet, simulated while the context lasts.
        """


# %% in MuJoCo
@dataclass(kw_only=True)
class MujocoTrialWorker(TrialWorker[MujocoPhysicsSettings]):
    """
    A worker trying plans in MuJoCo.
    """

    @contextmanager
    def hypothetical_world(
        self,
        *,
        believed_world: ReceivedWorld,
        physics_settings: MujocoPhysicsSettings,
    ) -> Iterator[HypotheticalWorld]:
        """
        Unlike :meth:`TrialWorker.hypothetical_world`, gives a world copied anew for
        each plan, stopped when the context ends.
        """
        hypothetical = HypotheticalWorld.from_world(
            original=believed_world.world, physics_settings=physics_settings
        )
        yield hypothetical
        hypothetical.stop()


if __name__ == "__main__":
    MujocoTrialWorker.from_command_line(arguments=sys.argv[1:]).serve()
