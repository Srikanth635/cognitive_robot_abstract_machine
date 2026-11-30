"""
A process trying plans for the reasoner under Isaac Sim's PhysX.

It can be imported only once Isaac Sim runs, which :mod:`llm_reasoner.inner_world.isaac_trial_worker_launch`
sees to.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass, field

from typing_extensions import Iterator

from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import ReceivedWorld
from llm_reasoner.inner_world.trial_worker import TrialWorker


# %% the worker
@dataclass(kw_only=True)
class IsaacTrialWorker(TrialWorker[IsaacPhysicsSettings]):
    """
    A worker trying plans under Isaac Sim's PhysX, keeping the stage of the last
    hypothetical world to rewind it for the next plan where it can.
    """

    kept_world: IsaacHypotheticalWorld | None = field(init=False, default=None)
    """
    The hypothetical world the last plan was tried in, still simulated; ``None`` before
    the first plan.
    """

    @contextmanager
    def hypothetical_world(
        self, *, believed_world: ReceivedWorld, physics_settings: IsaacPhysicsSettings
    ) -> Iterator[IsaacHypotheticalWorld]:
        """
        Unlike :meth:`TrialWorker.hypothetical_world`, gives :attr:`kept_world` rewound
        to the believed world where it can be, and keeps the world given simulated once
        the context ends.
        """
        if self.kept_world is not None and self.kept_world.can_rewind_to(
            believed_world=believed_world, physics_settings=physics_settings
        ):
            self.kept_world.rewind_to(believed_world=believed_world.world)
            yield self.kept_world
            return
        if self.kept_world is not None:
            self.kept_world.stop()
        self.kept_world = IsaacHypotheticalWorld.from_serialized_world(
            serialized_world=believed_world.sent, physics_settings=physics_settings
        )
        yield self.kept_world


if __name__ == "__main__":
    IsaacTrialWorker.from_command_line(arguments=sys.argv[1:]).serve()
