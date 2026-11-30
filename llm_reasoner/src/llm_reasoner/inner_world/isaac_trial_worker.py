"""
A process trying plans for the reasoner under Isaac Sim's PhysX.

It can be imported only once Isaac Sim runs, which :mod:`llm_reasoner.inner_world.isaac_trial_worker_launch`
sees to.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.physics_settings import IsaacPhysicsSettings
from llm_reasoner.inner_world.serialized_world import SerializedWorld
from llm_reasoner.inner_world.trial_worker import TrialWorker


# %% the worker
@dataclass(kw_only=True)
class IsaacTrialWorker(TrialWorker[IsaacPhysicsSettings]):
    """
    A worker trying plans under Isaac Sim's PhysX.
    """

    def create_hypothetical_world(
        self, *, believed_world: SerializedWorld, physics_settings: IsaacPhysicsSettings
    ) -> IsaacHypotheticalWorld:
        return IsaacHypotheticalWorld.from_serialized_world(
            serialized_world=believed_world, physics_settings=physics_settings
        )


if __name__ == "__main__":
    IsaacTrialWorker.from_command_line(arguments=sys.argv[1:]).serve()
