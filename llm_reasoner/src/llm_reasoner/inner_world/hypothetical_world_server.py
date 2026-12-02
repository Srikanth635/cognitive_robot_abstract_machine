"""
Serves the reasoner from a process that runs Isaac Sim: it spawns a hypothetical world
of a mirror sent to it and runs actions in that world.

It can be imported only once Isaac Sim runs, which
:mod:`llm_reasoner.inner_world.isaac_process_launch` sees to.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path

from typing_extensions import Self

from llm_reasoner.inner_world.action_runs import ActionRunner
from llm_reasoner.inner_world.exceptions import NoHypotheticalWorldSpawned
from llm_reasoner.inner_world.isaac_hypothetical_world import IsaacHypotheticalWorld
from llm_reasoner.inner_world.process_messages import (
    ActionRunReport,
    HypotheticalWorldSpawned,
    ProcessPipes,
    ProcessReady,
    RobotAction,
    RunAction,
    SpawnHypotheticalWorld,
    StopServing,
)


# %% the server
@dataclass(kw_only=True)
class HypotheticalWorldServer:
    """
    Answers the reasoner's requests one after the other: it holds one hypothetical world
    at a time, the one spawned last, and runs actions in it.
    """

    requests: Connection
    """
    The end of the pipe the requests arrive through.
    """

    answers: Connection
    """
    The end of the pipe the answers are sent through.
    """

    scene_directory: tempfile.TemporaryDirectory = field(
        default_factory=tempfile.TemporaryDirectory
    )
    """
    The directory the hypothetical world keeps its scene in, removed with the server.
    """

    hypothetical: IsaacHypotheticalWorld | None = field(init=False, default=None)
    """
    The hypothetical world spawned last; ``None`` before the first.
    """

    @classmethod
    def from_command_line(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The arguments of the process's command line, naming its pipes.
        """
        pipes = ProcessPipes.from_command_line(arguments=arguments)
        return cls(requests=pipes.requests(), answers=pipes.answers())

    def serve(self) -> None:
        """
        Tell the reasoner the process is ready, then answer its requests as they arrive
        until it says to stop.
        """
        self.answers.send(ProcessReady())
        while not isinstance(request := self.requests.recv(), StopServing):
            self.answers.send(self.answer(request=request))
        if self.hypothetical is not None:
            self.hypothetical.stop()
        self.scene_directory.cleanup()
        self.requests.close()
        self.answers.close()

    def answer(
        self, *, request: SpawnHypotheticalWorld | RunAction
    ) -> HypotheticalWorldSpawned | ActionRunReport:
        """
        :param request: What the reasoner asks for.
        :return: The answer, once what was asked for is done.
        :raises NoHypotheticalWorldSpawned: If an action is to be run before a
            hypothetical world was spawned.
        """
        if isinstance(request, SpawnHypotheticalWorld):
            return self.spawn(request=request)
        if self.hypothetical is None:
            raise NoHypotheticalWorldSpawned()
        robot_action: RobotAction = request.robot_action.to_object(
            world=self.hypothetical.world
        )
        run = ActionRunner(
            hypothetical=self.hypothetical, robot=robot_action.robot
        ).run_action(action=robot_action.action)
        return ActionRunReport.from_run(run=run)

    def spawn(self, *, request: SpawnHypotheticalWorld) -> HypotheticalWorldSpawned:
        """
        Stop the hypothetical world held and spawn the one asked for in its place.

        :param request: The mirror's scene and world.
        :return: That the hypothetical world stands.
        """
        if self.hypothetical is not None:
            self.hypothetical.stop()
        self.hypothetical = IsaacHypotheticalWorld.from_scene(
            scene_file=request.scene_file,
            world=request.world.to_world(),
            scene_directory=Path(self.scene_directory.name),
            filling=request.filling,
        )
        return HypotheticalWorldSpawned()


if __name__ == "__main__":
    HypotheticalWorldServer.from_command_line(arguments=sys.argv[1:]).serve()
