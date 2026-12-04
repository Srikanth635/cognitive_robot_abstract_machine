"""
The process of hypothetical worlds the reasoner starts under a Python interpreter that
runs Isaac Sim, and asks for hypothetical worlds and for actions run in them.
"""

from __future__ import annotations

import array
import fcntl
import os
import subprocess
import sys
import tempfile
import termios
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from typing_extensions import Self

from llm_reasoner.inner_world.entity_referencing_pickle import EntityReferencingPickle
from llm_reasoner.inner_world.exceptions import (
    HypotheticalWorldProcessExited,
    IsaacInterpreterNotNamed,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.inner_world.recorded_runs import RecordedRun, RunStore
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
from llm_reasoner.inner_world.process_modules import HypotheticalWorldProcessModule
from llm_reasoner.inner_world.serialized_world import SerializedWorld


# %% the interpreter
class ProcessEnvironmentVariable(StrEnum):
    """
    The environment variables that set up the process of hypothetical worlds.
    """

    ISAAC_INTERPRETER = "LLM_REASONER_ISAAC_PYTHON"
    """
    The python executable of the environment Isaac Sim is installed in.
    """

    PYTHON_PATH = "PYTHONPATH"
    """
    Python's own variable of the directories modules are imported from besides those of
    the interpreter's environment.
    """


class ProcessLogFile(StrEnum):
    """
    How the file the process's output is written to is named.
    """

    PREFIX = "llm_reasoner_hypothetical_worlds_"
    """
    The start of its name.
    """

    SUFFIX = ".log"
    """
    The end of its name.
    """


@dataclass(frozen=True, kw_only=True)
class IsaacInterpreter:
    """
    The Python interpreter the process of hypothetical worlds runs under, importing the
    modules this process imports from outside its own environment.
    """

    executable: Path
    """
    The python executable.
    """

    @classmethod
    def from_environment(cls) -> Self:
        """
        :return: The interpreter :attr:`ProcessEnvironmentVariable.ISAAC_INTERPRETER`
            names.
        :raises IsaacInterpreterNotNamed: If the variable names none.
        """
        variable = ProcessEnvironmentVariable.ISAAC_INTERPRETER
        executable = os.environ.get(variable)
        if not executable:
            raise IsaacInterpreterNotNamed(variable=variable)
        return cls(executable=Path(executable))

    def environment_variables(self) -> dict[str, str]:
        """
        :return: The environment of this process, importing besides the modules of the
            interpreter's own environment those this process imports from outside its
            own.
        """
        own_environment = {Path(sys.prefix), Path(sys.base_prefix)}
        imported_from = [
            directory
            for directory in sys.path
            if directory
            and Path(directory).is_dir()
            and not any(
                Path(directory).is_relative_to(prefix) for prefix in own_environment
            )
        ]
        return {
            **os.environ,
            ProcessEnvironmentVariable.PYTHON_PATH: os.pathsep.join(imported_from),
        }


# %% the process
@dataclass(kw_only=True)
class HypotheticalWorldProcess:
    """
    A process running Isaac Sim that holds one hypothetical world at a time, the one
    spawned last, and runs actions in it, until it is stopped.
    """

    process: subprocess.Popen
    """
    The process.
    """

    requests: Connection
    """
    The end of the pipe the requests are sent through.
    """

    answers: Connection
    """
    The end of the pipe the answers arrive through.
    """

    log_path: Path
    """
    The file the process's output is written to.
    """

    run_store: RunStore | None = None
    """
    Where every run is kept with the world its hypothetical world started as; ``None``
    to keep none.
    """

    _spawn_request: SpawnHypotheticalWorld | None = field(default=None, init=False)
    """
    What the hypothetical world the process holds was spawned from.
    """

    @classmethod
    def launch(cls, *, interpreter: IsaacInterpreter) -> Self:
        """
        :param interpreter: The interpreter the process runs under.
        :return: The process, started; it takes requests once :meth:`wait_until_ready`
            returned.
        """
        log_descriptor, log_name = tempfile.mkstemp(
            prefix=ProcessLogFile.PREFIX, suffix=ProcessLogFile.SUFFIX
        )
        requests_reading, requests_writing = Pipe(duplex=False)
        answers_reading, answers_writing = Pipe(duplex=False)
        pipes = ProcessPipes(
            requests_descriptor=requests_reading.fileno(),
            answers_descriptor=answers_writing.fileno(),
        )
        process = subprocess.Popen(
            [
                str(interpreter.executable),
                "-m",
                HypotheticalWorldProcessModule.LAUNCH,
                *pipes.to_command_line(),
            ],
            env=interpreter.environment_variables(),
            stdin=subprocess.DEVNULL,
            stdout=log_descriptor,
            stderr=subprocess.STDOUT,
            pass_fds=(pipes.requests_descriptor, pipes.answers_descriptor),
        )
        os.close(log_descriptor)
        requests_reading.close()
        answers_writing.close()
        return cls(
            process=process,
            requests=requests_writing,
            answers=answers_reading,
            log_path=Path(log_name),
        )

    def wait_until_ready(self) -> None:
        """
        Wait until Isaac Sim is started in the process and it takes requests.

        :raises HypotheticalWorldProcessExited: If the process ended before.
        """
        self._receive_answer()

    def spawn_hypothetical_world(
        self, *, mirror: IsaacMirror, filling: LiquidFilling | None = None
    ) -> None:
        """
        Have the process hold a hypothetical world as the mirror is now, at rest, in
        place of the one it held.

        :param mirror: The mirror of the believed world.
        :param filling: A container of the mirror's world to fill with a liquid first.
        :raises HypotheticalWorldProcessExited: If the process ended before the world
            stood.
        """
        self.spawn_requested_world(
            request=SpawnHypotheticalWorld(
                scene_file=mirror.scene_file,
                world=SerializedWorld.from_world(world=mirror.world),
                filling=filling,
            )
        )

    def spawn_requested_world(self, *, request: SpawnHypotheticalWorld) -> None:
        """
        Have the process hold the hypothetical world asked for, at rest, in place of
        the one it held.

        :param request: The hypothetical world asked for.
        :raises HypotheticalWorldProcessExited: If the process ended before the world
            stood.
        """
        self._spawn_request = request
        self.requests.send(request)
        self._receive_answer()

    def run_action(self, *, robot: AbstractRobot, action: Action) -> ActionRunReport:
        """
        :param robot: The robot performing the action, of the believed world or of the
            mirror.
        :param action: The action, of the believed world or of the mirror.
        :return: How the action went in the hypothetical world the process holds; kept
            in :attr:`run_store` unless it is ``None``.
        :raises HypotheticalWorldProcessExited: If the process ended before answering,
            as it does when it holds no hypothetical world.
        """
        started_at = datetime.now()
        self.requests.send(
            RunAction(
                robot_action=EntityReferencingPickle.from_object(
                    written=RobotAction(robot=robot, action=action)
                )
            )
        )
        report: ActionRunReport = self._receive_answer()
        if self.run_store is not None:
            self._keep_run(started_at=started_at, action=action, report=report)
        return report

    def _keep_run(
        self, *, started_at: datetime, action: Action, report: ActionRunReport
    ) -> None:
        """
        Keep a run in :attr:`run_store`, with the world the hypothetical world started
        as and the action bound to that world.
        """
        world = self._spawn_request.world.to_world()
        self.run_store.record(
            run=RecordedRun(
                started_at=started_at,
                world=world,
                filling=self._spawn_request.filling,
                action=action.rebound_to(world=world),
                report=report,
            )
        )

    def stop(self) -> None:
        """
        Let the process end, and wait until it has; the file of its output is removed
        when it ended cleanly.
        """
        self.requests.send(StopServing())
        exit_code = self.process.wait()
        self.requests.close()
        self.answers.close()
        if exit_code == 0:
            self.log_path.unlink()

    def _receive_answer(
        self,
    ) -> ProcessReady | HypotheticalWorldSpawned | ActionRunReport:
        """
        :return: The next answer of the process, once it arrives.
        :raises HypotheticalWorldProcessExited: If the process ended before sending it.
        """
        self.answers.poll(None)
        if self._answers_pipe_closed():
            raise HypotheticalWorldProcessExited(
                exit_code=self.process.wait(), log_path=self.log_path
            )
        return self.answers.recv()

    def _answers_pipe_closed(self) -> bool:
        """
        :return: Whether the process closed its end of the answers pipe, which it does
            only when it ends: the pipe is readable, yet holds no bytes.
        """
        waiting_bytes = array.array("i", [0])
        fcntl.ioctl(self.answers.fileno(), termios.FIONREAD, waiting_bytes)
        return waiting_bytes[0] == 0
