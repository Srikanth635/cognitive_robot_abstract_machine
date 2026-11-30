"""
Worker processes the reasoner starts to try plans in, under a Python interpreter of
their own, such as one that runs Isaac Sim.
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
from enum import StrEnum
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

from semantic_digital_twin.world import World
from typing_extensions import Self

from llm_reasoner.inner_world.action_trials import TriedPlan
from llm_reasoner.inner_world.exceptions import (
    IsaacInterpreterNotNamed,
    NoTrialJobSent,
    TrialWorkerBusy,
    TrialWorkerExited,
    TrialWorkerNotReady,
)
from llm_reasoner.inner_world.trial_messages import (
    JobResults,
    PlanTrialJob,
    StopWorking,
    WorkerPipes,
    WorkerReady,
)
from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule


# %% the interpreter
class TrialWorkerEnvironmentVariable(StrEnum):
    """
    The environment variables that set up the worker processes trying plans.
    """

    ISAAC_INTERPRETER = "LLM_REASONER_ISAAC_PYTHON"
    """
    The python executable of the environment Isaac Sim is installed in, which runs the
    workers trying plans under Isaac Sim.
    """

    PYTHON_PATH = "PYTHONPATH"
    """
    Python's own variable of the directories modules are imported from besides those of
    the interpreter's environment.
    """


class WorkerLogFile(StrEnum):
    """
    How the file a worker's output is written to is named.
    """

    PREFIX = "llm_reasoner_trial_worker_"
    """
    The start of its name.
    """

    SUFFIX = ".log"
    """
    The end of its name.
    """


@dataclass(frozen=True, kw_only=True)
class WorkerInterpreter:
    """
    The Python interpreter a worker process runs under, importing the modules this
    process imports from outside its own environment.
    """

    executable: Path
    """
    The python executable.
    """

    @classmethod
    def from_this_process(cls) -> Self:
        """
        :return: The interpreter this process runs under.
        """
        return cls(executable=Path(sys.executable))

    @classmethod
    def from_environment(cls) -> Self:
        """
        :return: The interpreter :attr:`TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER`
            names, which runs Isaac Sim.
        :raises IsaacInterpreterNotNamed: If the variable names none.
        """
        variable = TrialWorkerEnvironmentVariable.ISAAC_INTERPRETER
        executable = os.environ.get(variable)
        if not executable:
            raise IsaacInterpreterNotNamed(variable=variable)
        return cls(executable=Path(executable))

    def environment_variables(self) -> dict[str, str]:
        """
        :return: The environment of this process, importing besides the modules of the
            worker's own environment those this process imports from outside its own.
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
            TrialWorkerEnvironmentVariable.PYTHON_PATH: os.pathsep.join(imported_from),
        }


# %% the worker process
@dataclass(kw_only=True)
class TrialWorkerProcess:
    """
    A worker process trying the plans of each job sent to it, one after the other, until
    it is stopped.
    """

    process: subprocess.Popen
    """
    The process.
    """

    requests: Connection
    """
    The end of the pipe the jobs are sent through.
    """

    results: Connection
    """
    The end of the pipe how the plans went arrives through.
    """

    log_path: Path
    """
    The file the process's output is written to.
    """

    settled_in_use_bytes: int | None = field(init=False, default=None)
    """
    How much host memory the process took once its first job was done, or once loaded
    until then, in bytes; ``None`` until :meth:`wait_until_ready`.
    """

    in_use_bytes: int | None = field(init=False, default=None)
    """
    How much host memory the process took when it last reported it, in bytes; ``None``
    until :meth:`wait_until_ready`.
    """

    _job_unanswered: bool = field(init=False, default=False)
    """
    Whether a job was sent whose results were not received yet.
    """

    _first_job_done: bool = field(init=False, default=False)
    """
    Whether the results of a job were received.
    """

    @classmethod
    def launch(
        cls, *, interpreter: WorkerInterpreter, module: TrialWorkerModule
    ) -> Self:
        """
        :param interpreter: The interpreter the process runs under.
        :param module: The module the process runs.
        :return: The process, started; it takes jobs once :meth:`wait_until_ready`
            returned.
        """
        log_descriptor, log_name = tempfile.mkstemp(
            prefix=WorkerLogFile.PREFIX, suffix=WorkerLogFile.SUFFIX
        )
        requests_reading, requests_writing = Pipe(duplex=False)
        results_reading, results_writing = Pipe(duplex=False)
        pipes = WorkerPipes(
            requests_descriptor=requests_reading.fileno(),
            results_descriptor=results_writing.fileno(),
        )
        process = subprocess.Popen(
            [str(interpreter.executable), "-m", module, *pipes.to_command_line()],
            env=interpreter.environment_variables(),
            stdin=subprocess.DEVNULL,
            stdout=log_descriptor,
            stderr=subprocess.STDOUT,
            pass_fds=(pipes.requests_descriptor, pipes.results_descriptor),
        )
        os.close(log_descriptor)
        requests_reading.close()
        results_writing.close()
        return cls(
            process=process,
            requests=requests_writing,
            results=results_reading,
            log_path=Path(log_name),
        )

    def wait_until_ready(self) -> None:
        """
        Wait until the process is loaded and takes jobs.

        :raises TrialWorkerExited: If the process ended before.
        """
        ready: WorkerReady = self._receive_message()
        self.settled_in_use_bytes = ready.in_use_bytes
        self.in_use_bytes = ready.in_use_bytes

    def send(self, *, job: PlanTrialJob) -> None:
        """
        Send the process a job to try.

        :raises TrialWorkerNotReady: If :meth:`wait_until_ready` did not return yet.
        :raises TrialWorkerBusy: If the results of the job sent before were not
            received yet.
        """
        if self.settled_in_use_bytes is None:
            raise TrialWorkerNotReady(log_path=self.log_path)
        if self._job_unanswered:
            raise TrialWorkerBusy(log_path=self.log_path)
        self.requests.send(job)
        self._job_unanswered = True

    def receive_tried_plans(self, *, believed_world: World) -> list[TriedPlan]:
        """
        :param believed_world: The world the plans of the job sent refer to.
        :return: How each plan of the job sent went, in the order of the plans, once
            all are tried.
        :raises NoTrialJobSent: If no job waits for its results.
        :raises TrialWorkerExited: If the process ended before sending them.
        """
        if not self._job_unanswered:
            raise NoTrialJobSent(log_path=self.log_path)
        results: JobResults = self._receive_message()
        self._job_unanswered = False
        self.in_use_bytes = results.in_use_bytes
        if not self._first_job_done:
            self.settled_in_use_bytes = results.in_use_bytes
            self._first_job_done = True
        return results.tried_plans.to_object(world=believed_world)

    def takes_more_than(self, *, multiple_of_settled: float) -> bool:
        """
        :return: Whether the process takes more host memory than that multiple of
            :attr:`settled_in_use_bytes`.
        """
        return self.in_use_bytes > self.settled_in_use_bytes * multiple_of_settled

    def _receive_message(self) -> WorkerReady | JobResults:
        """
        :return: The next message of the process, once it arrives.
        :raises TrialWorkerExited: If the process ended before sending it.
        """
        self.results.poll(None)
        if self._results_pipe_closed():
            raise TrialWorkerExited(
                exit_code=self.process.wait(), log_path=self.log_path
            )
        return self.results.recv()

    def _results_pipe_closed(self) -> bool:
        """
        :return: Whether the process closed its end of the results pipe, which it does
            only when it ends: the pipe is readable, yet holds no bytes.
        """
        waiting_bytes = array.array("i", [0])
        fcntl.ioctl(self.results.fileno(), termios.FIONREAD, waiting_bytes)
        return waiting_bytes[0] == 0

    def stop(self) -> None:
        """
        Let the process finish the job sent and end, and wait until it has; the file of
        its output is removed when it ended cleanly.
        """
        self.requests.send(StopWorking())
        exit_code = self.process.wait()
        self.requests.close()
        self.results.close()
        if exit_code == 0:
            self.log_path.unlink()
