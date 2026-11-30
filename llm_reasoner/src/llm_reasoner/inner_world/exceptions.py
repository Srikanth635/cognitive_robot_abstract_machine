"""
The errors of the inner world.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from llm_reasoner.exceptions import LLMReasonerError
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)


# %% the mirror
@dataclass(kw_only=True)
class MirrorIsStopped(LLMReasonerError):
    """
    A mirror that was stopped was asked to simulate.
    """

    def error_message(self) -> str:
        return "the mirror of the believed world was stopped, so it simulates nothing"

    def suggest_correction(self) -> str:
        return "ask before stopping the mirror, or mirror the believed world anew"


# %% phases
@dataclass(kw_only=True)
class PhasesWithoutOrder(LLMReasonerError):
    """
    The kinds of phase of an action do not form one chain of events.
    """

    kinds: list[PhaseKind]
    """
    The kinds of phase.
    """

    def error_message(self) -> str:
        return (
            f"the kinds of phase {[kind.name for kind in self.kinds]} do not form one "
            "chain in which each begins at the event the one before it ends at"
        )

    def suggest_correction(self) -> str:
        return (
            "state in the ontology, with pt:beginningEventKind and pt:endingEventKind, "
            "events that chain the kinds of phase of the action one after another"
        )


# %% data sent to another process
@dataclass(kw_only=True)
class ReferencedEntityMissing(LLMReasonerError):
    """
    Data sent from another process refers to a world entity the receiving world does not
    hold.
    """

    entity_id: UUID
    """
    The id of the entity referred to.
    """

    def error_message(self) -> str:
        return (
            f"the data received refers to the world entity {self.entity_id}, which the "
            "world it is read against does not hold"
        )

    def suggest_correction(self) -> str:
        return (
            "read the data against a world rebuilt from the one it was written from, "
            "so that every entity keeps its id"
        )


# %% worker processes
@dataclass(kw_only=True)
class IsaacInterpreterNotNamed(LLMReasonerError):
    """
    Plans were to be tried under Isaac Sim, but no Python interpreter that runs Isaac
    Sim is named.
    """

    variable: str
    """
    The environment variable that names the interpreter.
    """

    def error_message(self) -> str:
        return (
            f"the environment variable {self.variable} names no Python interpreter "
            "that runs Isaac Sim"
        )

    def suggest_correction(self) -> str:
        return (
            f"set {self.variable} to the python executable of the environment Isaac "
            "Sim is installed in"
        )


@dataclass(kw_only=True)
class TrialWorkerExited(LLMReasonerError):
    """
    A worker process trying plans ended before sending how they went.
    """

    exit_code: int
    """
    The code the worker process ended with.
    """

    log_path: Path
    """
    The file the worker's output was written to.
    """

    def error_message(self) -> str:
        return (
            f"the worker trying plans ended with the code {self.exit_code} before "
            "sending how they went"
        )

    def suggest_correction(self) -> str:
        return f"read why it ended in its output, {self.log_path}"


@dataclass(kw_only=True)
class TrialWorkerBusy(LLMReasonerError):
    """
    A job was sent to a worker process trying plans before the results of the job sent
    to it before were received.
    """

    log_path: Path
    """
    The file the worker's output is written to, which tells the worker apart.
    """

    def error_message(self) -> str:
        return (
            f"the worker writing to {self.log_path} still holds the results of the "
            "job sent to it before"
        )

    def suggest_correction(self) -> str:
        return "receive the results of a job before sending the worker the next one"


@dataclass(kw_only=True)
class NoTrialJobSent(LLMReasonerError):
    """
    The results of a worker process trying plans were awaited while it had no job.
    """

    log_path: Path
    """
    The file the worker's output is written to, which tells the worker apart.
    """

    def error_message(self) -> str:
        return (
            f"the worker writing to {self.log_path} was sent no job whose results are "
            "still to come"
        )

    def suggest_correction(self) -> str:
        return "send the worker a job before awaiting its results"


@dataclass(kw_only=True)
class TrialWorkerNotReady(LLMReasonerError):
    """
    A job was sent to a worker process trying plans before it was ready for jobs.
    """

    log_path: Path
    """
    The file the worker's output is written to, which tells the worker apart.
    """

    def error_message(self) -> str:
        return f"the worker writing to {self.log_path} was not yet waited for"

    def suggest_correction(self) -> str:
        return "wait until the worker is ready before sending it a job"
