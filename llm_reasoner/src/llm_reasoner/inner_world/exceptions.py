"""
The errors of the inner world.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from llm_reasoner.exceptions import LLMReasonerError


# %% data sent between processes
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


# %% the process of hypothetical worlds
@dataclass(kw_only=True)
class IsaacInterpreterNotNamed(LLMReasonerError):
    """
    A process of hypothetical worlds was to be started, but no Python interpreter that
    runs Isaac Sim is named.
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
class HypotheticalWorldProcessExited(LLMReasonerError):
    """
    The process of hypothetical worlds ended before answering.
    """

    exit_code: int
    """
    The code the process ended with.
    """

    log_path: Path
    """
    The file the process's output was written to.
    """

    def error_message(self) -> str:
        return (
            f"the process of hypothetical worlds ended with the code {self.exit_code} "
            "before answering"
        )

    def suggest_correction(self) -> str:
        return f"read why it ended in its output, {self.log_path}"


@dataclass(kw_only=True)
class NoHypotheticalWorldSpawned(LLMReasonerError):
    """
    An action was to be run where no hypothetical world was spawned.
    """

    def error_message(self) -> str:
        return "an action was to be run, but no hypothetical world was spawned"

    def suggest_correction(self) -> str:
        return "spawn a hypothetical world from a mirror before running an action"


# %% the trajectory of a run
@dataclass(kw_only=True)
class DegreeOfFreedomNotRecorded(LLMReasonerError):
    """
    A trajectory was asked for a degree of freedom it does not hold.
    """

    degree_of_freedom_id: UUID
    """
    The id of the degree of freedom asked for.
    """

    def error_message(self) -> str:
        return (
            f"the trajectory does not hold the degree of freedom "
            f"{self.degree_of_freedom_id}"
        )

    def suggest_correction(self) -> str:
        return "ask for a degree of freedom of the world the action was run in"
