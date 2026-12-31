"""
The errors of the coordinator.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from pathlib import Path

from kr_systems.knowledge_core import KnowledgeError, NoAnswer
from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.parts import Source
    from kr_systems.coordinator_oo.trusting import Clash


# %% what all of them have in common


class CoordinatorError(KnowledgeError):
    """
    Something is wrong with what somebody asked of the coordinator.
    """


@dataclass(kw_only=True)
class CoordinationError(CoordinatorError, DataclassException, ABC):
    """
    An error of the coordinator that words its message itself.
    """


# %% setting up a coordinator or a step


@dataclass(kw_only=True)
class SystemNamesNotUnique(CoordinationError):
    """
    Raised when two of the systems that a coordinator is given have the same name.
    """

    names: Sequence[str]
    """
    The names of all the systems.
    """

    def error_message(self) -> str:
        return f"Two systems have the same name: {', '.join(self.names)}."

    def suggest_correction(self) -> str:
        return "Give each expert a name of its own."


@dataclass(kw_only=True)
class NothingLeftOpen(CoordinationError):
    """
    Raised when a step is made for an action that leaves nothing to decide.
    """

    step_name: str
    """
    The step that was to be made.
    """

    def error_message(self) -> str:
        return (
            f"{self.step_name} leaves nothing open, so there is nothing to coordinate."
        )

    def suggest_correction(self) -> str:
        return "Carry out the action without the coordinator."


@dataclass(kw_only=True)
class OptionNamesNotUnique(CoordinationError):
    """
    Raised when two options or numbers of one step have the same name.
    """

    step_name: str
    """
    The step that was to be made.
    """

    names: Sequence[str]
    """
    The names of all its options and numbers.
    """

    def error_message(self) -> str:
        return (
            f"Two options or numbers of {self.step_name} have the same name: "
            f"{', '.join(self.names)}."
        )

    def suggest_correction(self) -> str:
        return "Name each option and each number differently."


# %% while a step goes on


@dataclass(kw_only=True)
class RobotIsMoving(CoordinationError):
    """
    Raised when a language model would be asked while the robot moves.
    """

    subject: str
    """
    What the model would have been asked about.
    """

    def error_message(self) -> str:
        return f"The robot moves, and nobody is asked {self.subject!r} now."

    def suggest_correction(self) -> str:
        return "Prepare the step before the robot begins to move."


@dataclass(kw_only=True)
class OnlyInSimulation(CoordinationError):
    """
    Raised when the option that lost would be tried where something can really break.
    """

    option: str
    """
    The option that lost.
    """

    source: Source
    """
    Where it would have been tried.
    """

    def error_message(self) -> str:
        return (
            f"{self.option} lost, and is only tried in a simulation, not with "
            f"{self.source}."
        )

    def suggest_correction(self) -> str:
        return "Try it with a source that is a simulation."


@dataclass(kw_only=True)
class OptionIsForbidden(CoordinationError):
    """
    Raised when an option would be tried although the world or a warning speaks against
    it.
    """

    option: str
    """
    The option that would have been tried.
    """

    reasons: Sequence[str]
    """
    What speaks against it.
    """

    def error_message(self) -> str:
        return f"{self.option} is not tried: {'; '.join(self.reasons)}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NothingToGiveUp(CoordinationError):
    """
    Raised when the next best option is wanted for a field for which nothing was chosen.
    """

    field_name: str
    """
    The field that is still open.
    """

    def error_message(self) -> str:
        return (
            f"Nothing was chosen for {self.field_name}, so there is nothing to give up."
        )

    def suggest_correction(self) -> str:
        return "Settle the step first."


@dataclass(kw_only=True)
class StepIsOver(CoordinationError):
    """
    Raised when a step is finished a second time.
    """

    step_name: str
    """
    The step that is over.
    """

    def error_message(self) -> str:
        return f"{self.step_name} is over already."

    def suggest_correction(self) -> str:
        return "Make a new step."


# %% learning whom to trust


@dataclass(kw_only=True)
class SourcesDiffer(CoordinationError):
    """
    Raised when two endings are compared that were not observed by the same source.
    """

    source: str
    """
    The source of the first ending.
    """

    other_source: str
    """
    The source of the second ending.
    """

    def error_message(self) -> str:
        return (
            f"{self.source} and {self.other_source} do not show the same, so the two "
            f"cannot be compared."
        )

    def suggest_correction(self) -> str:
        return "Try both with the same source."


@dataclass(kw_only=True)
class EndingsNotAboutClash(CoordinationError):
    """
    Raised when two endings are compared that say nothing about the clash in question.
    """

    clash: Clash
    """
    The clash that was to be settled.
    """

    def error_message(self) -> str:
        return f"This is not what the clash was about: {self.clash}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NotPartOfClash(CoordinationError):
    """
    Raised when a clash is settled in favour of a system that was not part of it.
    """

    system_name: str
    """
    The system that is said to have been right.
    """

    clash: Clash
    """
    The clash that was to be settled.
    """

    def error_message(self) -> str:
        return (
            f"{self.system_name} was not part of this clash, only "
            f"{self.clash.followed} and {self.clash.other}."
        )

    def suggest_correction(self) -> str:
        return ""


# %% what is kept


@dataclass(kw_only=True)
class StructureNameNotUnique(CoordinationError):
    """
    Raised when two different classes of structures have the same name.
    """

    structure_name: str
    """
    The name that both have.
    """

    def error_message(self) -> str:
        return (
            f"There are two sorts of structures called {self.structure_name}, so "
            f"nobody could tell which one was kept."
        )

    def suggest_correction(self) -> str:
        return "Rename one of the two classes."


@dataclass(kw_only=True)
class UnknownStructure(CoordinationError):
    """
    Raised when a file holds a structure of a class that nobody has defined.
    """

    structure_name: str
    """
    The name of the class, as it is in the file.
    """

    def error_message(self) -> str:
        return (
            f"Something of the sort {self.structure_name} was kept, and there is no "
            f"such structure."
        )

    def suggest_correction(self) -> str:
        return "Import the module that defines it."


@dataclass(kw_only=True)
class LinkedStructureMissing(CoordinationError):
    """
    Raised when something in a file is linked to a structure that the file does not
    hold.
    """

    key: str
    """
    The key of the missing structure.
    """

    path: Path | None
    """
    The file.
    """

    def error_message(self) -> str:
        return f"Something is linked to {self.key}, and that is not in {self.path}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoUsefulAnswerBefore(NoAnswer, DataclassException):
    """
    Raised instead of asking a model again what it has never answered usefully.
    """

    system_name: str
    """
    The system that asks.
    """

    subject: str
    """
    What it asks about.
    """

    def error_message(self) -> str:
        return f"No answer was of any use to {self.system_name} before: {self.subject}."

    def suggest_correction(self) -> str:
        return ""
