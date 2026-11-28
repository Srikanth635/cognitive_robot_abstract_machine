"""
What an orchestrator asks of its sub-agents and what they answer: each kind of question
with its answer and the interface of the sub-agents answering it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Any


# %% the bases
@dataclass(frozen=True, kw_only=True)
class Question(ABC):
    """
    What an orchestrator asks a sub-agent.

    A question says nothing of the designator being resolved, so a sub-agent answers it
    knowing only its own subsystem.
    """


@dataclass(frozen=True, kw_only=True)
class Answer(ABC):
    """
    What a sub-agent answers a question with.
    """


# %% which individuals exist
@dataclass(frozen=True, kw_only=True)
class IndividualsOfKind(Question):
    """
    Asks which individuals of a kind exist.
    """

    kind: type
    """
    The kind asked about; individuals of the kinds specialising it count too.
    """


@dataclass(frozen=True, kw_only=True)
class NamedIndividual:
    """
    An individual a sub-agent found, with the name the sub-agent knows it by.
    """

    individual: Any
    """
    The individual.
    """

    handle: str
    """
    The handle naming the individual, the same whenever it is found again.
    """


@dataclass(frozen=True, kw_only=True)
class IndividualsFound(Answer):
    """
    The individuals of a kind a sub-agent found.
    """

    individuals: list[NamedIndividual]
    """
    The individuals, in the order the sub-agent's subsystem lists them.
    """


class FindsIndividuals(ABC):
    """
    The interface of a sub-agent that answers which individuals of a kind exist.
    """

    @abstractmethod
    def find_individuals(self, *, question: IndividualsOfKind) -> IndividualsFound:
        """
        :param question: The kind asked about.
        :return: The individuals of that kind the sub-agent's subsystem holds.
        """
