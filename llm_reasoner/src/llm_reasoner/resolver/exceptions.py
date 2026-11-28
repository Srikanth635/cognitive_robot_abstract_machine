"""
The errors of resolving a query with a language model: slots that cannot be filled,
verdicts ending a resolution without an instance, and repairs used up.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any

from llm_reasoner.exceptions import LLMReasonerError

if TYPE_CHECKING:
    from llm_reasoner.resolver.rejections import Rejection


# %% slots that cannot be filled
@dataclass(kw_only=True)
class ReferentSlotHasNoDomain(LLMReasonerError):
    """
    A slot asks for an individual, and the query gives it nothing to choose from.

    A model generates values; it never invents individuals.
    """

    slot_path: str
    """
    The access path of the slot.
    """

    type_name: str
    """
    The name of the type the slot declares.
    """

    def error_message(self) -> str:
        return (
            f"the slot {self.slot_path} asks for an individual of type "
            f"{self.type_name}, and the query gives it no candidates"
        )

    def suggest_correction(self) -> str:
        return (
            f"write the slot as variable({self.type_name}) to choose among every "
            f"instance krrood knows, or as variable({self.type_name}, domain) to give "
            "the candidates"
        )


@dataclass(kw_only=True)
class NoCandidateReferents(LLMReasonerError):
    """
    A slot asks for an individual, and none of its type exists to choose from.
    """

    slot_path: str
    """
    The access path of the slot.
    """

    type_name: str
    """
    The name of the type the slot declares.
    """

    def error_message(self) -> str:
        return (
            f"the slot {self.slot_path} has no candidates: no individual of type "
            f"{self.type_name} exists"
        )

    def suggest_correction(self) -> str:
        return (
            "create an individual of that type before resolving, or give the slot a "
            "domain that is not empty"
        )


# %% verdicts
@dataclass(kw_only=True)
class NoFittingReferent(LLMReasonerError):
    """
    The model's verdict that no candidate of a slot is what the request asks for.
    """

    slot_path: str
    """
    The access path of the slot.
    """

    reason: str
    """
    Why none fits, as the model states it.
    """

    def error_message(self) -> str:
        return f"no candidate fits the slot {self.slot_path}: {self.reason}"

    def suggest_correction(self) -> str:
        return "give the slot candidates among which one fits, or relax the request"


@dataclass(kw_only=True)
class AmbiguousReferent(LLMReasonerError):
    """
    The model's verdict that several candidates of a slot fit equally.
    """

    slot_path: str
    """
    The access path of the slot.
    """

    candidates: list[Any]
    """
    The candidates that fit equally.
    """

    reason: str
    """
    Why none is preferred, as the model states it.
    """

    def error_message(self) -> str:
        return (
            f"{len(self.candidates)} candidates fit the slot {self.slot_path} "
            f"equally: {self.reason}"
        )

    def suggest_correction(self) -> str:
        return "state in the request, or in its task, what prefers one of them"


@dataclass(kw_only=True)
class UnsatisfiableRequest(LLMReasonerError):
    """
    The model's verdict that the request's conditions cannot all hold together.
    """

    reason: str
    """
    Why they cannot, as the model states it.
    """

    def error_message(self) -> str:
        return f"the request's conditions cannot all hold: {self.reason}"

    def suggest_correction(self) -> str:
        return "relax or remove one of the conditions that exclude each other"


# %% repairs
@dataclass(kw_only=True)
class RepairBudgetExhausted(LLMReasonerError):
    """
    Every answer, repairs included, was refused.
    """

    attempts: int
    """
    How many answers were asked for in total.
    """

    last_rejection: Rejection
    """
    Why the last answer was refused.
    """

    def error_message(self) -> str:
        return (
            f"gave up after {self.attempts} refused answers; the last was refused as "
            f"{type(self.last_rejection).__name__}: {self.last_rejection.details()}"
        )

    def suggest_correction(self) -> str:
        return "allow more repairs, or loosen the conditions no answer met"
