"""
Why a model's answer is refused: each rejection is a value the model is shown, as data,
when it is asked again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum

from typing_extensions import Any


# %% the base
@dataclass(frozen=True, kw_only=True)
class Rejection:
    """
    Why an answer was refused. A rejection is returned, never raised: a model answering
    wrongly is expected, and asking again may fix it.
    """

    def details(self) -> dict[str, Any]:
        """
        :return: What the rejection found, as the data a repair shows the model.
        """
        return asdict(self)


# %% the answer as a whole
class MalformedAnswerReason(StrEnum):
    """
    The ways an answer can miss the shape every answer has.
    """

    NOT_A_FILLED_ARRAY = "Expected a non-empty JSON array."
    """
    The answer is no array, or an array without elements.
    """

    ELEMENT_NOT_AN_OBJECT = "Array elements must be objects."
    """
    An element of the answer is not a JSON object.
    """


@dataclass(frozen=True, kw_only=True)
class AnswerMalformed(Rejection):
    """
    The answer is not an array of objects.
    """

    reason: MalformedAnswerReason
    """
    How the answer misses that shape.
    """


# %% the slots of an element
@dataclass(frozen=True, kw_only=True)
class UnknownSlotInResponse(Rejection):
    """
    An element names a slot the request did not ask for.
    """

    slot_path: str
    """
    The access path the element names.
    """

    known_paths: list[str]
    """
    The access paths the request asked for.
    """


@dataclass(frozen=True, kw_only=True)
class MissingSlotInResponse(Rejection):
    """
    An element leaves a slot unanswered.
    """

    slot_path: str
    """
    The access path that was not answered.
    """


@dataclass(frozen=True, kw_only=True)
class SlotValueRejected(Rejection):
    """
    The value an element gives a slot is not one the slot accepts.
    """

    slot_path: str
    """
    The access path of the slot.
    """

    value: Any
    """
    The value the element gives.
    """

    reason: str
    """
    What the slot accepts instead.
    """


# %% the constructed instances
@dataclass(frozen=True, kw_only=True)
class NoValidCandidates(Rejection):
    """
    None of the instances an answer constructs meets the request's conditions.
    """

    constructed: int
    """
    How many instances the answer constructed.
    """

    broken_conditions: list[str]
    """
    The conditions none of them meets, each in English.
    """
