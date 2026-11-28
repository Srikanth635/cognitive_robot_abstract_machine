"""
Reading a model's answer: each element becomes the values of the open slots, or the
answer is refused with the reason.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.resolver.exceptions import UnsatisfiableRequest
from llm_reasoner.resolver.prompts import PromptBuilder, RequestAnswerKey
from llm_reasoner.resolver.referents import IntegerTokens
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.resolver.rejections import (
    AnswerMalformed,
    MalformedAnswerReason,
    MissingSlotInResponse,
    Rejection,
    SlotValueRejected,
    UnknownSlotInResponse,
)


# %% decoded answers
@dataclass(frozen=True, kw_only=True)
class DecodedElement:
    """
    One element of an answer, decoded and checked.
    """

    assignment: dict[str, Any]
    """
    The values for the open slots, by access path.
    """

    why: str
    """
    The model's explanation of the element.
    """


# %% decoding
@dataclass(kw_only=True)
class AnswerDecoder:
    """
    Reads the answers to one request against the slots the request asked for.
    """

    open_slots: list[Slot]
    """
    The slots the model was asked to fill.
    """

    referent_naming: IntegerTokens = field(default_factory=IntegerTokens)
    """
    How the candidates of slots were named to the model.
    """

    def decode(self, *, answer: Any) -> list[DecodedElement] | Rejection:
        """
        :param answer: The model's answer, as parsed JSON data.
        :return: One decoded element per element of the answer, or why the answer is
            refused.
        :raises UnsatisfiableRequest: When the answer says the request's conditions
            cannot all hold.
        """
        if not isinstance(answer, list) or not answer:
            return AnswerMalformed(reason=MalformedAnswerReason.NOT_A_FILLED_ARRAY)
        decoded: list[DecodedElement] = []
        for element in answer:
            rejection = self._element_rejection(element=element)
            if rejection is not None:
                return rejection
            decoded.append(self._decoded_element(element=element))
        return decoded

    # %% elements
    def _element_rejection(self, *, element: Any) -> Rejection | None:
        """
        :param element: One element of an answer.
        :return: Why the element is refused, or ``None`` when it answers every slot
            with a value the slot accepts, or speaks for the whole request.
        """
        if not isinstance(element, dict):
            return AnswerMalformed(reason=MalformedAnswerReason.ELEMENT_NOT_AN_OBJECT)
        if RequestAnswerKey.UNSATISFIABLE in element:
            return None
        known_paths = [slot.path for slot in self.open_slots]
        for key in element:
            if key not in known_paths and key != RequestAnswerKey.WHY:
                return UnknownSlotInResponse(slot_path=key, known_paths=known_paths)
        for slot in self.open_slots:
            if slot.path not in element:
                return MissingSlotInResponse(slot_path=slot.path)
            rejection = self._value_rejection(slot=slot, value=element[slot.path])
            if rejection is not None:
                return rejection
        return None

    def _decoded_element(self, *, element: dict[str, Any]) -> DecodedElement:
        """
        :param element: An element :meth:`_element_rejection` does not refuse.
        :return: The element with every slot's value decoded.
        :raises UnsatisfiableRequest: When the element says the request's conditions
            cannot all hold.
        """
        if RequestAnswerKey.UNSATISFIABLE in element:
            raise UnsatisfiableRequest(
                reason=str(element[RequestAnswerKey.UNSATISFIABLE])
            )
        return DecodedElement(
            assignment={
                slot.path: self._decoded_value(slot=slot, value=element[slot.path])
                for slot in self.open_slots
            },
            why=str(element.get(RequestAnswerKey.WHY, "")),
        )

    # %% values
    def _value_rejection(self, *, slot: Slot, value: Any) -> SlotValueRejected | None:
        """
        :param slot: The slot a value is offered for.
        :param value: The offered JSON value.
        :return: Why the slot does not accept the value, or ``None`` when it does.
        """
        if value is None and slot.may_be_empty:
            return None
        if slot.selects_a_candidate:
            return self.referent_naming.rejection(slot=slot, value=value)
        if self._fitting_type(slot=slot, value=value) is not None:
            return None
        accepted = PromptBuilder(referent_naming=self.referent_naming).accepted_answers(
            slot=slot
        )
        return SlotValueRejected(
            slot_path=slot.path,
            value=value,
            reason=f"Expected {json.dumps(accepted)}.",
        )

    def _decoded_value(self, *, slot: Slot, value: Any) -> Any:
        """
        :param slot: The slot a value is offered for.
        :param value: A JSON value :meth:`_value_rejection` does not refuse.
        :return: The value in the slot's declared type: nothing for a slot left empty,
            the candidate a token names, or the value as the first type of the slot
            that takes it.
        """
        if value is None and slot.may_be_empty:
            return None
        if slot.selects_a_candidate:
            return self.referent_naming.chosen_candidate(slot=slot, value=value)
        fitting_type = self._fitting_type(slot=slot, value=value)
        if not issubclass(fitting_type, enum.Enum):
            return fitting_type(value)
        members_by_name = {member.name: member for member in fitting_type}
        if value in members_by_name:
            return members_by_name[value]
        return fitting_type(value)

    def _fitting_type(self, *, slot: Slot, value: Any) -> type | None:
        """
        :param slot: A slot whose value is generated.
        :param value: An offered JSON value.
        :return: The first type the slot declares that the value can become, or
            ``None`` when it can become none of them.
        """
        return next(
            (
                value_type
                for value_type in slot.decodable_types
                if self._can_become(value=value, value_type=value_type)
            ),
            None,
        )

    @staticmethod
    def _can_become(*, value: Any, value_type: type) -> bool:
        """
        :param value: An offered JSON value.
        :param value_type: One type a slot declares.
        :return: Whether the value can become a value of that type: an enum member by
            its name or value, a number never by a boolean.
        """
        if issubclass(value_type, enum.Enum):
            return any(value in (member.name, member.value) for member in value_type)
        if value_type is bool:
            return isinstance(value, bool)
        if value_type in (int, float):
            return not isinstance(value, bool) and isinstance(value, (int, float))
        if value_type is str:
            return isinstance(value, str)
        return False
