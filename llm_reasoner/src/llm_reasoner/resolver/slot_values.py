"""
Reading a value offered for a slot: whether the slot accepts it, and the value in the
slot's own type.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any

from llm_reasoner.resolver.reflection import Slot, SlotKind
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.world.naming import HandleRegistry


# %% values that are generated
@dataclass(frozen=True, kw_only=True)
class GeneratedValue:
    """
    A JSON value offered for a slot whose value is generated rather than chosen among
    candidates.
    """

    slot: Slot
    """
    The slot the value is offered for.
    """

    offered: Any
    """
    The JSON value offered.
    """

    @property
    def fitting_type(self) -> type | None:
        """
        The first type the slot declares that the value can become, or ``None`` when it
        can become none of them.
        """
        return next(
            (
                value_type
                for value_type in self.slot.decodable_types
                if self._can_become(value_type=value_type)
            ),
            None,
        )

    def decode(self) -> Any:
        """
        :return: The value as the first type of the slot that takes it, an enum member
            by its name or its value. The value has to fit one of the slot's types.
        """
        fitting_type = self.fitting_type
        if not issubclass(fitting_type, enum.Enum):
            return fitting_type(self.offered)
        members_by_name = {member.name: member for member in fitting_type}
        if self.offered in members_by_name:
            return members_by_name[self.offered]
        return fitting_type(self.offered)

    def _can_become(self, *, value_type: type) -> bool:
        """
        :param value_type: One type the slot declares.
        :return: Whether the value can become a value of that type: an enum member by
            its name or value, a number never by a boolean.
        """
        if issubclass(value_type, enum.Enum):
            return any(
                self.offered in (member.name, member.value) for member in value_type
            )
        if value_type is bool:
            return isinstance(self.offered, bool)
        if value_type in (int, float):
            return not isinstance(self.offered, bool) and isinstance(
                self.offered, (int, float)
            )
        if value_type is str:
            return isinstance(self.offered, str)
        return False


# %% values a sub-agent's finding states
class SlotValueProblem(StrEnum):
    """
    Why a slot does not accept a value a finding states, as the model is told.
    """

    NOT_A_HANDLE = "Expected the handle of an individual, as a sub-agent gave it."
    """
    A slot asking for an individual is given something that is no handle.
    """

    HANDLE_NAMES_NO_INDIVIDUAL = (
        "The handle names no individual of the sub-agent the finding came from."
    )
    """
    The handle was never given out by that sub-agent, or its individual is gone.
    """

    NOT_A_CANDIDATE = "The individual is not one the query lets the slot take."
    """
    The handle names an individual outside the slot's candidates.
    """

    NOT_A_KIND = "Expected the name of one of the kinds the slot accepts."
    """
    A slot asking for a kind is given something that names none of its kinds.
    """

    NOT_OF_THE_SLOTS_TYPE = "The value is not of a type the slot accepts."
    """
    A slot asking for a value is given one of another type.
    """


@dataclass(frozen=True, kw_only=True)
class OfferedSlotValue(ABC):
    """
    A value a finding offers for a slot.
    """

    slot: Slot
    """
    The slot the value is offered for.
    """

    offered: Any
    """
    The value as the finding states it.
    """

    @abstractmethod
    def rejection(self) -> SlotValueRejected | None:
        """
        :return: Why the slot does not accept the value, or ``None`` when it does.
        """

    @abstractmethod
    def decode(self) -> Any:
        """
        :return: The value in the slot's own type. The slot has to accept the value.
        """


@dataclass(frozen=True, kw_only=True)
class StatedSlotValue(OfferedSlotValue):
    """
    A value a sub-agent's finding states, offered for a slot: the handle of an
    individual, the name of a kind, or a plain value.
    """

    handles: HandleRegistry
    """
    Names the individuals of the sub-agent the finding came from.
    """

    def rejection(self) -> SlotValueRejected | None:
        problem = self._problem()
        if problem is None:
            return None
        return SlotValueRejected(
            slot_path=self.slot.path, value=self.offered, reason=problem
        )

    def decode(self) -> Any:
        if self.slot.kind is SlotKind.REFERENT:
            return self.handles.individual_of(handle=self.offered)
        if self.slot.kind is SlotKind.SORTAL:
            return self._kinds_by_name()[self.offered]
        return GeneratedValue(slot=self.slot, offered=self.offered).decode()

    def _problem(self) -> SlotValueProblem | None:
        """
        :return: What is wrong with the value for the slot, or ``None`` when nothing is.
        """
        if self.slot.kind is SlotKind.REFERENT:
            return self._handle_problem()
        if self.slot.kind is SlotKind.SORTAL:
            names_a_kind = (
                isinstance(self.offered, str) and self.offered in self._kinds_by_name()
            )
            return None if names_a_kind else SlotValueProblem.NOT_A_KIND
        if GeneratedValue(slot=self.slot, offered=self.offered).fitting_type is None:
            return SlotValueProblem.NOT_OF_THE_SLOTS_TYPE
        return None

    def _handle_problem(self) -> SlotValueProblem | None:
        """
        :return: Why the value is no handle of one of the slot's candidates, or ``None``
            when it is one.
        """
        if not isinstance(self.offered, str):
            return SlotValueProblem.NOT_A_HANDLE
        if self.handles.naming_error(handle=self.offered) is not None:
            return SlotValueProblem.HANDLE_NAMES_NO_INDIVIDUAL
        individual = self.handles.individual_of(handle=self.offered)
        if not any(individual is candidate for candidate in self.slot.candidates):
            return SlotValueProblem.NOT_A_CANDIDATE
        return None

    def _kinds_by_name(self) -> dict[str, type]:
        """
        :return: The kinds a slot asking for a kind chooses from, by their names.
        """
        return {kind.__name__: kind for kind in self.slot.candidates}
