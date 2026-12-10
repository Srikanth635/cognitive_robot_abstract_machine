"""
What a model expects a trial to show before it runs: a quantity an action of the trial
reports, compared with a value, and whether what the trial reported met it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any, Self


# %% names
class ExpectationKey(StrEnum):
    """
    The keys of an expectation as a model states it and as it is told back.
    """

    ACTION = "action"
    """
    The position of the action in its trial, counted from 1.
    """

    QUANTITY = "quantity"
    """
    Where in the action's result the value stands.
    """

    COMPARISON = "comparison"
    """
    How the reported value is compared with the expected one.
    """

    VALUE = "value"
    """
    The value expected.
    """

    REPORTED = "reported"
    """
    Whether the action reported a number or a truth value for the quantity.
    """

    REPORTED_VALUE = "reported_value"
    """
    The value the action reported.
    """

    MET = "met"
    """
    Whether the reported value compares with the expected one as stated.
    """


class Comparison(StrEnum):
    """
    The ways a reported value is compared with an expected one.
    """

    AT_LEAST = "at_least"
    """
    The reported value is the expected one or larger.
    """

    AT_MOST = "at_most"
    """
    The reported value is the expected one or smaller.
    """

    EQUALS = "equals"
    """
    The reported value is the expected one.
    """

    def holds(self, *, reported: float | bool, expected: float | bool) -> bool:
        """
        :param reported: The value an action reported.
        :param expected: The value expected of it.
        :return: Whether the reported value compares with the expected one this way.
        """
        if self is Comparison.AT_LEAST:
            return reported >= expected
        if self is Comparison.AT_MOST:
            return reported <= expected
        return reported == expected


# %% an expectation
@dataclass(frozen=True, kw_only=True)
class Expectation:
    """
    What a model expects one action of a trial to report, stated before the trial runs.
    """

    action_position: int
    """
    The position of the action in its trial, counted from 1.
    """

    quantity: str
    """
    Where in the action's result the value stands: the keys leading to it, joined by
    :attr:`key_separator`.
    """

    comparison: Comparison
    """
    How the reported value is compared with :attr:`value`.
    """

    value: float | bool
    """
    The value expected.
    """

    @classproperty
    def key_separator(cls) -> str:
        """
        What joins the keys leading to a quantity.
        """
        return "."

    @classmethod
    def from_json(cls, *, stated: Mapping[str, Any]) -> Self:
        """
        :param stated: An expectation as a model states it.
        :return: The expectation.
        """
        return cls(
            action_position=stated[ExpectationKey.ACTION],
            quantity=stated[ExpectationKey.QUANTITY],
            comparison=Comparison(stated[ExpectationKey.COMPARISON]),
            value=stated[ExpectationKey.VALUE],
        )

    def checked_against(
        self, *, action_results: list[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """
        :param action_results: What each action of the trial that ran reported, in the
            order they ran.
        :return: The expectation as a model is told it after the trial: as stated, with
            whether the action reported the quantity and, if so, the value reported and
            whether it met the expectation.
        """
        told = {
            ExpectationKey.ACTION: self.action_position,
            ExpectationKey.QUANTITY: self.quantity,
            ExpectationKey.COMPARISON: self.comparison,
            ExpectationKey.VALUE: self.value,
        }
        reported = self._reported_value(action_results=action_results)
        told[ExpectationKey.REPORTED] = reported is not None
        if reported is not None:
            told[ExpectationKey.REPORTED_VALUE] = reported
            told[ExpectationKey.MET] = self.comparison.holds(
                reported=reported, expected=self.value
            )
        return told

    def _reported_value(
        self, *, action_results: list[Mapping[str, Any]]
    ) -> float | bool | None:
        """
        :return: The number or truth value the action reported for the quantity;
            ``None`` when the action did not run, or reported none there.
        """
        if self.action_position > len(action_results):
            return None
        found: Any = action_results[self.action_position - 1]
        for key in self.quantity.split(self.key_separator):
            if not isinstance(found, Mapping) or key not in found:
                return None
            found = found[key]
        if not isinstance(found, (bool, int, float)):
            return None
        return found
