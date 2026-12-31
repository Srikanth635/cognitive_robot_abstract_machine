"""
What can go wrong in the backend.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class SeveralActionsInOne(DataclassException):
    """
    Raised if one statement leaves more than one action open that has to be decided.
    """

    actions: list[str]
    """
    The names of the actions.
    """

    def error_message(self) -> str:
        return f"One statement leaves several actions open: {', '.join(self.actions)}."

    def suggest_correction(self) -> str:
        return "Write each of them as a statement of its own, one after the other."
