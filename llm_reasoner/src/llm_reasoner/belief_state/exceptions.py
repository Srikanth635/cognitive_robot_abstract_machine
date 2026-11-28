"""
The errors of deriving quantities from the belief state's world.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% container contents
@dataclass(kw_only=True)
class FillFractionOutOfRange(LLMReasonerError):
    """
    A container is said to be filled to a share of its capacity from which nothing can
    flow: empty or less, or more than full.
    """

    fill_fraction: float
    """
    The share of the container's capacity it was said to be filled to.
    """

    def error_message(self) -> str:
        return (
            f"no flow can be derived for a container filled to the fraction "
            f"{self.fill_fraction}"
        )

    def suggest_correction(self) -> str:
        return (
            "state a fill fraction above 0 and up to 1, which is filled to the "
            "container's lowest lip"
        )
