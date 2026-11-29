"""
The errors of the inner world.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% the mirror
@dataclass(kw_only=True)
class MirrorIsStopped(LLMReasonerError):
    """
    A mirror that was stopped was asked to simulate.
    """

    def error_message(self) -> str:
        return "the mirror of the believed world was stopped, so it simulates nothing"

    def suggest_correction(self) -> str:
        return "ask before stopping the mirror, or mirror the believed world anew"
