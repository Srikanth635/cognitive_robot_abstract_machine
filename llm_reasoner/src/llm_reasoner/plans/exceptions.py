"""
The errors of the plans.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% transports
@dataclass(kw_only=True)
class StepNotBringingOneThing(LLMReasonerError):
    """
    A transport was asked for a step that does not bring exactly one thing.
    """

    step_name: str
    """
    The name of the step.
    """

    slot_keys: tuple[str, ...]
    """
    The keys of the open slots the step brings things for.
    """

    def error_message(self) -> str:
        return (
            f"the step '{self.step_name}' brings things for {len(self.slot_keys)} "
            f"slots ({', '.join(self.slot_keys) or 'none'}), and a transport carries "
            "one thing"
        )

    def suggest_correction(self) -> str:
        return "ask for a transport of a step that brings one thing"
