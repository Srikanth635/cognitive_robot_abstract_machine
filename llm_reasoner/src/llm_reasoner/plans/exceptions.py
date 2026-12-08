"""
The errors of the plans.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% transports
@dataclass(kw_only=True)
class SlotNotBroughtByStep(LLMReasonerError):
    """
    A transport was asked to bring a thing for a slot its step brings nothing for.
    """

    step_name: str
    """
    The name of the step.
    """

    slot_key: str
    """
    The key of the slot the transport was asked for.
    """

    slot_keys_of_step: tuple[str, ...]
    """
    The keys of the open slots the step brings things for.
    """

    def error_message(self) -> str:
        return (
            f"the step '{self.step_name}' brings nothing for the slot "
            f"'{self.slot_key}'; it brings things for "
            f"{', '.join(self.slot_keys_of_step) or 'no slot'}"
        )

    def suggest_correction(self) -> str:
        return "ask for a transport for one of the slots the step brings a thing for"
