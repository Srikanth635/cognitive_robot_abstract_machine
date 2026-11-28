"""
The errors of asking a language model for its next turn.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% turns a model did not finish
@dataclass(kw_only=True)
class ModelRefusedToAnswer(LLMReasonerError):
    """
    A model declined a request, so it took no turn.
    """

    model: str
    """
    The model asked.
    """

    category: str | None
    """
    What kind of request the service says it declined, when it says.
    """

    explanation: str | None
    """
    What the service says of the refusal, when it says anything.
    """

    def error_message(self) -> str:
        stated = self.explanation or self.category or "no reason was given"
        return f"the model {self.model} declined the request: {stated}"

    def suggest_correction(self) -> str:
        return (
            "word the question or the agent's role so that it cannot be taken for "
            "what the model declines, or ask another model"
        )


@dataclass(kw_only=True)
class ModelTurnTruncated(LLMReasonerError):
    """
    A model's turn was cut off at the most tokens it was allowed to write.
    """

    model: str
    """
    The model asked.
    """

    max_tokens: int
    """
    The most tokens the turn was allowed.
    """

    def error_message(self) -> str:
        return (
            f"the turn of the model {self.model} was cut off at {self.max_tokens} "
            "tokens"
        )

    def suggest_correction(self) -> str:
        return "allow the client more tokens for one turn"
