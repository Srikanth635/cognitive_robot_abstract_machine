"""
The interface of a language model client and the record of one completion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Any


# %% requests
@dataclass(frozen=True, kw_only=True)
class CompletionRequest:
    """
    What a model is asked in one completion.
    """

    system_prompt: str
    """
    The model's role and the rules it answers by.
    """

    user_prompt: str
    """
    The request itself.
    """

    answer_schema: dict[str, Any]
    """
    The JSON schema the answer follows.
    """


# %% client interface
@dataclass(kw_only=True)
class ModelClient(ABC):
    """
    A client of one language model, whichever way the model is asked.
    """

    @property
    def identity(self) -> str:
        """
        Which model answers, recorded with every exchange.
        """
        return type(self).__name__


@dataclass(kw_only=True)
class LanguageModelClient(ModelClient):
    """
    Asks a language model for one answer, kept minimal so providers stay swappable.
    """

    @abstractmethod
    def complete(self, *, request: CompletionRequest) -> Any:
        """
        :param request: What the model is asked.
        :return: The model's answer as parsed JSON data. Whether it follows the
            request's schema is for the caller to check.
        """


# %% provenance
@dataclass(frozen=True, kw_only=True)
class Exchange:
    """
    One completion, kept so a result can be traced to the prompt that produced it.
    """

    request: CompletionRequest
    """
    What the model was asked.
    """

    answer: Any
    """
    The parsed JSON data the model answered with.
    """

    client_identity: str
    """
    Which model answered, as its client reports it.
    """

    attempt: int
    """
    Which attempt this was, counting repairs from zero.
    """
