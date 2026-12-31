"""
What can go wrong when the world is asked.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from kr_systems.knowledge_core import KnowledgeError
from krrood.exceptions import DataclassException
from typing_extensions import Any


@dataclass(kw_only=True)
class WorldAgentError(KnowledgeError, DataclassException, ABC):
    """
    Something is wrong with what somebody asked of the world.
    """


@dataclass(kw_only=True)
class AskedAboutAnotherWorld(WorldAgentError):
    """
    Raised when something in a question belongs to another world than the agent's, such
    as a copy in which Coraplex tries something.
    """

    stranger: Any
    """
    What belongs to the other world.
    """

    def error_message(self) -> str:
        return f"{self.stranger.name} belongs to another world than the one asked."

    def suggest_correction(self) -> str:
        return "Ask with the objects of this world, or make an agent for the other."


@dataclass(kw_only=True)
class SurfaceNotPrepared(WorldAgentError):
    """
    Raised when free places are wanted on a surface that nobody has worked out yet.

    The digital twin would add it to the world then, and asking changes nothing.
    """

    surface_name: str
    """
    The name of the surface.
    """

    def error_message(self) -> str:
        return f"Nobody has worked out yet where on {self.surface_name} things stand."

    def suggest_correction(self) -> str:
        return (
            "Call prepare() of the agent when a step begins, before anything is asked."
        )


@dataclass(kw_only=True)
class NotThereBefore(WorldAgentError):
    """
    Raised when something is compared with a moment at which it did not exist.
    """

    thing_name: str
    """
    The name of the thing.
    """

    def error_message(self) -> str:
        return f"{self.thing_name} was not there when the world was looked at before."

    def suggest_correction(self) -> str:
        return "Compare it with a later moment."


@dataclass(kw_only=True)
class AskingChangedTheWorld(WorldAgentError):
    """
    Raised when the version of the world is another one after a question than before.
    """

    question: Any
    """
    What was asked.
    """

    def error_message(self) -> str:
        return f"The world changed while it was asked {type(self.question).__name__}."

    def suggest_correction(self) -> str:
        return "Do whatever changes it in prepare(), and ask while nothing moves."
