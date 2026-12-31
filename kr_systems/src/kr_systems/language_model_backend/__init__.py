"""
A generative backend of KRROOD that fills open actions with what knowledge systems and a
language model decide.
"""

from kr_systems.language_model_backend.backend import LanguageModelBackend
from kr_systems.language_model_backend.exceptions import SeveralActionsInOne
from kr_systems.language_model_backend.values import (
    BackendMemory,
    Basis,
    ResolvedValue,
    Stop,
    StopReason,
)

__all__ = [
    "BackendMemory",
    "Basis",
    "LanguageModelBackend",
    "ResolvedValue",
    "SeveralActionsInOne",
    "Stop",
    "StopReason",
]
