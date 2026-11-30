"""
The errors of the inner world.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)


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


# %% phases
@dataclass(kw_only=True)
class PhasesWithoutOrder(LLMReasonerError):
    """
    The kinds of phase of an action do not form one chain of events.
    """

    kinds: list[PhaseKind]
    """
    The kinds of phase.
    """

    def error_message(self) -> str:
        return (
            f"the kinds of phase {[kind.name for kind in self.kinds]} do not form one "
            "chain in which each begins at the event the one before it ends at"
        )

    def suggest_correction(self) -> str:
        return (
            "state in the ontology, with pt:beginningEventKind and pt:endingEventKind, "
            "events that chain the kinds of phase of the action one after another"
        )
