"""
The errors of naming the individuals of a world and of asking facts about them.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from llm_reasoner.exceptions import LLMReasonerError

if TYPE_CHECKING:
    from llm_reasoner.world.facts import WorldFact
    from llm_reasoner.world.statements import ContainedMaterial


# %% handles
@dataclass(kw_only=True)
class UnknownHandle(LLMReasonerError):
    """
    A handle was asked about that no individual was ever given.
    """

    handle: str
    """
    The handle asked about.
    """

    kind_name: str | None = None
    """
    The kind the handle is written for, when it is written as handles are.
    """

    def error_message(self) -> str:
        return f"no individual was ever given the handle {self.handle}"

    def suggest_correction(self) -> str:
        if self.kind_name is None:
            return "use a handle that an answer naming individuals gave out"
        return (
            f"ask for the individuals of the kind {self.kind_name} first; the answer "
            "gives out their handles"
        )


@dataclass(kw_only=True)
class ExpiredHandle(LLMReasonerError):
    """
    A handle was asked about whose individual no longer exists.
    """

    handle: str
    """
    The handle asked about.
    """

    def error_message(self) -> str:
        return f"the individual the handle {self.handle} named no longer exists"

    def suggest_correction(self) -> str:
        return "ask again for the individuals of its kind, which the world may have changed"


# %% facts
@dataclass(kw_only=True)
class FactNotKnown(LLMReasonerError):
    """
    A fact was asked about an individual that neither the world model nor the scene
    gives.
    """

    handle: str
    """
    The handle of the individual asked about.
    """

    fact: WorldFact
    """
    The fact asked for.
    """

    def error_message(self) -> str:
        return f"the {self.fact} of {self.handle} is not known"

    def suggest_correction(self) -> str:
        return (
            "state the fact with the scene, or ask only for the facts the world model "
            "holds of the individual"
        )


# %% statements of a scene
@dataclass(kw_only=True)
class FillShareOutOfRange(LLMReasonerError):
    """
    A container was stated to be filled to a share outside its capacity.
    """

    fill_share: float
    """
    The share stated.
    """

    def error_message(self) -> str:
        return f"a container cannot be filled to the share {self.fill_share}"

    def suggest_correction(self) -> str:
        return "state a share from 0 for empty to 1 for filled to its capacity"


@dataclass(kw_only=True)
class ContentsStatedTwice(LLMReasonerError):
    """
    The contents of one container were stated more than once.
    """

    statements: list[ContainedMaterial]
    """
    The statements about the one container.
    """

    def error_message(self) -> str:
        materials = ", ".join(statement.material for statement in self.statements)
        return f"one container is stated to hold {materials}, each in its own statement"

    def suggest_correction(self) -> str:
        return "state the contents of a container once"
