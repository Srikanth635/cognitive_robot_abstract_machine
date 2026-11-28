"""
How the candidates of a slot are named to the model and how its answer names one: by an
integer token into the listed candidates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from llm_reasoner.prompt_structure import PromptRule
from llm_reasoner.resolver.context import ReprCandidateRenderer
from llm_reasoner.resolver.exceptions import AmbiguousReferent, NoFittingReferent
from llm_reasoner.resolver.prompt_format import (
    AcceptedType,
    AcceptKey,
    CandidateKey,
    CandidateReference,
    RuleName,
    SlotKey,
)
from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.resolver.rejections import SlotValueRejected


# %% answer keys
class ReferentAnswerKey(StrEnum):
    """
    The keys of the answers a slot with candidates takes besides a single candidate.
    """

    NO_FITTING_CANDIDATE = "no_fitting_candidate"
    """
    Says that no candidate is what the request asks for, and why.
    """

    EQUALLY_FITTING = "equally_fitting"
    """
    Names the candidates that fit equally when nothing in the request prefers one.
    """

    WHY = "why"
    """
    Says why none of the equally fitting candidates is preferred.
    """


# %% naming by token
@dataclass(frozen=True, kw_only=True)
class IntegerTokens:
    """
    Lists every candidate of a slot under an integer token and reads an answer for the
    slot: a candidate, or the verdict that none fits or that several fit equally.
    """

    renderer: ReprCandidateRenderer = field(default_factory=ReprCandidateRenderer)
    """
    Describes each listed candidate.
    """

    # %% what the model is told
    @classproperty
    def answer_rule(cls) -> PromptRule:
        """
        The rule telling the model how to answer a slot asking for an individual.
        """
        return PromptRule(
            name=RuleName.REFERENT_SLOT,
            text=f'a slot whose "{SlotKey.ACCEPTS}" {AcceptKey.HOLDS} '
            f'"{CandidateReference.TOKEN}" takes the "{CandidateKey.TOKEN}" of one of '
            f'its "{CandidateKey.LISTED}" candidates, as a JSON {AcceptedType.NUMBER}.',
        )

    @classproperty
    def no_fitting_candidate_rule(cls) -> PromptRule:
        """
        The rule letting the model say that no candidate fits.
        """
        return PromptRule(
            name=RuleName.NO_FITTING_CANDIDATE,
            text=f'when no candidate of a slot with "{SlotKey.CANDIDATES}" is what the '
            "request asks for, or none can do what the slot is for in this object, "
            "answer the slot with "
            f'{{"{ReferentAnswerKey.NO_FITTING_CANDIDATE}": "<why none fits>"}} '
            "instead of a near miss.",
        )

    @classproperty
    def equally_fitting_rule(cls) -> PromptRule:
        """
        The rule letting the model say that several candidates fit equally.
        """
        return PromptRule(
            name=RuleName.EQUALLY_FITTING,
            text=f'when several "{SlotKey.CANDIDATES}" of a slot fit equally and '
            "nothing in the request prefers one, answer the slot with "
            f'{{"{ReferentAnswerKey.EQUALLY_FITTING}": [<each of them, as '
            f'"{SlotKey.ACCEPTS}" names one>], "{ReferentAnswerKey.WHY}": "<why none '
            'is preferred>"} instead of picking.',
        )

    @classproperty
    def accepted(cls) -> dict[str, Any]:
        """
        What a slot with candidates is answered with: the JSON type of the value and
        what it names.
        """
        return {
            AcceptKey.TYPE: AcceptedType.NUMBER,
            AcceptKey.HOLDS: CandidateReference.TOKEN,
        }

    def listed_candidates(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: A slot that chooses among candidates.
        :return: Its candidates as data: how many there are, and each under its token
            with its description.
        """
        return {
            CandidateKey.COUNT: len(slot.candidates),
            CandidateKey.LISTED: [
                {
                    CandidateKey.TOKEN: token,
                    CandidateKey.DESCRIPTION: self.renderer.render(
                        candidate=candidate
                    ).splitlines(),
                }
                for token, candidate in enumerate(slot.candidates)
            ],
        }

    # %% what the model answers
    def rejection(self, *, slot: Slot, value: Any) -> SlotValueRejected | None:
        """
        :param slot: A slot that chooses among candidates.
        :param value: What an answer gives for it.
        :return: Why the value is refused, or ``None`` when it names a candidate or
            states a verdict.
        """
        if not isinstance(value, Mapping):
            return self._token_rejection(slot=slot, value=value)
        if isinstance(value.get(ReferentAnswerKey.NO_FITTING_CANDIDATE), str):
            return None
        named = value.get(ReferentAnswerKey.EQUALLY_FITTING)
        if not isinstance(named, list) or len(named) < 2:
            return SlotValueRejected(
                slot_path=slot.path,
                value=value,
                reason="Expected a candidate, a verdict that none fits, or at least "
                "two equally fitting candidates.",
            )
        rejections = [self._token_rejection(slot=slot, value=token) for token in named]
        return next(
            (rejection for rejection in rejections if rejection is not None), None
        )

    def chosen_candidate(self, *, slot: Slot, value: Any) -> Any:
        """
        :param slot: A slot that chooses among candidates.
        :param value: What an answer gives for it, which :meth:`rejection` does not
            refuse.
        :return: The candidate the value names.
        :raises NoFittingReferent: When the value says that no candidate fits.
        :raises AmbiguousReferent: When the value names candidates fitting equally.
        """
        if not isinstance(value, Mapping):
            return slot.candidates[value]
        if ReferentAnswerKey.NO_FITTING_CANDIDATE in value:
            raise NoFittingReferent(
                slot_path=slot.path,
                reason=value[ReferentAnswerKey.NO_FITTING_CANDIDATE],
            )
        raise AmbiguousReferent(
            slot_path=slot.path,
            candidates=[
                slot.candidates[token]
                for token in value[ReferentAnswerKey.EQUALLY_FITTING]
            ],
            reason=str(value.get(ReferentAnswerKey.WHY, "")),
        )

    @staticmethod
    def _token_rejection(*, slot: Slot, value: Any) -> SlotValueRejected | None:
        """
        :param slot: A slot that chooses among candidates.
        :param value: What an answer gives for one candidate.
        :return: Why the value is no token of the slot's candidates, or ``None`` when
            it is one.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            return SlotValueRejected(
                slot_path=slot.path,
                value=value,
                reason="Expected an integer candidate token.",
            )
        if not 0 <= value < len(slot.candidates):
            return SlotValueRejected(
                slot_path=slot.path,
                value=value,
                reason=f"Token out of range; expected 0..{len(slot.candidates) - 1}.",
            )
        return None
