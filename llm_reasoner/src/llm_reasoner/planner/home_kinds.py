"""
The kinds of thing one home holds, as an activity is matched against them, and the check
that what a model states of the home names only what the home holds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.fragment_decoder import StatedFragments
from llm_reasoner.general_knowledge.description.slice_judge import FragmentCheck
from llm_reasoner.ontology.representation.rdf import HypothesisNamespace
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    SlotOverride,
)
from llm_reasoner.ontology.vocabulary.terms import ConceptReference


# %% what a home holds
@dataclass(frozen=True, kw_only=True)
class HomeKinds:
    """
    The kinds of thing one home holds, each with how many things of it there are.
    """

    count_by_kind: Mapping[str, int]
    """
    How many things the home holds of a kind, by the name the home gives the kind.
    """

    @staticmethod
    def concept(*, kind: str) -> ConceptReference:
        """
        :param kind: The name the home gives a kind.
        :return: The kind as a concept, as a statement about the home names it.
        """
        return ConceptReference(iri=HypothesisNamespace.CONCEPTS + kind)

    @staticmethod
    def kind_name(*, concept: ConceptReference) -> str:
        """
        :param concept: A concept a statement about a home names a kind by.
        :return: The name the home gives the kind.
        """
        return concept.iri.removeprefix(HypothesisNamespace.CONCEPTS)

    def holds(self, *, concept: ConceptReference) -> bool:
        """
        :param concept: A concept a statement names.
        :return: Whether the concept is a kind the home holds a thing of.
        """
        kind = self.kind_name(concept=concept)
        return (
            concept == self.concept(kind=kind) and self.count_by_kind.get(kind, 0) > 0
        )

    def worded(self) -> str:
        """
        :return: The kinds as lines of text, one kind with its count to a line, in the
            order of the kinds' names.
        """
        return "\n".join(
            f"- {kind}: {count}" for kind, count in sorted(self.count_by_kind.items())
        )


# %% the check against the home
@dataclass(kw_only=True)
class HomeKindCheck(FragmentCheck):
    """
    Checks what a statement says fills the slots of an activity in one home: every kind
    it names is one the home holds, and every override says what fills its slot and why.
    """

    kinds: HomeKinds
    """
    What the home holds.
    """

    def problems(self, *, decoded: StatedFragments) -> list[str]:
        return [
            f"fragment '{decoded.identifiers[id(override)]}': {problem}"
            for override in decoded.fragments
            if isinstance(override, SlotOverride)
            for problem in self._override_problems(override=override)
        ]

    def _override_problems(self, *, override: SlotOverride) -> list[str]:
        """
        :param override: An override a statement about the home holds.
        :return: Everything wrong with it, in words.
        """
        problems = [
            f"this home holds nothing of the kind {replacement}; name a kind listed "
            "for the home exactly as it is listed, or state that nothing is assumed "
            "for the slot"
            for replacement in override.replacement_entity
            if not (
                isinstance(replacement, ConceptReference)
                and self.kinds.holds(concept=replacement)
            )
        ]
        if not override.replacement_entity and not override.suppress_default:
            problems.append(
                "it names no kind that fills the slot in this home and does not state "
                "that nothing is assumed for the slot; state one of the two"
            )
        if override.replacement_entity and override.suppress_default:
            problems.append(
                "it names a kind that fills the slot and states that nothing is "
                "assumed for the slot; state only one of the two"
            )
        if not override.override_reason:
            problems.append("it gives no reason; state why in one sentence")
        return problems
