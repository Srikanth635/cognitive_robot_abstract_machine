"""
What the views of a stereotype say of one another about when things hold: the phase
view gives the order of the phases and the event each ends at, and what the causal view,
the failures and the phases' own conditions place in those phases is compared with it.
A disagreement is reported, never refused: each view stays a hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.condition_meaning import (
    ConditionMeaning,
)
from llm_reasoner.general_knowledge.description.failure_queries import FailureQueries
from llm_reasoner.general_knowledge.description.goal_queries import GoalQueries
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseStructure,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% what is reported
class DisagreementKind(StrEnum):
    """
    The ways two views say different things about when something holds.
    """

    CAUSE_NOT_YET_HOLDING = "cause_not_yet_holding"
    """
    A causal link is placed in a phase whose own ending event, or a later one, first
    brings the link's cause about.
    """

    EFFECT_OUTSIDE_ITS_EVENT_PHASE = "effect_outside_its_event_phase"
    """
    A causal link brings about the event a phase ends at, yet is placed in other
    phases only.
    """

    CHAIN_AGAINST_PHASE_ORDER = "chain_against_phase_order"
    """
    A causal link said to lead on to another is placed entirely after it.
    """

    FAILURE_WITHOUT_CAUSE_IN_PHASE = "failure_without_cause_in_phase"
    """
    A failure may occur in phases where no causal link brings about what it is
    recognised by, though one does in other phases.
    """

    CONTRADICTION_WITHIN_PHASE = "contradiction_within_phase"
    """
    Two conditions said to hold on entering or throughout one phase deny each other.
    """


@dataclass(frozen=True, kw_only=True)
class ViewDisagreement:
    """
    One place where two views say different things about when something holds.
    """

    kind: DisagreementKind
    """
    The way the views disagree.
    """

    parts: tuple[DescriptionEntity, ...]
    """
    The fragments saying different things, the one placed wrongly first.
    """

    phases: tuple[PhaseSpecification, ...]
    """
    The phases the disagreement is about; none where it is about an order alone.
    """


# %% the comparison
@dataclass(kw_only=True)
class ViewAgreement:
    """
    Compares what the views of one stereotype say about when things hold.
    """

    stereotype: ActionStereotype
    """
    The stereotype whose views are compared.
    """

    def disagreements(self) -> list[ViewDisagreement]:
        """
        :return: Every disagreement found between the views; none for a stereotype
            stating no phases, which has nothing to place anything in.
        """
        structure = variable(PhaseStructure, domain=self.stereotype.fragments)
        if not list(an(entity(structure)).evaluate()):
            return []
        return [
            *self.causes_not_yet_holding(),
            *self.effects_outside_their_event_phase(),
            *self.chains_against_phase_order(),
            *self.failures_without_cause_in_phase(),
            *self.contradictions_within_phases(),
        ]

    # %% the causal view against the phases
    def causes_not_yet_holding(self) -> list[ViewDisagreement]:
        """
        :return: A disagreement per causal link and phase it is placed in, where the
            link's cause first comes about at that phase's ending event or a later
            one and the phase itself does not say the cause holds.
        """
        positions = self._positions()
        meaning = ConditionMeaning()
        found: list[ViewDisagreement] = []
        for link in self._causal.links():
            establishing = self._phases.boundaries_establishing(
                condition=link.antecedent
            )
            for phase in link.applies_during:
                later = [
                    boundary
                    for boundary in establishing
                    if id(boundary.from_phase) in positions
                    and id(phase) in positions
                    and positions[id(boundary.from_phase)] >= positions[id(phase)]
                ]
                holds_there = any(
                    meaning.says_the_same(first=link.antecedent, second=held)
                    for held in (phase.entry_condition, *phase.invariant_condition)
                    if held is not None
                )
                if later and len(later) == len(establishing) and not holds_there:
                    found.append(
                        ViewDisagreement(
                            kind=DisagreementKind.CAUSE_NOT_YET_HOLDING,
                            parts=(link, later[0]),
                            phases=(phase,),
                        )
                    )
        return found

    def effects_outside_their_event_phase(self) -> list[ViewDisagreement]:
        """
        :return: A disagreement per causal link that brings about the event phases
            end at and is placed in none of those phases.
        """
        found: list[ViewDisagreement] = []
        for link in self._causal.links():
            ending_there = self._phases.boundaries_establishing(
                condition=link.consequent
            )
            ended = tuple(boundary.from_phase for boundary in ending_there)
            placed = link.applies_during
            if not ended or not placed:
                continue
            if not any(phase is there for phase in placed for there in ended):
                found.append(
                    ViewDisagreement(
                        kind=DisagreementKind.EFFECT_OUTSIDE_ITS_EVENT_PHASE,
                        parts=(link, ending_there[0]),
                        phases=ended,
                    )
                )
        return found

    def chains_against_phase_order(self) -> list[ViewDisagreement]:
        """
        :return: A disagreement per causal link placed entirely after a link it is
            said to lead on to.
        """
        return [
            ViewDisagreement(
                kind=DisagreementKind.CHAIN_AGAINST_PHASE_ORDER,
                parts=(link, following),
                phases=(),
            )
            for link in self._causal.links()
            for following in link.precedes_link
            if self._lies_after(later=link, earlier=following)
        ]

    def _lies_after(self, *, later: CausalLink, earlier: CausalLink) -> bool:
        """
        :return: Whether every phase the first link is placed in comes after every
            phase the second is placed in, both being placed in phases of the order.
        """
        positions = self._positions()
        placed = [
            [
                positions[id(phase)]
                for phase in link.applies_during
                if id(phase) in positions
            ]
            for link in (later, earlier)
        ]
        return all(placed) and min(placed[0]) > max(placed[1])

    # %% the failures against the causal view
    def failures_without_cause_in_phase(self) -> list[ViewDisagreement]:
        """
        :return: A disagreement per failure that may occur in phases where no causal
            link brings about a condition it is recognised by, where links placed in
            other phases do.
        """
        positions = self._positions()
        found: list[ViewDisagreement] = []
        for failure in FailureQueries(stereotype=self.stereotype).failures():
            caused_in = {
                id(phase)
                for recognised_by in failure.detected_by
                for link in self._causal.links_bringing_about(effect=recognised_by)
                for phase in link.applies_during
            }
            uncovered = sorted(
                (
                    phase
                    for phase in failure.may_occur_during
                    if id(phase) not in caused_in and id(phase) in positions
                ),
                key=lambda phase: positions[id(phase)],
            )
            if caused_in and uncovered:
                found.append(
                    ViewDisagreement(
                        kind=DisagreementKind.FAILURE_WITHOUT_CAUSE_IN_PHASE,
                        parts=(failure,),
                        phases=tuple(uncovered),
                    )
                )
        return found

    # %% what is said of one phase
    def contradictions_within_phases(self) -> list[ViewDisagreement]:
        """
        :return: A disagreement per phase and pair of conditions said to hold on
            entering it or throughout it, where one denies the other.
        """
        meaning = ConditionMeaning()
        return [
            ViewDisagreement(
                kind=DisagreementKind.CONTRADICTION_WITHIN_PHASE,
                parts=(one, other),
                phases=(phase,),
            )
            for phase in self._phases.phases_in_order()
            for one, other in combinations(self._held_in(phase=phase), 2)
            if meaning.contradict(first=one, second=other)
        ]

    def _held_in(self, *, phase: PhaseSpecification) -> list[ConditionSpecification]:
        """
        :return: The conditions said to hold on entering the phase or throughout it:
            its entry condition, what the events entering it bring about, its
            invariants and the constraints of the whole action. Of conditions saying
            the same, the first is given.
        """
        return ConditionMeaning().distinct_conditions(
            conditions=(
                phase.entry_condition,
                *(
                    boundary.guard_condition
                    for boundary in self._phases.boundaries_entering(phase=phase)
                ),
                *phase.invariant_condition,
                *GoalQueries(stereotype=self.stereotype).constraints(),
            )
        )

    # %% the views compared
    @property
    def _phases(self) -> PhaseQueries:
        """
        The queries over the phase view.
        """
        return PhaseQueries(stereotype=self.stereotype)

    @property
    def _causal(self) -> CausalQueries:
        """
        The queries over the causal view.
        """
        return CausalQueries(stereotype=self.stereotype)

    def _positions(self) -> dict[int, int]:
        """
        :return: The place of each phase in the order the action goes through them,
            by the identity of the phase.
        """
        return {
            id(phase): position
            for position, phase in enumerate(self._phases.phases_in_order())
        }
