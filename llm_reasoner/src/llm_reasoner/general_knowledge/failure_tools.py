"""
The tools reading the failure and recovery view of an action: the ways it can go wrong
with what each is recognised by and may be caused by, and what is done about each, as a
language model stated it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.causal_queries import CausalQueries
from llm_reasoner.general_knowledge.description.failure_queries import FailureQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.integrations.diagnostic_causal_bridge import (
    DiagnosticCausalAssociation,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.planning.failure_diagnosis import (
    DiagnosticHypothesis,
    FailureSpecification,
    RecoveryOption,
)
from llm_reasoner.ontology.vocabulary.terms import TermName


# %% names
class FailureToolFile(PathEnumeration):
    """
    The files defining the tools reading the failure and recovery view, each named for
    its tool.
    """

    LIST_ACTION_FAILURES = (
        Path(__file__).parent / "tool_definitions" / "list_action_failures.json"
    )
    """
    The ways the action can fail, with what each is recognised by and may be caused by.
    """

    LIST_FAILURE_RECOVERIES = (
        Path(__file__).parent / "tool_definitions" / "list_failure_recoveries.json"
    )
    """
    What is done about each failure, and how the action then goes on.
    """


class FailureResultKey(StrEnum):
    """
    The keys of what the tools reading the failure and recovery view answer.
    """

    FAILURES = "failures"
    """
    The ways the action can fail.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    RECOGNISED_BY = "recognised_by"
    """
    The conditions a failure is recognised by.
    """

    MAY_OCCUR_DURING = "may_occur_during"
    """
    The phases a failure may come about during.
    """

    POSSIBLE_CAUSES = "possible_causes"
    """
    The proposed causes of a failure.
    """

    CAUSE = "cause"
    """
    The condition a hypothesis proposes as the cause.
    """

    ALTERNATIVES = "alternatives"
    """
    The rival hypotheses of a hypothesis, by their labels.
    """

    BRINGS_ABOUT = "brings_about"
    """
    The effects of the causal links whose cause says the same as a proposed cause.
    """

    EXPLAINED_BY = "explained_by"
    """
    The causal links stated to explain a proposed cause.
    """

    LINK = "link"
    """
    A causal link, by its label.
    """

    MECHANISM = "mechanism"
    """
    How a causal link brings its effect about, by the label of its mechanism.
    """

    APPLIES_WHEN = "applies_when"
    """
    Where an explanation applies.
    """

    RECOVERIES = "recoveries"
    """
    The responses to a failure.
    """

    WITHOUT_RECOVERY = "without_recovery"
    """
    The failures no recovery addresses, by their labels.
    """

    ADDRESSES = "addresses"
    """
    The failures a recovery is a response to, by their labels.
    """

    TRIED_WHEN = "tried_when"
    """
    The condition that has to hold for a recovery to be tried.
    """

    BRINGS_BACK = "brings_back"
    """
    The condition a recovery is meant to bring back.
    """

    NEEDS = "needs"
    """
    The abilities a recovery needs, by their labels.
    """

    RETRY_BUDGET = "retry_budget"
    """
    The quantity saying how often a recovery may be tried.
    """

    RESUMES = "resumes"
    """
    The transition the action goes on by when a recovery is tried.
    """

    FROM_PHASE = "from_phase"
    """
    The phase a recovery leaves.
    """

    TO_PHASE = "to_phase"
    """
    The phase the action goes on with after a recovery.
    """

    NOTICED_AT = "noticed_at"
    """
    The control points whose mismatch leads to a recovery.
    """

    PHASE = "phase"
    """
    The phase whose end a control point sits at.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class FailureAnswers(ViewAnswers):
    """
    The failure and recovery view of one kept description, as the tools state its
    parts.
    """

    @property
    def queries(self) -> FailureQueries:
        """
        The queries over the description's failure and recovery view.
        """
        return FailureQueries(stereotype=self.kept.stereotype)

    def possible_cause(self, *, proposed: DiagnosticHypothesis) -> dict[str, Any]:
        """
        :param proposed: A hypothesis.
        :return: The hypothesis: the cause it proposes with its grade, its label, its
            rivals, the effects of the causal links starting from a cause saying the
            same, and the causal links stated to explain it.
        """
        caused = (
            []
            if proposed.candidate_cause is None
            else CausalQueries(stereotype=self.kept.stereotype).links_caused_by(
                cause=proposed.candidate_cause
            )
        )
        return {
            **self.graded(value=self.condition_words(stated=proposed.candidate_cause)),
            FailureResultKey.LABEL: proposed.label,
            FailureResultKey.ALTERNATIVES: [
                rival.label for rival in proposed.alternative_to
            ],
            FailureResultKey.BRINGS_ABOUT: [
                self.condition_words(stated=link.consequent) for link in caused
            ],
            FailureResultKey.EXPLAINED_BY: [
                self.explanation(stated=association)
                for association in self.queries.associations_explaining(
                    hypothesis=proposed
                )
            ],
        }

    def explanation(self, *, stated: DiagnosticCausalAssociation) -> dict[str, Any]:
        """
        :param stated: An association of a hypothesis with a causal link.
        :return: The causal link by its label, with the label of its mechanism and
            where the explanation applies.
        """
        link = stated.causal_link
        return {
            FailureResultKey.LINK: None if link is None else link.label,
            FailureResultKey.MECHANISM: (
                None if link is None or link.mechanism is None else link.mechanism.label
            ),
            FailureResultKey.APPLIES_WHEN: self.condition_words(
                stated=stated.has_applicability
            ),
        }

    def failure(self, *, stated: FailureSpecification) -> dict[str, Any]:
        """
        :param stated: A way of failing.
        :return: The failure: its kind with its grade, its label, what it is
            recognised by, its phases, its proposed causes and its recoveries.
        """
        return {
            **self.graded(
                value=(
                    None
                    if stated.failure_kind is None
                    else TermName(iri=stated.failure_kind.value).local_name
                )
            ),
            FailureResultKey.LABEL: stated.label,
            FailureResultKey.RECOGNISED_BY: [
                self.condition_words(stated=criterion)
                for criterion in stated.detected_by
            ],
            FailureResultKey.MAY_OCCUR_DURING: [
                self.wording.fragment_name(fragment=phase)
                for phase in stated.may_occur_during
            ],
            FailureResultKey.POSSIBLE_CAUSES: [
                self.possible_cause(proposed=proposed)
                for proposed in self.queries.hypotheses_explaining(failure=stated)
            ],
            FailureResultKey.RECOVERIES: [
                recovery.label
                for recovery in self.queries.recoveries_addressing(failure=stated)
            ],
        }

    def control_point(self, *, point: ControlPointSpecification) -> dict[str, Any]:
        """
        :param point: A control point.
        :return: The point by its label, with the phase whose end it sits at; ``None``
            for a point at no boundary.
        """
        boundary = point.at_boundary
        return {
            FailureResultKey.LABEL: point.label,
            FailureResultKey.PHASE: (
                None
                if boundary is None
                else self.wording.fragment_name(fragment=boundary.from_phase)
            ),
        }

    def recovery(self, *, stated: RecoveryOption) -> dict[str, Any]:
        """
        :param stated: A recovery.
        :return: The recovery: its label with its grade, the failures it addresses,
            when it is tried, what it brings back, what it needs, its retry budget,
            the transition it resumes through and where the need for it is noticed.
        """
        transition = stated.resumes_through
        return {
            **self.graded(value=stated.label),
            FailureResultKey.ADDRESSES: [
                failure.label for failure in stated.addresses_failure
            ],
            FailureResultKey.TRIED_WHEN: self.condition_words(stated=stated.guarded_by),
            FailureResultKey.BRINGS_BACK: self.condition_words(
                stated=stated.restores_condition
            ),
            FailureResultKey.NEEDS: [
                needed.label for needed in stated.requires_capability
            ],
            FailureResultKey.RETRY_BUDGET: (
                None
                if stated.retry_budget is None
                else self.wording.quantity(parameter=stated.retry_budget)
            ),
            FailureResultKey.RESUMES: (
                None
                if transition is None
                else {
                    FailureResultKey.FROM_PHASE: self.wording.fragment_name(
                        fragment=transition.from_phase
                    ),
                    FailureResultKey.TO_PHASE: self.wording.fragment_name(
                        fragment=transition.to_phase
                    ),
                }
            ),
            FailureResultKey.NOTICED_AT: [
                self.control_point(point=point)
                for point in self.queries.control_points_triggering(recovery=stated)
            ],
        }

    def failures_without_recovery(self) -> list[str | None]:
        """
        :return: The labels of the failures no recovery addresses.
        """
        return [failure.label for failure in self.queries.failures_without_recovery()]


# %% the tools
@dataclass(kw_only=True)
class FailureViewTool(DescriptionViewTool):
    """
    A tool answering from the failure and recovery view, which refers to the phases
    and to the causes of the causal view and so has those written first.
    """

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (
            DescriptionViews.phases,
            DescriptionViews.causal_model,
            DescriptionViews.failure_and_recovery,
        )


@dataclass(kw_only=True)
class ListActionFailures(FailureViewTool):
    """
    Answers in which ways an action can fail, what each failure is recognised by and
    what may have caused it.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return FailureToolFile.LIST_ACTION_FAILURES

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = FailureAnswers(kept=kept)
        return {
            FailureResultKey.FAILURES: [
                answers.failure(stated=stated) for stated in answers.queries.failures()
            ],
            FailureResultKey.WITHOUT_RECOVERY: answers.failures_without_recovery(),
        }


@dataclass(kw_only=True)
class ListFailureRecoveries(FailureViewTool):
    """
    Answers what is done about the failures of an action and how it then goes on.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return FailureToolFile.LIST_FAILURE_RECOVERIES

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = FailureAnswers(kept=kept)
        return {
            FailureResultKey.RECOVERIES: [
                answers.recovery(stated=stated)
                for stated in answers.queries.recoveries()
            ],
            FailureResultKey.WITHOUT_RECOVERY: answers.failures_without_recovery(),
        }


# %% the catalogue
@dataclass(kw_only=True)
class FailureToolCatalogue:
    """
    The tools reading the failure and recovery view of an action.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[DescriptionViewTool]] = [
            ListActionFailures,
            ListFailureRecoveries,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
