"""
The tools reading the phase view of an action: how it is controlled through its phases,
as a language model stated it and the ontologies' rules accepted it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description.wording import DescriptionWording
from llm_reasoner.general_knowledge.exceptions import PhaseNotOfAction
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    EventBoundarySpecification,
    SensoryExpectation,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseTransition,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolOutcome


# %% names
class PhaseToolFile(PathEnumeration):
    """
    The files defining the tools reading the phase view, each named for its tool.
    """

    LIST_ACTION_PHASES = (
        Path(__file__).parent / "tool_definitions" / "list_action_phases.json"
    )
    """
    The phases in order, with the event each ends at.
    """

    DESCRIBE_PHASE = Path(__file__).parent / "tool_definitions" / "describe_phase.json"
    """
    The conditions, the outcome and the ways out of one phase.
    """

    LIST_PHASE_SENSING = (
        Path(__file__).parent / "tool_definitions" / "list_phase_sensing.json"
    )
    """
    What is sensed at the events, and what a mismatch leads to.
    """

    COMPARE_PHASE_EVENTS = (
        Path(__file__).parent / "tool_definitions" / "compare_phase_events.json"
    )
    """
    The model's events beside those the ontologies state.
    """

    LIST_OPEN_DESCRIPTION_PARTS = (
        Path(__file__).parent / "tool_definitions" / "list_open_description_parts.json"
    )
    """
    What the description does not state yet.
    """


class PhaseInputKey(StrEnum):
    """
    The key of the input the tools reading the phase view take beyond the action.
    """

    PHASE = "phase"
    """
    The name of the phase asked about.
    """


class PhaseResultKey(StrEnum):
    """
    The keys of what the tools reading the phase view answer.
    """

    PHASES = "phases"
    """
    The phases, in order.
    """

    FINAL_PHASES = "final_phases"
    """
    The phases the action ends in.
    """

    PHASE = "phase"
    """
    The name of a phase.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    ENDS_AT = "ends_at"
    """
    The event a phase ends at, which is its sub-goal.
    """

    BEGINS_AT = "begins_at"
    """
    The events a phase begins at.
    """

    HAPPENS_TO = "happens_to"
    """
    What an event happens to.
    """

    INVOLVES = "involves"
    """
    What else an event involves.
    """

    NEXT = "next"
    """
    The phase an event leads on to.
    """

    ENTRY_CONDITION = "entry_condition"
    """
    What holds on entering a phase.
    """

    INVARIANT_CONDITIONS = "invariant_conditions"
    """
    What holds throughout a phase.
    """

    EXIT_CONDITION = "exit_condition"
    """
    What holds for leaving a phase.
    """

    EXPECTED_OUTCOMES = "expected_outcomes"
    """
    What a phase is expected to bring about.
    """

    BEFORE = "before"
    """
    What holds before an outcome is brought about.
    """

    AFTER = "after"
    """
    What holds once an outcome is brought about.
    """

    WAYS_OUT = "ways_out"
    """
    The transitions leaving a phase.
    """

    KIND = "kind"
    """
    The class of a transition.
    """

    GUARD = "guard"
    """
    The condition a transition is taken on.
    """

    EVENTS = "events"
    """
    The events the phases end at.
    """

    EVENT = "event"
    """
    The kind of an event.
    """

    EXPECTATIONS = "expectations"
    """
    What is expected to be sensed at an event.
    """

    MODALITIES = "modalities"
    """
    The sensory modalities of an expectation.
    """

    PREDICTED_FROM = "predicted_from"
    """
    The quantities an expectation is predicted from.
    """

    MISMATCH = "mismatch"
    """
    What counts as a mismatch at an event and what it leads to.
    """

    CRITERIA = "criteria"
    """
    The conditions counting as a mismatch.
    """

    LEADS_TO = "leads_to"
    """
    The transition a mismatch leads to.
    """

    UNMONITORED_EVENTS = "unmonitored_events"
    """
    The events nothing is expected to be sensed at.
    """

    STATED_BY_ONTOLOGIES = "stated_by_ontologies"
    """
    The kind of event the ontologies state a phase of a kind to end at.
    """

    STATED_BY_MODEL = "stated_by_model"
    """
    The kind of event a model stated a phase to end at.
    """

    AGREE = "agree"
    """
    Whether the ontologies and the model state the same kind of event.
    """

    WRITTEN_VIEWS = "written_views"
    """
    The views written into a description so far.
    """

    VIEW = "view"
    """
    The name of a view.
    """

    OPEN_PARTS = "open_parts"
    """
    What a description does not state yet.
    """

    FIELD = "field"
    """
    The field of the description an open part belongs in.
    """

    NEEDS = "needs"
    """
    What an open part has to be.
    """

    STATED_BY = "stated_by"
    """
    The model that stated what a tool answers from.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class PhaseViewAnswers:
    """
    The phase view of one kept description, as the tools state its parts.
    """

    kept: KeptDescription
    """
    The description answered from.
    """

    @property
    def queries(self) -> PhaseQueries:
        """
        The queries over the description's phase view.
        """
        return PhaseQueries(stereotype=self.kept.stereotype)

    @property
    def wording(self) -> DescriptionWording:
        """
        Puts the description's fragments into words.
        """
        return DescriptionWording(stereotype=self.kept.stereotype)

    def graded(self, *, value: Any) -> dict[str, Any]:
        """
        :param value: A value the description states.
        :return: The value with the grade the description is backed by.
        """
        return {
            GradedValueKey.VALUE: value,
            GradedValueKey.GRADE: self.kept.record.grade.value,
        }

    def phase_name(self, *, phase: PhaseSpecification) -> str:
        """
        :param phase: A phase of the description.
        :return: The name the phase is asked about by.
        """
        return self.wording.fragment_name(fragment=phase)

    def phases_by_name(self) -> dict[str, PhaseSpecification]:
        """
        :return: Every phase of the description's phase structure, by its name.
        """
        return {
            self.phase_name(phase=phase): phase
            for phase in self.queries.phase_structure().has_member_phase
        }

    def condition(self, *, stated: ConditionSpecification | None) -> dict | None:
        """
        :param stated: A condition, or ``None`` where a field holds none.
        :return: The condition in words with its grade; ``None`` for no condition.
        """
        worded = self.wording.condition(stated=stated)
        return None if worded is None else self.graded(value=worded)

    def event(self, *, boundary: EventBoundarySpecification | None) -> dict | None:
        """
        :param boundary: A boundary, or ``None`` for a phase no boundary leaves.
        :return: The event of the boundary: its kind with its grade, what it happens
            to and involves, its label and the phase it leads on to.
        """
        if boundary is None:
            return None
        return {
            **self.graded(value=TermName(iri=boundary.event_kind.value).local_name),
            PhaseResultKey.HAPPENS_TO: self.wording.entity(
                specified=boundary.happens_to
            ),
            PhaseResultKey.INVOLVES: [
                self.wording.entity(specified=involved)
                for involved in boundary.involves
            ],
            PhaseResultKey.LABEL: boundary.label,
            PhaseResultKey.NEXT: self.phase_name(phase=boundary.to_phase),
        }

    def transition(self, *, taken: PhaseTransition) -> dict[str, Any]:
        """
        :param taken: A transition.
        :return: The transition: the phase it leads to with its grade, its class, the
            condition it is taken on and its label.
        """
        return {
            **self.graded(value=self.phase_name(phase=taken.to_phase)),
            PhaseResultKey.KIND: type(taken).__name__,
            PhaseResultKey.GUARD: self.wording.condition(stated=taken.guard_condition),
            PhaseResultKey.LABEL: taken.label,
        }

    def expectation(self, *, expected: SensoryExpectation) -> dict[str, Any]:
        """
        :param expected: What is expected to be sensed at an event.
        :return: The expectation: the expected condition with its grade, its
            modalities, its label and the quantities it is predicted from.
        """
        return {
            **self.graded(
                value=self.wording.condition(stated=expected.expected_condition)
            ),
            PhaseResultKey.MODALITIES: [
                TermName(iri=modality.value).local_name
                for modality in expected.modality
            ],
            PhaseResultKey.LABEL: expected.label,
            PhaseResultKey.PREDICTED_FROM: [
                self.wording.quantity(parameter=quantity)
                for quantity in expected.prediction_basis
            ],
        }


# %% the tools' common ground
@dataclass(kw_only=True)
class PhaseViewTool(GeneralKnowledgeTool, ABC):
    """
    A tool answering from the phase view kept for an action, which a model is asked to
    write when none is kept.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action with its phase view.
    """

    @abstractmethod
    def answer_about_view(
        self, *, answers: PhaseViewAnswers, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        """
        :param answers: The phase view of the action the call names.
        :param arguments: The input of the call.
        :return: What the tool answers, or an error as data the model can correct.
        """

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kept = self.knowledge.current_description(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slices=[DescriptionViews.phases],
        )
        answered = self.answer_about_view(
            answers=PhaseViewAnswers(kept=kept), arguments=arguments
        )
        if isinstance(answered, ToolOutcome):
            return answered
        writers = [
            written.client_identity
            for written in kept.record.slices
            if written.slice_name == DescriptionViews.phases.name
        ]
        return ToolOutcome(content={**answered, PhaseResultKey.STATED_BY: writers[0]})


# %% the tools
@dataclass(kw_only=True)
class ListActionPhases(PhaseViewTool):
    """
    Answers which phases an action goes through, in order, and the event each ends at.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return PhaseToolFile.LIST_ACTION_PHASES

    def answer_about_view(
        self, *, answers: PhaseViewAnswers, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {
            PhaseResultKey.PHASES: [
                {
                    **answers.graded(value=answers.phase_name(phase=phase)),
                    PhaseResultKey.LABEL: phase.label,
                    PhaseResultKey.ENDS_AT: answers.event(
                        boundary=answers.queries.subgoal_boundary(phase=phase)
                    ),
                }
                for phase in answers.queries.phases_in_order()
            ],
            PhaseResultKey.FINAL_PHASES: [
                {
                    **answers.graded(value=answers.phase_name(phase=phase)),
                    PhaseResultKey.KIND: type(phase).__name__,
                    PhaseResultKey.LABEL: phase.label,
                }
                for phase in answers.queries.final_phases()
            ],
        }


@dataclass(kw_only=True)
class DescribePhase(PhaseViewTool):
    """
    Answers what holds of one phase and how the action leaves it. A call naming a
    phase the description does not hold returns that as an error the model can correct.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return PhaseToolFile.DESCRIBE_PHASE

    def answer_about_view(
        self, *, answers: PhaseViewAnswers, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | ToolOutcome:
        phases = answers.phases_by_name()
        phase_name = arguments[PhaseInputKey.PHASE]
        if phase_name not in phases:
            return ToolOutcome.from_exception(
                error=PhaseNotOfAction(
                    phase_name=phase_name,
                    action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
                    phase_names=list(phases),
                )
            )
        phase = phases[phase_name]
        return {
            PhaseResultKey.PHASE: phase_name,
            PhaseResultKey.LABEL: phase.label,
            PhaseResultKey.ENTRY_CONDITION: answers.condition(
                stated=phase.entry_condition
            ),
            PhaseResultKey.INVARIANT_CONDITIONS: [
                answers.condition(stated=held) for held in phase.invariant_condition
            ],
            PhaseResultKey.EXIT_CONDITION: answers.condition(
                stated=phase.exit_condition
            ),
            PhaseResultKey.EXPECTED_OUTCOMES: [
                {
                    PhaseResultKey.BEFORE: answers.condition(
                        stated=outcome.before_condition
                    ),
                    PhaseResultKey.AFTER: answers.condition(
                        stated=outcome.after_condition
                    ),
                    PhaseResultKey.LABEL: outcome.label,
                }
                for outcome in phase.expected_outcome
            ],
            PhaseResultKey.BEGINS_AT: [
                answers.event(boundary=boundary)
                for boundary in answers.queries.boundaries_entering(phase=phase)
            ],
            PhaseResultKey.ENDS_AT: answers.event(
                boundary=answers.queries.subgoal_boundary(phase=phase)
            ),
            PhaseResultKey.WAYS_OUT: [
                answers.transition(taken=leaving)
                for leaving in answers.queries.transitions_leaving(phase=phase)
            ],
        }


@dataclass(kw_only=True)
class ListPhaseSensing(PhaseViewTool):
    """
    Answers what is expected to be sensed at the events the phases end at, what those
    expectations are predicted from, and what a mismatch leads to.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return PhaseToolFile.LIST_PHASE_SENSING

    def answer_about_view(
        self, *, answers: PhaseViewAnswers, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        queries = answers.queries
        unmonitored = queries.unmonitored_boundaries()
        boundaries = [
            boundary
            for boundary in (
                queries.subgoal_boundary(phase=phase)
                for phase in queries.phases_in_order()
            )
            if boundary is not None
        ]
        return {
            PhaseResultKey.EVENTS: [
                {
                    PhaseResultKey.PHASE: answers.phase_name(phase=boundary.from_phase),
                    PhaseResultKey.EVENT: TermName(
                        iri=boundary.event_kind.value
                    ).local_name,
                    PhaseResultKey.EXPECTATIONS: [
                        answers.expectation(expected=expected)
                        for expected in queries.expectations(boundary=boundary)
                    ],
                    PhaseResultKey.MISMATCH: self._mismatch(
                        answers=answers, boundary=boundary
                    ),
                }
                for boundary in boundaries
                if not any(boundary is other for other in unmonitored)
            ],
            PhaseResultKey.UNMONITORED_EVENTS: [
                answers.event(boundary=boundary) for boundary in unmonitored
            ],
        }

    @staticmethod
    def _mismatch(
        *, answers: PhaseViewAnswers, boundary: EventBoundarySpecification
    ) -> dict[str, Any]:
        """
        :param boundary: A boundary a control point sits at.
        :return: What counts as a mismatch at the boundary and the transitions a
            mismatch leads to.
        """
        return {
            PhaseResultKey.CRITERIA: [
                answers.wording.condition(stated=criterion.discrepancy_condition)
                for point in answers.queries.control_points(boundary=boundary)
                for criterion in point.mismatch_criterion
            ],
            PhaseResultKey.LEADS_TO: [
                answers.transition(taken=taken)
                for taken in answers.queries.mismatch_transitions(boundary=boundary)
            ],
        }


@dataclass(kw_only=True)
class ComparePhaseEvents(PhaseViewTool):
    """
    Answers how far the events a model has the phases end at agree with those the
    ontologies state for the kinds of phase.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return PhaseToolFile.COMPARE_PHASE_EVENTS

    def answer_about_view(
        self, *, answers: PhaseViewAnswers, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        compared = []
        for phase in answers.queries.phases_in_order():
            boundary = answers.queries.subgoal_boundary(phase=phase)
            stated = (
                None
                if phase.has_phase_kind is None
                else phase.has_phase_kind.ending_event_kind
            )
            compared.append(
                {
                    PhaseResultKey.PHASE: answers.phase_name(phase=phase),
                    PhaseResultKey.STATED_BY_ONTOLOGIES: (
                        None
                        if stated is None
                        else TermName(iri=stated.value).local_name
                    ),
                    PhaseResultKey.STATED_BY_MODEL: (
                        None
                        if boundary is None
                        else answers.graded(
                            value=TermName(iri=boundary.event_kind.value).local_name
                        )
                    ),
                    PhaseResultKey.AGREE: (
                        None
                        if stated is None or boundary is None
                        else boundary.event_kind == stated
                    ),
                }
            )
        return {PhaseResultKey.PHASES: compared}


@dataclass(kw_only=True)
class ListOpenDescriptionParts(GeneralKnowledgeTool):
    """
    Answers which parts the ontologies require of an action's description are not
    stated yet. It asks no model: it reads what is kept, or what the ontologies state.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action as it is kept.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return PhaseToolFile.LIST_OPEN_DESCRIPTION_PARTS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kept = self.knowledge.current_description(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slices=[],
        )
        assessment = self.knowledge.writer.suite.assess(stereotype=kept.stereotype)
        return ToolOutcome(
            content={
                PhaseResultKey.WRITTEN_VIEWS: [
                    {
                        PhaseResultKey.VIEW: written.slice_name,
                        PhaseResultKey.STATED_BY: written.client_identity,
                    }
                    for written in kept.record.slices
                ],
                PhaseResultKey.OPEN_PARTS: [
                    {
                        PhaseResultKey.FIELD: part.field_name,
                        PhaseResultKey.NEEDS: (
                            part.requirement
                            if part.required_class is None
                            else part.required_class.__name__
                        ),
                    }
                    for part in assessment.open_parts
                    if part.fragment is kept.stereotype.description
                ],
            }
        )


# %% the catalogue
@dataclass(kw_only=True)
class PhaseToolCatalogue:
    """
    The tools reading the phase view of an action and what its description leaves open.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[GeneralKnowledgeTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[GeneralKnowledgeTool]] = [
            ListActionPhases,
            DescribePhase,
            ListPhaseSensing,
            ComparePhaseEvents,
            ListOpenDescriptionParts,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
