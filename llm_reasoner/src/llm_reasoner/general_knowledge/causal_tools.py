"""
The tools reading the causal view of an action: which condition brings which about, what
makes a phase reach its sub-goal, and which effects are kept from coming about, as a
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
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.causality.causal_mechanisms import (
    CausalLink,
    SuppressionSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterSpecification,
)
from llm_reasoner.ontology.vocabulary.terms import FieldLinkKind, TermName


# %% names
class CausalToolFile(PathEnumeration):
    """
    The files defining the tools reading the causal view, each named for its tool.
    """

    LIST_CAUSAL_LINKS = (
        Path(__file__).parent / "tool_definitions" / "list_causal_links.json"
    )
    """
    The links: which condition brings which about, and through what.
    """

    LIST_EVENT_CAUSES = (
        Path(__file__).parent / "tool_definitions" / "list_event_causes.json"
    )
    """
    What brings about the event each phase ends at.
    """

    LIST_SUPPRESSED_EFFECTS = (
        Path(__file__).parent / "tool_definitions" / "list_suppressed_effects.json"
    )
    """
    The unwanted effects kept from coming about, and by what.
    """


class CausalResultKey(StrEnum):
    """
    The keys of what the tools reading the causal view answer.
    """

    LINKS = "links"
    """
    The causal links.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    CAUSE = "cause"
    """
    The condition that brings an effect about.
    """

    MECHANISM = "mechanism"
    """
    How a cause brings its effect about.
    """

    ASSUMPTIONS = "assumptions"
    """
    What a mechanism takes for granted.
    """

    APPLIES_WHEN = "applies_when"
    """
    The conditions a mechanism applies under.
    """

    ENABLING_CONDITIONS = "enabling_conditions"
    """
    What has to hold as well for a cause to have its effect.
    """

    PHASES = "phases"
    """
    The phases a link applies during.
    """

    LEADS_ON_TO = "leads_on_to"
    """
    The effects of the links following a link in its chains.
    """

    DEPENDS_ON = "depends_on"
    """
    The quantities the cause and the enabling conditions of a link refer to.
    """

    QUANTITY = "quantity"
    """
    The name of a quantity.
    """

    PYTHON_FIELD = "python_field"
    """
    The field of the executed action that sets a quantity.
    """

    CHAIN_STARTS = "chain_starts"
    """
    The effects of the links no other link precedes.
    """

    EVENTS = "events"
    """
    The events the phases end at.
    """

    PHASE = "phase"
    """
    The phase an event ends.
    """

    CONDITION = "condition"
    """
    The condition holding once an event has happened.
    """

    BROUGHT_ABOUT_BY = "brought_about_by"
    """
    The links whose effect is an event's condition.
    """

    SUPPRESSIONS = "suppressions"
    """
    The unwanted effects kept from coming about.
    """

    INTERVENTION = "intervention"
    """
    What is done to keep an effect from coming about.
    """

    INTENDED_BEFORE = "intended_before"
    """
    What an intervention is meant to lead from.
    """

    INTENDED_AFTER = "intended_after"
    """
    What an intervention is meant to lead to.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class CausalAnswers(ViewAnswers):
    """
    The causal view of one kept description, as the tools state its parts.
    """

    @property
    def queries(self) -> CausalQueries:
        """
        The queries over the description's causal view.
        """
        return CausalQueries(stereotype=self.kept.stereotype)

    def dependence(self, *, parameter: ParameterSpecification) -> dict[str, Any]:
        """
        :param parameter: A parameter a cause refers to.
        :return: The quantity by its name, with the field of the executed action that
            takes its value; ``None`` for a quantity no field takes.
        """
        definition = parameter.has_parameter_definition
        fields = (
            []
            if definition is None
            else [
                link.field.python_field_name
                for link in definition.field_links
                if link.kind is FieldLinkKind.GIVES_VALUE
            ]
        )
        return {
            CausalResultKey.QUANTITY: self.wording.quantity(parameter=parameter),
            CausalResultKey.PYTHON_FIELD: fields[0] if fields else None,
        }

    def link(self, *, stated: CausalLink) -> dict[str, Any]:
        """
        :param stated: A causal link.
        :return: The link: its effect with its grade, its label, its cause, its
            mechanism, its enabling conditions and phases, the effects it leads on to
            and the quantities it depends on.
        """
        return {
            **self.graded(value=self.condition_words(stated=stated.consequent)),
            CausalResultKey.LABEL: stated.label,
            CausalResultKey.CAUSE: self.condition_words(stated=stated.antecedent),
            CausalResultKey.MECHANISM: {
                CausalResultKey.LABEL: stated.mechanism.label,
                CausalResultKey.ASSUMPTIONS: [
                    self.condition_words(stated=assumed)
                    for assumed in stated.mechanism.assumption
                ],
                CausalResultKey.APPLIES_WHEN: [
                    self.condition_words(stated=applying)
                    for applying in stated.mechanism.has_applicability
                ],
            },
            CausalResultKey.ENABLING_CONDITIONS: [
                self.condition_words(stated=enabling)
                for enabling in stated.enabling_condition
            ],
            CausalResultKey.PHASES: [
                self.wording.fragment_name(fragment=phase)
                for phase in stated.applies_during
            ],
            CausalResultKey.LEADS_ON_TO: [
                self.condition_words(stated=following.consequent)
                for following in self.queries.chain_from(link=stated)
            ],
            CausalResultKey.DEPENDS_ON: [
                self.dependence(parameter=parameter)
                for parameter in self.queries.cause_quantities(link=stated)
            ],
        }

    def suppression(self, *, stated: SuppressionSpecification) -> dict[str, Any]:
        """
        :param stated: A suppression.
        :return: The suppression: the unwanted effect with its grade, the cause that
            would bring it about, what is done against it, and what that is meant to
            lead from and to.
        """
        outcome = stated.intervention.intended_outcome
        return {
            **self.graded(
                value=self.condition_words(stated=stated.suppressed_link.consequent)
            ),
            CausalResultKey.CAUSE: self.condition_words(
                stated=stated.suppressed_link.antecedent
            ),
            CausalResultKey.INTERVENTION: stated.intervention.label,
            CausalResultKey.INTENDED_BEFORE: self.condition_words(
                stated=outcome.before_condition
            ),
            CausalResultKey.INTENDED_AFTER: self.condition_words(
                stated=outcome.after_condition
            ),
        }


# %% the tools
@dataclass(kw_only=True)
class ListCausalLinks(DescriptionViewTool):
    """
    Answers which causal links an action involves and where its chains start.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return CausalToolFile.LIST_CAUSAL_LINKS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.causal_model,)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = CausalAnswers(kept=kept)
        return {
            CausalResultKey.LINKS: [
                answers.link(stated=stated) for stated in answers.queries.links()
            ],
            CausalResultKey.CHAIN_STARTS: [
                answers.condition_words(stated=starting.consequent)
                for starting in answers.queries.starting_links()
            ],
        }


@dataclass(kw_only=True)
class ListEventCauses(DescriptionViewTool):
    """
    Answers which causal links bring about the event each phase ends at.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return CausalToolFile.LIST_EVENT_CAUSES

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.phases, DescriptionViews.causal_model)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = CausalAnswers(kept=kept)
        phases = PhaseQueries(stereotype=kept.stereotype)
        boundaries = [
            boundary
            for boundary in (
                phases.subgoal_boundary(phase=phase)
                for phase in phases.phases_in_order()
            )
            if boundary is not None
        ]
        return {
            CausalResultKey.EVENTS: [
                {
                    **answers.graded(
                        value=TermName(iri=boundary.event_kind.value).local_name
                    ),
                    CausalResultKey.PHASE: answers.wording.fragment_name(
                        fragment=boundary.from_phase
                    ),
                    CausalResultKey.CONDITION: answers.condition_words(
                        stated=boundary.guard_condition
                    ),
                    CausalResultKey.BROUGHT_ABOUT_BY: [
                        answers.link(stated=causing)
                        for causing in answers.queries.links_bringing_about(
                            effect=boundary.guard_condition
                        )
                    ],
                }
                for boundary in boundaries
            ]
        }


@dataclass(kw_only=True)
class ListSuppressedEffects(DescriptionViewTool):
    """
    Answers which unwanted effects an action keeps from coming about, and how.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return CausalToolFile.LIST_SUPPRESSED_EFFECTS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.causal_model,)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = CausalAnswers(kept=kept)
        return {
            CausalResultKey.SUPPRESSIONS: [
                answers.suppression(stated=stated)
                for stated in answers.queries.suppressions()
            ]
        }


# %% the catalogue
@dataclass(kw_only=True)
class CausalToolCatalogue:
    """
    The tools reading the causal view of an action.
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
            ListCausalLinks,
            ListEventCauses,
            ListSuppressedEffects,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
