"""
The tools reading the force-dynamic view of an action: which thing opposes which, which
prevails, and where an opposition turns over, as a language model stated it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.force_dynamic_queries import (
    ForceDynamicQueries,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
    ForceParticipant,
)
from llm_reasoner.ontology.vocabulary.terms import TermName


# %% names
class ForceDynamicToolFile(PathEnumeration):
    """
    The files defining the tools reading the force-dynamic view, each named for its
    tool.
    """

    LIST_FORCE_DYNAMICS = (
        Path(__file__).parent / "tool_definitions" / "list_force_dynamics.json"
    )
    """
    The patterns: who opposes whom, who prevails and what comes of it.
    """

    LIST_FORCE_DYNAMIC_SHIFTS = (
        Path(__file__).parent / "tool_definitions" / "list_force_dynamic_shifts.json"
    )
    """
    Where an opposition turns over between two phases.
    """


class ForceDynamicResultKey(StrEnum):
    """
    The keys of what the tools reading the force-dynamic view answer.
    """

    PATTERNS = "patterns"
    """
    The force-dynamic patterns.
    """

    LABEL = "label"
    """
    What a pattern stands for, in the words of who stated it.
    """

    AGONIST = "agonist"
    """
    The participant a pattern is about.
    """

    ANTAGONIST = "antagonist"
    """
    The participant opposing the agonist.
    """

    ENTITY = "entity"
    """
    The entity taking a force role.
    """

    TENDENCY = "tendency"
    """
    What a participant tends toward by itself.
    """

    PREVAILS = "prevails"
    """
    Which participant is the stronger.
    """

    PHASES = "phases"
    """
    The phases a pattern holds in.
    """

    HOLDS_WHEN = "holds_when"
    """
    The condition a pattern holds under.
    """

    SHIFTS = "shifts"
    """
    The turns of an opposition between two phases.
    """

    FROM_PHASE = "from_phase"
    """
    The phase before a turn.
    """

    TO_PHASE = "to_phase"
    """
    The phase after a turn.
    """

    BEFORE = "before"
    """
    What holds of the agonist before a turn.
    """

    AFTER = "after"
    """
    What holds of the agonist after a turn.
    """

    RESULT = "result"
    """
    What becomes of the agonist.
    """

    OPPOSED_BY = "opposed_by"
    """
    The entity opposing the agonist.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class ForceDynamicAnswers(ViewAnswers):
    """
    The force-dynamic view of one kept description, as the tools state its parts.
    """

    @property
    def queries(self) -> ForceDynamicQueries:
        """
        The queries over the description's force-dynamic view.
        """
        return ForceDynamicQueries(stereotype=self.kept.stereotype)

    def participant(self, *, taking_part: ForceParticipant) -> dict[str, Any]:
        """
        :param taking_part: A participant of a pattern.
        :return: The participant: its entity, and what it tends toward by itself.
        """
        return {
            ForceDynamicResultKey.ENTITY: self.wording.entity(
                specified=taking_part.entity
            ),
            ForceDynamicResultKey.TENDENCY: TermName(
                iri=taking_part.tendency.value
            ).local_name,
        }

    def pattern(self, *, stated: ForceDynamicDescription) -> dict[str, Any]:
        """
        :param stated: A pattern.
        :return: The pattern: what becomes of its agonist with its grade, its label,
            its participants, which prevails, its phases and the condition it holds
            under.
        """
        return {
            **self.graded(value=TermName(iri=stated.described_result.value).local_name),
            ForceDynamicResultKey.LABEL: stated.label,
            ForceDynamicResultKey.AGONIST: self.participant(taking_part=stated.agonist),
            ForceDynamicResultKey.ANTAGONIST: self.participant(
                taking_part=stated.antagonist
            ),
            ForceDynamicResultKey.PREVAILS: TermName(
                iri=stated.relative_strength.value
            ).local_name,
            ForceDynamicResultKey.PHASES: [
                self.wording.fragment_name(fragment=phase) for phase in stated.at_phase
            ],
            ForceDynamicResultKey.HOLDS_WHEN: self.wording.condition(
                stated=stated.has_applicability
            ),
        }

    def side_of_shift(self, *, stated: ForceDynamicDescription) -> dict[str, Any]:
        """
        :param stated: The pattern holding on one side of a turn.
        :return: What becomes of the agonist on that side, which participant prevails
            and what opposes it.
        """
        return {
            ForceDynamicResultKey.RESULT: TermName(
                iri=stated.described_result.value
            ).local_name,
            ForceDynamicResultKey.PREVAILS: TermName(
                iri=stated.relative_strength.value
            ).local_name,
            ForceDynamicResultKey.OPPOSED_BY: self.wording.entity(
                specified=stated.antagonist.entity
            ),
            ForceDynamicResultKey.LABEL: stated.label,
        }


# %% the tools
@dataclass(kw_only=True)
class ListForceDynamics(DescriptionViewTool):
    """
    Answers which force-dynamic patterns an action involves.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ForceDynamicToolFile.LIST_FORCE_DYNAMICS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.force_dynamics,)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = ForceDynamicAnswers(kept=kept)
        return {
            ForceDynamicResultKey.PATTERNS: [
                answers.pattern(stated=stated) for stated in answers.queries.patterns()
            ]
        }


@dataclass(kw_only=True)
class ListForceDynamicShifts(DescriptionViewTool):
    """
    Answers at which events between two phases an opposition turns over.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ForceDynamicToolFile.LIST_FORCE_DYNAMIC_SHIFTS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.phases, DescriptionViews.force_dynamics)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = ForceDynamicAnswers(kept=kept)
        return {
            ForceDynamicResultKey.SHIFTS: [
                {
                    **answers.graded(
                        value=TermName(iri=shift.boundary.event_kind.value).local_name
                    ),
                    ForceDynamicResultKey.FROM_PHASE: answers.wording.fragment_name(
                        fragment=shift.boundary.from_phase
                    ),
                    ForceDynamicResultKey.TO_PHASE: answers.wording.fragment_name(
                        fragment=shift.boundary.to_phase
                    ),
                    ForceDynamicResultKey.AGONIST: answers.wording.entity(
                        specified=shift.earlier.agonist.entity
                    ),
                    ForceDynamicResultKey.BEFORE: answers.side_of_shift(
                        stated=shift.earlier
                    ),
                    ForceDynamicResultKey.AFTER: answers.side_of_shift(
                        stated=shift.later
                    ),
                }
                for shift in answers.queries.shifts()
            ]
        }


# %% the catalogue
@dataclass(kw_only=True)
class ForceDynamicToolCatalogue:
    """
    The tools reading the force-dynamic view of an action.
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
            ListForceDynamics,
            ListForceDynamicShifts,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
