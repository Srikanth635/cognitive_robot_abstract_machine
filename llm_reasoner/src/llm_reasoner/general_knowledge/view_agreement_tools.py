"""
The tool telling where the views kept of an action say different things about when
something holds. It asks no model: it compares what is kept.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.view_agreement import (
    ViewAgreement,
    ViewDisagreement,
)
from llm_reasoner.general_knowledge.description_tools import ViewAnswers
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity
from llm_reasoner.tools import ToolOutcome


# %% names
class ViewAgreementToolFile(PathEnumeration):
    """
    The files defining the tools comparing the views, each named for its tool.
    """

    LIST_VIEW_DISAGREEMENTS = (
        Path(__file__).parent / "tool_definitions" / "list_view_disagreements.json"
    )
    """
    Where the kept views say different things about when something holds.
    """


class ViewAgreementResultKey(StrEnum):
    """
    The keys of what the tool comparing the views answers.
    """

    DISAGREEMENTS = "disagreements"
    """
    The places where two views say different things.
    """

    KIND = "kind"
    """
    The way the views disagree.
    """

    PHASES = "phases"
    """
    The phases a disagreement is about.
    """

    PARTS = "parts"
    """
    The parts of the description saying different things.
    """

    PART = "part"
    """
    The name the description refers to a part by.
    """

    TYPE = "type"
    """
    What a part is: a causal link, a failure, a condition and so on.
    """

    LABEL = "label"
    """
    What a part stands for, in the words of who stated it.
    """

    SAYS = "says"
    """
    What a condition states.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class ViewAgreementAnswers(ViewAnswers):
    """
    The disagreements between the views of one kept description, as tools state them.
    """

    def disagreement(self, *, found: ViewDisagreement) -> dict[str, Any]:
        """
        :param found: A disagreement between views.
        :return: The disagreement: its kind, the names of its phases, and its parts.
        """
        identifiers = self.kept.stereotype.identifiers
        return {
            ViewAgreementResultKey.KIND: found.kind,
            ViewAgreementResultKey.PHASES: [
                identifiers.get(id(phase)) for phase in found.phases
            ],
            ViewAgreementResultKey.PARTS: [
                self.named_part(part=part) for part in found.parts
            ],
        }

    def named_part(self, *, part: DescriptionEntity) -> dict[str, Any]:
        """
        :param part: A fragment a disagreement is about.
        :return: The part by its name, with what it is, its label and, for a
            condition, what it states.
        """
        return {
            ViewAgreementResultKey.PART: self.kept.stereotype.identifiers.get(id(part)),
            ViewAgreementResultKey.TYPE: type(part).__name__,
            ViewAgreementResultKey.LABEL: part.label,
            ViewAgreementResultKey.SAYS: (
                self.wording.condition(stated=part)
                if isinstance(part, ConditionSpecification)
                else None
            ),
        }


# %% the tool
@dataclass(kw_only=True)
class ListViewDisagreements(GeneralKnowledgeTool):
    """
    Answers where the views kept of an action say different things about when
    something holds. It asks no model: it compares what is kept.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the description of an action as it is kept.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ViewAgreementToolFile.LIST_VIEW_DISAGREEMENTS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kept = self.knowledge.current_description(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slices=[],
        )
        answers = ViewAgreementAnswers(kept=kept)
        return ToolOutcome(
            content={
                ViewAgreementResultKey.DISAGREEMENTS: [
                    answers.disagreement(found=found)
                    for found in ViewAgreement(
                        stereotype=kept.stereotype
                    ).disagreements()
                ]
            }
        )
