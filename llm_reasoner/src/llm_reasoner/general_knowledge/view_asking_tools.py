"""
The tool comparing two askings of one view of an action: the view as it is kept and the
same view written once more, by the same model or another.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.exceptions import ViewNotKnown
from llm_reasoner.general_knowledge.description.kinds_askings import KindsAskings
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.view_askings import (
    ViewAsking,
    ViewAskings,
)
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    KindsAsking,
    SpecialisationInputKey,
)
from llm_reasoner.general_knowledge.exceptions import KindsNotAnswered
from llm_reasoner.general_knowledge.profiles import ActionProfile
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementAnswers
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity
from llm_reasoner.tools import ToolOutcome


# %% names
class ViewAskingToolFile(PathEnumeration):
    """
    The files defining the tools comparing askings, each named for its tool.
    """

    COMPARE_VIEW_ASKINGS = (
        Path(__file__).parent / "tool_definitions" / "compare_view_askings.json"
    )
    """
    What two askings of one view state alike and apart.
    """


class ViewAskingInputKey(StrEnum):
    """
    The key of the input the tool takes beside the action.
    """

    VIEW = "view"
    """
    The name of the view to compare two askings of.
    """


class ViewAskingResultKey(StrEnum):
    """
    The keys of what the tool comparing askings answers.
    """

    VIEW = "view"
    """
    The name of the view asked for twice.
    """

    FIRST_STATED_BY = "first_stated_by"
    """
    The model that wrote the view as it is kept.
    """

    SECOND_STATED_BY = "second_stated_by"
    """
    The model that wrote the view the second time.
    """

    AGREEMENT = "agreement"
    """
    The share of what either asking states that both state.
    """

    STATEMENT_AGREEMENT = "statement_agreement"
    """
    The share of the single statements of either asking that both make.
    """

    STATEMENTS = "statements"
    """
    How many single statements the askings make alike and apart.
    """

    STATED_BY_BOTH = "stated_by_both"
    """
    How many parts of each type both askings state alike.
    """

    ONLY_IN_FIRST = "only_in_first"
    """
    The parts only the kept asking states.
    """

    ONLY_IN_SECOND = "only_in_second"
    """
    The parts only the second asking states.
    """


# %% the tool
@dataclass(kw_only=True)
class CompareViewAskings(GeneralKnowledgeTool, KindsAsking):
    """
    Answers what the kept asking of a view and a second asking of it state alike and
    apart; for a call naming kinds, the two askings of what the kinds change of the
    view. A model is asked for the second asking where none is kept. A call naming a
    view that cannot be compared returns that as an error the model can correct.
    """

    askings: ViewAskings
    """
    Has a view written a second time and compares the two askings.
    """

    specialisations: Specialisations | None = None
    """
    Gives the descriptions for the kinds a request names; ``None`` for a tool
    comparing askings of actions in general only.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ViewAskingToolFile.COMPARE_VIEW_ASKINGS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        askings = self._askings_asked_about(profile=profile, arguments=arguments)
        if isinstance(askings, ToolOutcome):
            return askings
        compared_views = (
            SpecialisationViews.narrowed_views
            if isinstance(askings, KindsAskings)
            else DescriptionViews.every_view
        )
        views = {view.name: view for view in compared_views}
        view_name = arguments[ViewAskingInputKey.VIEW]
        if view_name not in views:
            return ToolOutcome.from_exception(
                error=ViewNotKnown(view_name=view_name, view_names=list(views))
            )
        compared = askings.comparison(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            description_slice=views[view_name],
        )
        return ToolOutcome(
            content={
                ViewAskingResultKey.VIEW: view_name,
                ViewAskingResultKey.FIRST_STATED_BY: compared.first.client_identity,
                ViewAskingResultKey.SECOND_STATED_BY: compared.second.client_identity,
                ViewAskingResultKey.AGREEMENT: (
                    None if compared.agreement is None else round(compared.agreement, 2)
                ),
                ViewAskingResultKey.STATEMENT_AGREEMENT: (
                    None
                    if compared.statements.share is None
                    else round(compared.statements.share, 2)
                ),
                ViewAskingResultKey.STATEMENTS: {
                    ViewAskingResultKey.STATED_BY_BOTH: (
                        compared.statements.stated_by_both
                    ),
                    ViewAskingResultKey.ONLY_IN_FIRST: compared.statements.only_in_first,
                    ViewAskingResultKey.ONLY_IN_SECOND: (
                        compared.statements.only_in_second
                    ),
                },
                ViewAskingResultKey.STATED_BY_BOTH: dict(
                    Counter(type(stated).__name__ for stated in compared.stated_by_both)
                ),
                ViewAskingResultKey.ONLY_IN_FIRST: self._named(
                    parts=compared.only_in_first, asking=compared.first
                ),
                ViewAskingResultKey.ONLY_IN_SECOND: self._named(
                    parts=compared.only_in_second, asking=compared.second
                ),
            }
        )

    def _askings_asked_about(
        self, *, profile: ActionProfile, arguments: Mapping[str, Any]
    ) -> ViewAskings | ToolOutcome:
        """
        :param profile: The profile of the action the call names.
        :param arguments: The input of the call.
        :return: What compares the askings the call asks about: of a view of the
            action in general, or, where the call names kinds, of what those kinds
            change of a view. An error the model can correct where the kinds cannot
            be answered for.
        """
        if SpecialisationInputKey.KINDS not in arguments:
            return self.askings
        if self.specialisations is None:
            return ToolOutcome.from_exception(
                error=KindsNotAnswered(tool_name=self.definition.name)
            )
        kinds = self.kinds_asked_about(profile=profile, arguments=arguments)
        if isinstance(kinds, ToolOutcome):
            return kinds
        return KindsAskings(
            knowledge=self.askings.knowledge,
            second_writer=self.askings.second_writer,
            second_store=self.askings.second_store,
            specialisations=self.specialisations,
            kinds=kinds,
        )

    @staticmethod
    def _named(
        *, parts: list[DescriptionEntity], asking: ViewAsking
    ) -> list[dict[str, Any]]:
        """
        :return: Each part of the asking by its name, with what it is, its label and,
            for a condition, what it states.
        """
        answers = ViewAgreementAnswers(kept=asking.kept)
        return [answers.named_part(part=part) for part in parts]
