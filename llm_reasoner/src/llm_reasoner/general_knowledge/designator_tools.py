"""
The tool giving the comprehensive designator of an action: what its description holds
view by view, what the kinds a request names change, the fields of the executed action it
bears on, and what is not settled of it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.designator import (
    ComprehensiveDesignator,
    ComprehensiveDesignators,
    DesignatorPart,
)
from llm_reasoner.general_knowledge.description.designator_fields import (
    DesignatorField,
)
from llm_reasoner.general_knowledge.description_tools import (
    KindsAsking,
    SpecialisationInputKey,
)
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementAnswers
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    NarrowingSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    Expression,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.terms import TermName
from llm_reasoner.tools import ToolOutcome


# %% names
class DesignatorToolFile(PathEnumeration):
    """
    The file defining the tool giving a designator, named for its tool.
    """

    DESCRIBE_ACTION_DESIGNATOR = (
        Path(__file__).parent / "tool_definitions" / "describe_action_designator.json"
    )
    """
    The comprehensive designator of an action.
    """


class DesignatorResultKey(StrEnum):
    """
    The keys of what the tool giving a designator answers.
    """

    ACTION = "action"
    """
    The name of the class of the action.
    """

    REQUESTED_KINDS = "requested_kinds"
    """
    The kinds the call named, by role; null for the action in general.
    """

    GRADES = "grades"
    """
    How many parts of the designator are backed in each way.
    """

    VIEWS = "views"
    """
    The views the designator holds.
    """

    VIEW = "view"
    """
    The name of a view.
    """

    STATED_BY = "stated_by"
    """
    The models that stated the parts of a view.
    """

    PART_COUNT = "part_count"
    """
    How many parts a view holds for the action.
    """

    ADDED_BY_KINDS = "added_by_kinds"
    """
    The parts holding only for the kinds the call named.
    """

    SET_ASIDE = "set_aside"
    """
    What the kinds set aside of the action in general.
    """

    HOLDS_INSTEAD = "holds_instead"
    """
    What takes the place of something set aside.
    """

    FIELDS = "fields"
    """
    The fields of the executed action the designator bears on.
    """

    PYTHON_FIELD = "python_field"
    """
    The name of a field on the class of the executed action.
    """

    TIE = "tie"
    """
    How a field belongs to its role or quantity.
    """

    ROLE = "role"
    """
    The role a field's value fills.
    """

    QUANTITY = "quantity"
    """
    The quantity a field takes the value of.
    """

    KIND_NAMED = "kind_named"
    """
    The kind the call names for a field's role.
    """

    ASSUMED = "assumed"
    """
    The kinds of thing assumed to fill a field's role when nothing is said.
    """

    CONDITIONS = "conditions"
    """
    The conditions of any view bearing on a field.
    """

    DEPENDENT_EFFECTS = "dependent_effects"
    """
    The causal links depending on the value a field is given.
    """

    FOLLOWS_IN_MODEL = "follows_in_model"
    """
    The variables of the dynamical model following from the value a field is given.
    """

    FIELDS_LEFT_OUT = "fields_left_out"
    """
    The fields of the executed action the description says nothing of.
    """

    NOT_SETTLED = "not_settled"
    """
    What of the designator is open, broken, disagreed on or stated only once.
    """

    OPEN_PARTS = "open_parts"
    """
    What the ontologies require of the description that it does not state.
    """

    BROKEN_RULES = "broken_rules"
    """
    The rules of the ontologies kept parts break.
    """

    DISAGREEMENTS = "disagreements"
    """
    Where two views say different things of when something holds.
    """

    ASKINGS = "askings"
    """
    The views, and changes by kinds, asked for twice, with how far the askings agree.
    """

    AGREEMENT = "agreement"
    """
    The share of the parts either asking states that both state.
    """

    STATED_ONLY_ONCE = "stated_only_once"
    """
    The parts a second asking of their view does not state.
    """

    LABEL = "label"
    """
    What a part stands for, in the words of who stated it.
    """


# %% what the tool answers with
@dataclass(kw_only=True)
class DesignatorAnswers(ViewAgreementAnswers):
    """
    One designator, as the tool states it.
    """

    designator: ComprehensiveDesignator
    """
    The designator answered from, whose description is :attr:`kept`.
    """

    def views(self) -> list[dict[str, Any]]:
        """
        :return: Each view the designator holds parts of, with who stated them and
            how many they are, in the order the views were written.
        """
        by_view: dict[str, list[DesignatorPart]] = {}
        for part in self.designator.parts:
            if part.view_name is not None:
                by_view.setdefault(part.view_name, []).append(part)
        return [
            {
                DesignatorResultKey.VIEW: view_name,
                DesignatorResultKey.STATED_BY: sorted(
                    {part.stated_by for part in parts}
                ),
                DesignatorResultKey.PART_COUNT: len(parts),
            }
            for view_name, parts in by_view.items()
        ]

    def named_parts(self, *, parts: list[DesignatorPart]) -> list[dict[str, Any]]:
        """
        :param parts: Parts of the designator.
        :return: Those that stand on their own, each by its name with its view, what
            it is, its label and its grade; the parts of a condition and narrowings
            are left out.
        """
        left_out = (
            Expression,
            RelationPattern,
            ArgumentBinding,
            NarrowingSpecification,
        )
        return [
            {
                DesignatorResultKey.VIEW: part.view_name,
                **self.named_part(part=part.fragment),
                **self.graded(value=part.part_name),
            }
            for part in parts
            if not isinstance(part.fragment, left_out)
        ]

    def narrowings(self) -> list[dict[str, Any]]:
        """
        :return: Each narrowing the description holds: what it sets aside of the
            action in general and what holds instead.
        """
        return [
            {
                DesignatorResultKey.LABEL: narrowing.label,
                DesignatorResultKey.SET_ASIDE: [
                    self.named_part(part=part) for part in narrowing.sets_aside
                ],
                DesignatorResultKey.HOLDS_INSTEAD: [
                    self.named_part(part=part) for part in narrowing.holds_instead
                ],
            }
            for narrowing in self.kept.stereotype.description.has_narrowing
        ]

    def stated_field(self, *, stated: DesignatorField) -> dict[str, Any]:
        """
        :param stated: A field of the executed action.
        :return: The field with its role or quantity, the kind named and what is
            assumed for it, and what the description says that bears on it.
        """
        role = stated.role_specification
        return {
            DesignatorResultKey.PYTHON_FIELD: stated.python_field_name,
            DesignatorResultKey.TIE: TermName(iri=stated.tie.value).local_name,
            DesignatorResultKey.ROLE: (
                None if role is None else type(role.specifies_role).__name__
            ),
            DesignatorResultKey.QUANTITY: (
                None
                if stated.parameter is None
                else self.wording.quantity(parameter=stated.parameter)
            ),
            DesignatorResultKey.KIND_NAMED: stated.requested_kind,
            DesignatorResultKey.ASSUMED: [
                TermName(iri=assumed.iri).local_name
                for assumed in stated.assumed_fillers
            ],
            DesignatorResultKey.CONDITIONS: [
                self.condition_words(stated=condition)
                for condition in stated.conditions
            ],
            DesignatorResultKey.DEPENDENT_EFFECTS: [
                link.label for link in stated.dependent_links
            ],
            DesignatorResultKey.FOLLOWS_IN_MODEL: [
                following.label for following in stated.following_variables
            ],
        }

    def not_settled(self) -> dict[str, Any]:
        """
        :return: What is open of the description itself, the rules it breaks, where
            its views disagree, how far askings agree, and what is stated only once.
        """
        designator = self.designator
        return {
            DesignatorResultKey.OPEN_PARTS: [
                self.open_part(part=part)
                for part in designator.open_parts
                if part.fragment is designator.stereotype.description
            ],
            DesignatorResultKey.BROKEN_RULES: [
                self.broken_rule(fault=fault) for fault in designator.broken_rules
            ],
            DesignatorResultKey.DISAGREEMENTS: [
                self.disagreement(found=found) for found in designator.disagreements
            ],
            DesignatorResultKey.ASKINGS: [
                {
                    DesignatorResultKey.VIEW: compared.slice_name,
                    DesignatorResultKey.AGREEMENT: (
                        None
                        if compared.agreement is None
                        else round(compared.agreement, 2)
                    ),
                }
                for compared in designator.asking_comparisons
            ],
            DesignatorResultKey.STATED_ONLY_ONCE: self.named_parts(
                parts=designator.parts_stated_only_once()
            ),
        }


# %% the tool
@dataclass(kw_only=True)
class DescribeActionDesignator(GeneralKnowledgeTool, KindsAsking):
    """
    Answers with the comprehensive designator of an action, for the action in general
    or for the kinds a call names. A model is asked for what of it is not kept. Every
    designator it gives is kept in :attr:`given`.
    """

    designators: ComprehensiveDesignators
    """
    Gives the designator of an action.
    """

    given: list[ComprehensiveDesignator] = field(default_factory=list, init=False)
    """
    The designators the tool answered with, in order.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return DesignatorToolFile.DESCRIBE_ACTION_DESIGNATOR

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kinds = None
        if SpecialisationInputKey.KINDS in arguments:
            kinds = self.kinds_asked_about(profile=profile, arguments=arguments)
        if isinstance(kinds, ToolOutcome):
            return kinds
        designator = self.designators.designator(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION], kinds=kinds
        )
        self.given.append(designator)
        answers = DesignatorAnswers(kept=designator.kept, designator=designator)
        return ToolOutcome(
            content={
                DesignatorResultKey.ACTION: arguments[GeneralKnowledgeInputKey.ACTION],
                DesignatorResultKey.REQUESTED_KINDS: (
                    None if kinds is None else dict(kinds.kind_by_role)
                ),
                DesignatorResultKey.GRADES: dict(
                    Counter(part.grade.value for part in designator.parts)
                ),
                DesignatorResultKey.VIEWS: answers.views(),
                DesignatorResultKey.ADDED_BY_KINDS: answers.named_parts(
                    parts=designator.parts_added_by_kinds()
                ),
                DesignatorResultKey.SET_ASIDE: answers.narrowings(),
                DesignatorResultKey.FIELDS: [
                    answers.stated_field(stated=stated) for stated in designator.fields
                ],
                DesignatorResultKey.FIELDS_LEFT_OUT: designator.field_names_left_out,
                DesignatorResultKey.NOT_SETTLED: answers.not_settled(),
            }
        )
