"""
The tools reading the description of an action specialised for the kinds a request
names: what those kinds change of what is assumed for the action's slots, and what they
add to and set aside of a view, as a language model stated it.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.exceptions import ViewNotKnown
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import ViewName
from llm_reasoner.general_knowledge.description_tools import (
    KindsAsking,
)
from llm_reasoner.general_knowledge.frame_tools import FrameAnswers, FrameResultKey
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeTool,
)
from llm_reasoner.general_knowledge.view_agreement_tools import ViewAgreementAnswers
from llm_reasoner.general_knowledge.view_asking_tools import ViewAskingInputKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    NarrowingSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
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
class SpecialisationToolFile(PathEnumeration):
    """
    The files defining the tools reading a specialised description, each named for
    its tool.
    """

    DESCRIBE_FRAME_FOR_KINDS = (
        Path(__file__).parent / "tool_definitions" / "describe_frame_for_kinds.json"
    )
    """
    The frame of the action for the kinds a request names.
    """

    LIST_CHANGES_FOR_KINDS = (
        Path(__file__).parent / "tool_definitions" / "list_changes_for_kinds.json"
    )
    """
    What the kinds a request names add to and set aside of one view.
    """


class SpecialisationResultKey(StrEnum):
    """
    The keys of what the tool reading a specialised frame answers beyond those of the
    frame in general.
    """

    PARENT_FRAME = "general_frame"
    """
    What the frame of the action in general is a stereotype of.
    """

    REQUESTED_KINDS = "requested_kinds"
    """
    The kinds the request names, by role.
    """

    GIVEN_KIND = "given_kind"
    """
    The kind the request names for a slot's role.
    """

    ASSUMED_IN_GENERAL = "assumed_in_general"
    """
    The kinds of thing assumed for a slot by the frame of the action in general.
    """

    CHANGED = "changed"
    """
    Whether the narrower frame assumes something else for a slot than the general one.
    """

    OWN_SLOTS = "own_slots"
    """
    The slots the narrower frame has beyond those it takes over.
    """

    STATED_BY = "stated_by"
    """
    The model that stated what the kinds change.
    """

    VIEW = "view"
    """
    The name of the view whose changes are listed.
    """

    ADDED = "added"
    """
    The parts the kinds add to a view.
    """

    SET_ASIDE = "set_aside"
    """
    The parts of the description in general that do not hold for the narrower action.
    """

    HOLDS_INSTEAD = "holds_instead"
    """
    The parts holding for the narrower action in place of what is set aside.
    """

    LABEL = "label"
    """
    Why a part is set aside, in the words of who stated it.
    """


# %% what the tool answers with
@dataclass(kw_only=True)
class SpecialisedFrameAnswers(FrameAnswers):
    """
    The frame of one kept specialisation, as the tool states its parts.
    """

    kinds: RequestedKinds
    """
    The kinds the description is specialised for.
    """

    def inherited_slot(
        self, *, narrower: FrameDefinition, stated: SlotDefinition
    ) -> dict[str, Any]:
        """
        :param narrower: The frame of the narrower action.
        :param stated: A slot the narrower frame takes over from the general one.
        :return: The slot as the general frame states it, with the kind the request
            names for its role, what is assumed for it now and whether that changed.
        """
        general = self.slot(stated=stated)
        assumed = [
            TermName(iri=kind.iri).local_name
            for kind in self.queries.assumed_fillers(frame=narrower, slot=stated)
        ]
        role_name = general[FrameResultKey.ROLE]
        given = (
            TermName(iri=self.kinds.concept(role_name=role_name).iri).local_name
            if role_name in self.kinds.kind_by_role
            else None
        )
        return {
            **general,
            SpecialisationResultKey.GIVEN_KIND: given,
            SpecialisationResultKey.ASSUMED_IN_GENERAL: general[FrameResultKey.ASSUMED],
            FrameResultKey.ASSUMED: [] if given else assumed,
            SpecialisationResultKey.CHANGED: (
                given is None and assumed != general[FrameResultKey.ASSUMED]
            ),
        }


# %% the tools
@dataclass(kw_only=True)
class KindsTool(GeneralKnowledgeTool, KindsAsking, ABC):
    """
    A tool answering only about an action for the kinds a request names.
    """

    specialisations: Specialisations
    """
    Gives the description of an action specialised for the kinds a request names.
    """


@dataclass(kw_only=True)
class DescribeFrameForKinds(KindsTool):
    """
    Answers what the kinds a request names change of the frame of an action. A model
    is asked where no specialisation for those kinds is kept.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return SpecialisationToolFile.DESCRIBE_FRAME_FOR_KINDS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kinds = self.kinds_asked_about(profile=profile, arguments=arguments)
        if isinstance(kinds, ToolOutcome):
            return kinds
        kept = self.specialisations.current_specialisation(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION], kinds=kinds
        )
        return ToolOutcome(content=self._described(kept=kept, kinds=kinds))

    @staticmethod
    def _described(*, kept: KeptDescription, kinds: RequestedKinds) -> dict[str, Any]:
        """
        :return: The narrower frame: what it and its parent are stereotypes of, the
            requested kinds, the slots taken over with what is assumed now, its own
            slots, its further conditions and the model that stated it.
        """
        answers = SpecialisedFrameAnswers(kept=kept, kinds=kinds)
        general = answers.queries.frame()
        narrower = answers.queries.narrower_frame()
        writers = [
            written.client_identity
            for written in kept.record.slices
            if written.slice_name
            == SpecialisationViews.name_for_kinds(view_name=ViewName.FRAME)
        ]
        return {
            FrameResultKey.FRAME: narrower.label,
            SpecialisationResultKey.PARENT_FRAME: general.label,
            SpecialisationResultKey.REQUESTED_KINDS: dict(kinds.kind_by_role),
            FrameResultKey.SLOTS: [
                answers.inherited_slot(narrower=narrower, stated=stated)
                for stated in general.has_slot
            ],
            SpecialisationResultKey.OWN_SLOTS: [
                answers.slot(stated=stated) for stated in narrower.has_slot
            ],
            FrameResultKey.FILLER_CONDITIONS: [
                answers.condition_words(stated=condition)
                for condition in narrower.filler_condition
            ],
            SpecialisationResultKey.STATED_BY: ", ".join(dict.fromkeys(writers)),
        }


@dataclass(kw_only=True)
class ListChangesForKinds(KindsTool):
    """
    Answers what the kinds a request names add to one view of an action and what they
    set aside of it. A model is asked where that is not kept for those kinds. A call
    naming a view that cannot be narrowed returns that as an error the model can
    correct.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return SpecialisationToolFile.LIST_CHANGES_FOR_KINDS

    def run(self, *, arguments: Mapping[str, Any]) -> ToolOutcome:
        profile = self._profile_asked_about(arguments=arguments)
        if isinstance(profile, ToolOutcome):
            return profile
        kinds = self.kinds_asked_about(profile=profile, arguments=arguments)
        if isinstance(kinds, ToolOutcome):
            return kinds
        views = {view.name: view for view in SpecialisationViews.narrowed_views}
        view_name = arguments[ViewAskingInputKey.VIEW]
        if view_name not in views:
            return ToolOutcome.from_exception(
                error=ViewNotKnown(view_name=view_name, view_names=list(views))
            )
        kept = self.specialisations.current_specialisation(
            action_class_name=arguments[GeneralKnowledgeInputKey.ACTION],
            kinds=kinds,
            views=[views[view_name]],
        )
        return ToolOutcome(
            content={
                SpecialisationResultKey.VIEW: view_name,
                SpecialisationResultKey.REQUESTED_KINDS: dict(kinds.kind_by_role),
                **self._changes(
                    kept=kept,
                    slice_name=SpecialisationViews.name_for_kinds(view_name=view_name),
                ),
            }
        )

    @staticmethod
    def _changes(*, kept: KeptDescription, slice_name: str) -> dict[str, Any]:
        """
        :param kept: A specialised description.
        :param slice_name: The name of the slice stating what the kinds change of a
            view.
        :return: The parts that slice added, the parts it set aside with what holds
            instead, and the model that stated them.
        """
        (written,) = [
            recorded
            for recorded in kept.record.slices
            if recorded.slice_name == slice_name
        ]
        named = kept.stereotype.fragments_by_identifier()
        stated = [named[name] for name in written.stated_names]
        answers = ViewAgreementAnswers(kept=kept)
        grade = kept.record.grade.value
        left_out = (
            Expression,
            RelationPattern,
            ArgumentBinding,
            NarrowingSpecification,
        )
        return {
            SpecialisationResultKey.ADDED: [
                {**answers.named_part(part=part), GradedValueKey.GRADE: grade}
                for part in stated
                if not isinstance(part, left_out)
            ],
            SpecialisationResultKey.SET_ASIDE: [
                {
                    SpecialisationResultKey.LABEL: narrowing.label,
                    GradedValueKey.GRADE: grade,
                    SpecialisationResultKey.SET_ASIDE: [
                        answers.named_part(part=part) for part in narrowing.sets_aside
                    ],
                    SpecialisationResultKey.HOLDS_INSTEAD: [
                        answers.named_part(part=part)
                        for part in narrowing.holds_instead
                    ],
                }
                for narrowing in stated
                if isinstance(narrowing, NarrowingSpecification)
            ],
            SpecialisationResultKey.STATED_BY: written.client_identity,
        }
