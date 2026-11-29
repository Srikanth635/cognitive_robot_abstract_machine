"""
The slices a description is specialised by for the kinds a request names: each states
only what those kinds change of a view the description holds in general.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration

from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
    SlicePart,
)
from llm_reasoner.general_knowledge.description.views import (
    DescriptionFieldOfView,
    DescriptionViews,
    FieldOutsideView,
    ViewName,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    NarrowingSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
    SlotOverride,
)


# %% names
class SpecialisationSuffix(StrEnum):
    """
    What tells the name of a specialising slice from the name of the view it is of.
    """

    FOR_KINDS = "_for_kinds"
    """
    Follows the name of a view in the name of the slice stating what kinds change of
    it.
    """


class SpecialisationBriefFile(PathEnumeration):
    """
    The files telling a model what each specialising slice is.
    """

    FRAME = Path(__file__).parent / "prompts" / "frame_for_kinds_brief.md"
    """
    What the frame of a narrower kind of an action is and which parts it is stated in.
    """

    VIEW = Path(__file__).parent / "prompts" / "view_for_kinds_brief.md"
    """
    What stating a view anew for a narrower kind of an action is: only what changes.
    """

    ADDITIONS_BESIDE = Path(__file__).parent / "prompts" / "additions_beside_brief.md"
    """
    How what is added stands in a view whose parts stand beside one another.
    """

    PARTS_IN_PLACE = Path(__file__).parent / "prompts" / "parts_in_place_brief.md"
    """
    How a view holding parts that exist once is changed: such a part is stated anew
    whole, in place of the one set aside.
    """


class SpecialisationSection(StrEnum):
    """
    What a specialising slice adds to its brief.
    """

    REQUESTED_KINDS = "The request names these kinds, each for what fills a role:"
    """
    Introduces the kinds the request names.
    """


# %% the slices
@dataclass(frozen=True, kw_only=True)
class SpecialisationViews:
    """
    The slices a description is specialised by for the kinds a request names.
    """

    @classproperty
    def narrowed_views(cls) -> tuple[DescriptionSlice, ...]:
        """
        The views whose parts a narrower action adds to and sets aside.
        """
        return (
            DescriptionViews.force_dynamics,
            DescriptionViews.image_schemas,
            DescriptionViews.causal_model,
            DescriptionViews.goals_and_objectives,
            DescriptionViews.failure_and_recovery,
        )

    @classmethod
    def change_brief_file(cls, *, view: DescriptionSlice) -> SpecialisationBriefFile:
        """
        :param view: One of :attr:`narrowed_views`.
        :return: The file telling how the kinds change the parts of the view: in
            place for the goals and objectives, whose parts exist once, and beside
            what is held for every other view.
        """
        if view.name == ViewName.GOALS_AND_OBJECTIVES:
            return SpecialisationBriefFile.PARTS_IN_PLACE
        return SpecialisationBriefFile.ADDITIONS_BESIDE

    @staticmethod
    def name_for_kinds(*, view_name: str) -> str:
        """
        :param view_name: The name of a view.
        :return: The name of the slice stating what kinds change of the view.
        """
        return f"{view_name}{SpecialisationSuffix.FOR_KINDS}"

    @classmethod
    def view_for_kinds(
        cls, *, view: DescriptionSlice, kinds: RequestedKinds
    ) -> DescriptionSlice:
        """
        :param view: A view the description holds for the action in general.
        :param kinds: The kinds a request names.
        :return: The slice stating what the kinds change of the view: the parts they
            add, in the view's own types, and the parts of the description in general
            they set aside. It may state nothing.
        """
        return DescriptionSlice(
            name=cls.name_for_kinds(view_name=view.name),
            brief="\n\n".join(
                (
                    SpecialisationBriefFile.VIEW.read_text().strip(),
                    cls.change_brief_file(view=view).read_text().strip(),
                    view.brief,
                    f"{SpecialisationSection.REQUESTED_KINDS}\n{kinds.worded()}",
                )
            ),
            parts=(
                *view.parts,
                SlicePart(
                    description_field=DescriptionFieldOfView.NARROWING,
                    required_classes=(NarrowingSpecification,),
                ),
            ),
            stated_classes=(*view.stated_classes, NarrowingSpecification),
            extended_fields=view.extended_fields,
            left_out_fields=view.left_out_fields,
            may_state_nothing=True,
        )

    @classmethod
    def frame_for_kinds(cls, *, kinds: RequestedKinds) -> DescriptionSlice:
        """
        :param kinds: The kinds a request names.
        :return: The slice of the frame of the narrower action: a frame whose parent
            is the frame of the action, with what it overrides and adds.
        """
        shown_here = (FieldOutsideView.PARENT_FRAME, FieldOutsideView.SLOT_OVERRIDE)
        return DescriptionSlice(
            name=cls.name_for_kinds(view_name=ViewName.FRAME),
            brief="\n\n".join(
                (
                    SpecialisationBriefFile.FRAME.read_text().strip(),
                    f"{SpecialisationSection.REQUESTED_KINDS}\n{kinds.worded()}",
                )
            ),
            parts=(
                SlicePart(
                    description_field=DescriptionFieldOfView.PERSPECTIVE,
                    required_classes=(FrameDefinition,),
                ),
            ),
            stated_classes=(
                FrameDefinition,
                SlotOverride,
                SlotDefinition,
                ConditionSpecification,
                *DescriptionViews.condition_classes,
            ),
            left_out_fields=tuple(
                left_out for left_out in FieldOutsideView if left_out not in shown_here
            ),
        )
