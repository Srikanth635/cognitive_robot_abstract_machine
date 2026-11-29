"""
The tool reading the frame of an action: its slots, what each stands for, which have to
be filled and what is assumed for them when nothing is said, as a language model stated
it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.frame_queries import FrameQueries
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import TermName


# %% names
class FrameToolFile(PathEnumeration):
    """
    The files defining the tools reading the frame, each named for its tool.
    """

    DESCRIBE_ACTION_FRAME = (
        Path(__file__).parent / "tool_definitions" / "describe_action_frame.json"
    )
    """
    The slots of the frame with what is assumed for them.
    """


class FrameResultKey(StrEnum):
    """
    The keys of what the tool reading the frame answers.
    """

    FRAME = "frame"
    """
    What the frame is a stereotype of, in the words of who stated it.
    """

    SLOTS = "slots"
    """
    The slots of the frame.
    """

    LABEL = "label"
    """
    What a fragment stands for, in the words of who stated it.
    """

    ROLE = "role"
    """
    The role of the action a slot stands for.
    """

    QUANTITY = "quantity"
    """
    The quantity of the action a slot stands for.
    """

    REQUIRED = "required"
    """
    Whether a slot has to be filled before the action can be carried out.
    """

    AT_MOST = "at_most"
    """
    The most fillers a slot takes.
    """

    ASSUMED = "assumed"
    """
    The kinds of thing assumed to fill a slot when nothing is said.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where the value of a quantity has to come from.
    """

    PYTHON_FIELD = "python_field"
    """
    The field of the executed action that sets a quantity.
    """

    FILLER_CONDITIONS = "filler_conditions"
    """
    The conditions the fillers of the slots have to meet together.
    """

    LEFT_UNSAID = "may_be_left_unsaid"
    """
    The keys of the slots something is assumed for.
    """


# %% what the tool answers with
@dataclass(kw_only=True)
class FrameAnswers(ViewAnswers):
    """
    The frame of one kept description, as the tool states its parts.
    """

    @property
    def queries(self) -> FrameQueries:
        """
        The queries over the description's frame.
        """
        return FrameQueries(stereotype=self.kept.stereotype)

    def slot(self, *, stated: SlotDefinition) -> dict[str, Any]:
        """
        :param stated: A slot of the frame.
        :return: The slot: its key with its grade, its label, the role or the quantity
            it stands for, whether it has to be filled, how many fillers it takes at
            most, what is assumed for it, and for a quantity where its value has to
            come from and the field of the executed action that sets it.
        """
        role = stated.stands_for_role
        parameter = stated.stands_for_parameter
        return {
            **self.graded(value=stated.slot_key),
            FrameResultKey.LABEL: stated.label,
            FrameResultKey.ROLE: (
                None if role is None else type(role.specifies_role).__name__
            ),
            FrameResultKey.QUANTITY: (
                None
                if parameter is None
                else self.wording.quantity(parameter=parameter)
            ),
            FrameResultKey.REQUIRED: bool(stated.minimum_count),
            FrameResultKey.AT_MOST: stated.maximum_count,
            FrameResultKey.ASSUMED: [
                TermName(iri=assumed.iri).local_name
                for assumed in stated.default_entity
            ],
            FrameResultKey.REQUIRED_ORIGIN: (
                None
                if parameter is None
                else self.required_origin_name(parameter=parameter)
            ),
            FrameResultKey.PYTHON_FIELD: (
                None
                if parameter is None
                else self.setting_field_name(parameter=parameter)
            ),
        }


# %% the tools
@dataclass(kw_only=True)
class DescribeActionFrame(DescriptionViewTool):
    """
    Answers which slots the frame of an action has and what is assumed for them.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return FrameToolFile.DESCRIBE_ACTION_FRAME

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.frame,)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = FrameAnswers(kept=kept)
        queries = answers.queries
        frame = queries.frame()
        return {
            FrameResultKey.FRAME: frame.label,
            FrameResultKey.SLOTS: [
                answers.slot(stated=stated) for stated in frame.has_slot
            ],
            FrameResultKey.FILLER_CONDITIONS: [
                answers.condition_words(stated=condition)
                for condition in frame.filler_condition
            ],
            FrameResultKey.LEFT_UNSAID: [
                defaulted.slot_key for defaulted in queries.slots_with_default()
            ],
        }


# %% the catalogue
@dataclass(kw_only=True)
class FrameToolCatalogue:
    """
    The tools reading the frame of an action.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        return [
            DescribeActionFrame(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
        ]
