"""
The slices of a pouring's description the general knowledge tests write, with statements
of them that hold together.
"""

from __future__ import annotations

from enum import StrEnum

import pytest

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.slice_writer import (
    SliceWriter,
    SliceWriterFile,
)
from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
    SlicePart,
)
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
    StereotypeIdentifier,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    PathElement,
    SourcePathGoalSchema,
    SupportSchema,
)
from llm_reasoner.tools import ToolRequest

from ..scripted_client import ScriptedToolClient
from .action_names import ActionName


# %% names
class TestedSliceName(StrEnum):
    """
    The slices the tests write.
    """

    IMAGE_SCHEMAS = "image_schemas"
    """
    The containment and the path of what the action moves.
    """

    SUPPORT = "support"
    """
    What carries what while the action is carried out.
    """


class RoleName(StrEnum):
    """
    The roles of a pouring whose fillers the tested statements refer to.
    """

    SOURCE = "PouringSourceRole"
    """
    The container poured from.
    """

    DESTINATION = "PouringDestinationRole"
    """
    The container poured into.
    """

    THEME = "PouringThemeRole"
    """
    What is poured.
    """

    MANIPULATOR = "PouringManipulatorRole"
    """
    What holds and tilts the source.
    """


# %% the slices
def filler_names() -> dict[RoleName, str]:
    """
    :return: The name a stereotype gives the specification of what fills each role,
        by the role.
    """
    return {role: role + StereotypeIdentifier.FILLER_SUFFIX for role in RoleName}


def image_schemas_slice() -> DescriptionSlice:
    """
    :return: A slice stating how the poured material is contained and where it moves,
        whatever the phase.
    """
    return DescriptionSlice(
        name=TestedSliceName.IMAGE_SCHEMAS,
        brief="The image schemas of the action: what contains what, and the path "
        "the moved thing takes from its source to its goal.",
        parts=(
            SlicePart(
                description_field="has_perspective",
                required_classes=(ContainmentSchema, SourcePathGoalSchema),
            ),
        ),
        stated_classes=(
            ContainmentSchema,
            SourcePathGoalSchema,
            PathElement,
            EntitySpecification,
        ),
        left_out_fields=("at_phase",),
    )


def support_slice() -> DescriptionSlice:
    """
    :return: A slice stating what carries what while the action is carried out.
    """
    return DescriptionSlice(
        name=TestedSliceName.SUPPORT,
        brief="What supports what during the action.",
        parts=(
            SlicePart(
                description_field="has_perspective",
                required_classes=(SupportSchema,),
            ),
        ),
        stated_classes=(SupportSchema, EntitySpecification),
    )


# %% statements of them
def statement_turn(statement: dict) -> ModelTurn:
    """
    :return: A turn of a model stating fragments by its tool.
    """
    tool = GiveAnswer(definition_file=SliceWriterFile.STATE_FRAGMENTS).definition
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id="call", tool_name=tool.name, arguments=statement)
        ]
    )


def image_schema_statement(fillers: dict[RoleName, str]) -> dict:
    """
    :return: A statement of a pouring's containment and path that holds together: the
        source contains what is poured, which moves through the source's mouth to the
        destination.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: "held_in_source",
                FragmentKey.TYPE: ContainmentSchema.__name__,
                FragmentKey.LABEL: "the source holds what is poured",
                "container": fillers[RoleName.SOURCE],
                "content": fillers[RoleName.THEME],
            },
            {
                FragmentKey.IDENTIFIER: "flow_path",
                FragmentKey.TYPE: SourcePathGoalSchema.__name__,
                FragmentKey.LABEL: "what is poured moves into the destination",
                "source": fillers[RoleName.SOURCE],
                "goal": fillers[RoleName.DESTINATION],
                "theme": fillers[RoleName.THEME],
                "has_path_element": ["over_the_mouth"],
            },
            {
                FragmentKey.IDENTIFIER: "over_the_mouth",
                FragmentKey.TYPE: PathElement.__name__,
                FragmentKey.LABEL: "leaving the source over its mouth",
                "location": "source_mouth",
                "position": 1,
            },
            {
                FragmentKey.IDENTIFIER: "source_mouth",
                FragmentKey.TYPE: EntitySpecification.__name__,
                FragmentKey.LABEL: "the mouth of the source",
                "working_part_of": [fillers[RoleName.SOURCE]],
            },
        ]
    }


def support_statement(fillers: dict[RoleName, str]) -> dict:
    """
    :return: A statement of a pouring's support that holds together: a surface carries
        the destination.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: "destination_rests",
                FragmentKey.TYPE: SupportSchema.__name__,
                FragmentKey.LABEL: "a surface carries the destination",
                "supporter": "surface",
                "supported": fillers[RoleName.DESTINATION],
            },
            {
                FragmentKey.IDENTIFIER: "surface",
                FragmentKey.TYPE: EntitySpecification.__name__,
                FragmentKey.LABEL: "the surface the destination stands on",
            },
        ]
    }


# %% writing a slice with a model that states fixed statements
def stated_pouring(profiles: ActionProfiles) -> ActionStereotype:
    """
    :return: A new stereotype of a pouring holding what the ontologies state.
    """
    return ActionStereotypes(profiles=profiles).stated_stereotype(
        action_class_name=ActionName.POURING
    )


def writer_stating(
    profiles: ActionProfiles, suite: StereotypeSuite, statements: list[dict], **options
) -> SliceWriter:
    """
    :return: A writer whose model states those statements, one per asking.
    """
    return SliceWriter(
        profiles=profiles,
        client=ScriptedToolClient(
            turns=[statement_turn(stated) for stated in statements]
        ),
        suite=suite,
        **options,
    )


def entry_named(statement: dict, name: str) -> dict:
    """
    :return: The entry of the statement for the fragment of that name.
    """
    (entry,) = [
        entry
        for entry in statement[FragmentKey.FRAGMENTS]
        if entry[FragmentKey.IDENTIFIER] == name
    ]
    return entry


def refusal_problems(
    profiles: ActionProfiles,
    suite: StereotypeSuite,
    stereotype: ActionStereotype,
    description_slice: DescriptionSlice,
    statement: dict,
) -> list[str]:
    """
    :return: Why the statement of the slice is refused, with no repair allowed.
    """
    with pytest.raises(AnswerRepairsExhausted) as refused:
        writer_stating(profiles, suite, [statement], max_repairs=0).write(
            stereotype=stereotype, description_slice=description_slice
        )
    return refused.value.last_rejection.problems
