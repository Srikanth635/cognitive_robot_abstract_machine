"""
Setting a table for two as its tests need it: the instructions a model wrote for it and
what it needs as a model would state it, with a place setting as a frame of its own.
"""

from __future__ import annotations

from enum import StrEnum

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.fragment_decoder import ConceptPrefix
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    SupportRole,
    ThemeRole,
)
from llm_reasoner.planner.instructions import InstructionStep, WrittenInstructions


# %% names
class TableForTwo(StrEnum):
    """
    The activity and the names its statement gives its frames and the slot between
    them.
    """

    ACTIVITY = "set a table for two"
    """
    The activity, in the caller's words.
    """

    TABLE_SET = "table_set_for_two"
    """
    The frame of the activity as a whole.
    """

    PLACE_SETTING = "place_setting"
    """
    The frame of what each person gets.
    """

    PLACE_SETTINGS_SLOT = "place_settings_slot"
    """
    The slot of the activity's frame that takes the place settings.
    """


class NeededThing(StrEnum):
    """
    The things the statement names, each by the key of its slot.
    """

    PLATE = "plate"
    """
    Needed once in every place setting.
    """

    FORK = "fork"
    """
    Needed once in every place setting.
    """

    SPOON = "spoon"
    """
    Optional in a place setting.
    """

    TABLE = "table"
    """
    Needed once for the activity.
    """


# %% the instructions
def instructions() -> WrittenInstructions:
    """
    :return: Instructions for the activity as a model wrote them.
    """
    return WrittenInstructions(
        task=TableForTwo.ACTIVITY,
        steps=[
            InstructionStep(
                instruction="Fetch two plates and set one in front of each seat.",
                detail="",
            ),
            InstructionStep(
                instruction="Fetch two forks and put one to the left of each plate.",
                detail="",
            ),
            InstructionStep(
                instruction="Fetch two spoons and put one to the right of each plate.",
                detail="Skip this step if the meal needs no spoon.",
            ),
        ],
        assumptions=["The meal is an everyday one."],
        result="Each of the two seats has a plate with a fork on its left.",
        client_identity="a model",
        repairs=0,
    )


# %% the parts of the statement
def thing(
    *, key: NeededThing, role: type, kind: str, minimum_count: int
) -> list[dict[str, Any]]:
    """
    :return: What a statement holds of one kind of thing: what it is, its role in the
        activity, the two joined, and a slot taking at most one of it.
    """
    return [
        {
            FragmentKey.IDENTIFIER: f"{key}_entity",
            FragmentKey.TYPE: EntitySpecification.__name__,
            FragmentKey.LABEL: f"a {key}",
        },
        {
            FragmentKey.IDENTIFIER: f"{key}_role",
            FragmentKey.TYPE: role.__name__,
            FragmentKey.LABEL: f"what the {key} is in the activity",
        },
        {
            FragmentKey.IDENTIFIER: f"{key}_specification",
            FragmentKey.TYPE: RoleSpecification.__name__,
            FragmentKey.LABEL: f"the {key}",
            "specifies_role": f"{key}_role",
            "has_entity_specification": f"{key}_entity",
        },
        {
            FragmentKey.IDENTIFIER: slot_name(key=key),
            FragmentKey.TYPE: SlotDefinition.__name__,
            FragmentKey.LABEL: f"the {key}",
            "slot_key": key.value,
            "stands_for_role": f"{key}_specification",
            "minimum_count": minimum_count,
            "maximum_count": 1,
            "default_entity": [f"{ConceptPrefix.HYPOTHESIS}:{kind}"],
        },
    ]


def slot_name(*, key: NeededThing) -> str:
    """
    :return: The name the statement gives the slot of the thing.
    """
    return f"{key}_slot"


def needs_statement(*, people: int = 2) -> dict[str, Any]:
    """
    :return: A statement of what the activity needs that holds together: a place
        setting with a plate, a fork and an optional spoon, and a table taking that
        many place settings.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: TableForTwo.PLACE_SETTING,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "a place setting for one person",
                "has_slot": [
                    slot_name(key=NeededThing.PLATE),
                    slot_name(key=NeededThing.FORK),
                    slot_name(key=NeededThing.SPOON),
                ],
            },
            *thing(
                key=NeededThing.PLATE,
                role=ThemeRole,
                kind="DinnerPlate",
                minimum_count=1,
            ),
            *thing(key=NeededThing.FORK, role=ThemeRole, kind="Fork", minimum_count=1),
            *thing(
                key=NeededThing.SPOON, role=ThemeRole, kind="Spoon", minimum_count=0
            ),
            {
                FragmentKey.IDENTIFIER: TableForTwo.TABLE_SET,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "a table set for two",
                "has_slot": [
                    slot_name(key=NeededThing.TABLE),
                    TableForTwo.PLACE_SETTINGS_SLOT,
                ],
            },
            *thing(
                key=NeededThing.TABLE,
                role=SupportRole,
                kind="DiningTable",
                minimum_count=1,
            ),
            {
                FragmentKey.IDENTIFIER: TableForTwo.PLACE_SETTINGS_SLOT,
                FragmentKey.TYPE: SlotDefinition.__name__,
                FragmentKey.LABEL: "the place settings",
                "slot_key": "place setting",
                "filler_frame": TableForTwo.PLACE_SETTING,
                "minimum_count": people,
                "maximum_count": people,
            },
        ]
    }
