"""
Setting a table for two as its tests need it: the instructions a model wrote for it,
what it needs as a model would state it, with a place setting as a frame of its own,
how the things of a place setting are arranged, and what one home changes of both.
"""

from __future__ import annotations

from enum import StrEnum

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.fragment_decoder import ConceptPrefix
from llm_reasoner.ontology.vocabulary.generated.compositions.composite_actions import (
    ActivityStep,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
    ConditionSpecification,
    EntitySpecification,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
    SlotOverride,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    ArgumentDefinition,
    DestinationRole,
    RelationDefinition,
    RelationPattern,
    SupportRole,
    ThemeRole,
)
from llm_reasoner.planner.instructions import InstructionStep, WrittenInstructions
from llm_reasoner.planner.step_account import AccountKey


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

    SEAT = "seat"
    """
    Where a place setting is laid, and where its things are seen from.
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
            FragmentKey.IDENTIFIER: entity_name(key=key),
            FragmentKey.TYPE: EntitySpecification.__name__,
            FragmentKey.LABEL: f"a {key}",
        },
        {
            FragmentKey.IDENTIFIER: f"{key}_role",
            FragmentKey.TYPE: role.__name__,
            FragmentKey.LABEL: f"what the {key} is in the activity",
        },
        {
            FragmentKey.IDENTIFIER: specification_name(key=key),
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
            "stands_for_role": specification_name(key=key),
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
        setting with a plate, a fork and an optional spoon laid at a seat, and a table
        taking that many place settings.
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
                    slot_name(key=NeededThing.SEAT),
                ],
            },
            *thing(
                key=NeededThing.SEAT,
                role=DestinationRole,
                kind="Seat",
                minimum_count=1,
            ),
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


# %% the arrangement
class ArrangementName(StrEnum):
    """
    The names the statement of the arrangement gives its conditions.
    """

    PLATE_IN_FRONT_OF_SEAT = "plate_in_front_of_seat"
    """
    The plate lies straight ahead of the seat.
    """

    FORK_LEFT_OF_PLATE = "fork_left_of_plate"
    """
    The fork lies to the left of the plate, seen from the seat.
    """


class RestingName(StrEnum):
    """
    The name the statement of the arrangement gives the condition it may state on the
    frame of the activity as a whole.
    """

    PLATE_ON_TABLE = "plate_on_table"
    """
    The table supports the plate.
    """


def entity_name(*, key: NeededThing) -> str:
    """
    :return: The name the statement of needs gives what the thing is.
    """
    return f"{key}_entity"


def position(
    *,
    name: ArrangementName | RestingName,
    held: RelationDefinition,
    related: list[tuple[ArgumentDefinition, NeededThing]],
) -> dict[str, Any]:
    """
    :return: A condition saying that the relation holds of the things after the
        activity, each bound to the argument beside it.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: ConditionSpecification.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "has_expression": [
            {
                FragmentKey.TYPE: AtomicCondition.__name__,
                "in_scope": [StateScope.POST_STATE.name],
                "has_pattern": {
                    FragmentKey.TYPE: RelationPattern.__name__,
                    "uses_relation": held.name,
                    "has_argument_binding": [
                        {
                            FragmentKey.TYPE: ArgumentBinding.__name__,
                            "binds_argument": argument.name,
                            "binds_entity": entity_name(key=key),
                        }
                        for argument, key in related
                    ],
                },
            }
        ],
    }


def arrangement_statement(*, resting_on_the_table: bool = False) -> dict[str, Any]:
    """
    :param resting_on_the_table: Whether the statement also says, on the frame of the
        activity as a whole, that the table supports the plate.
    :return: A statement of how a place setting is arranged that holds together: the
        plate in front of the seat and the fork to its left, given to the frame of the
        place setting as the conditions its fillers meet together.
    """
    on_the_table = (
        [
            {
                FragmentKey.IDENTIFIER: TableForTwo.TABLE_SET,
                FragmentKey.TYPE: FrameDefinition.__name__,
                "filler_condition": [
                    position(
                        name=RestingName.PLATE_ON_TABLE,
                        held=RelationDefinition.SUPPORTS,
                        related=[
                            (ArgumentDefinition.SUPPORTS_ARGUMENT1, NeededThing.TABLE),
                            (ArgumentDefinition.SUPPORTS_ARGUMENT2, NeededThing.PLATE),
                        ],
                    )
                ],
            }
        ]
        if resting_on_the_table
        else []
    )
    return {
        FragmentKey.FRAGMENTS: [
            *on_the_table,
            {
                FragmentKey.IDENTIFIER: TableForTwo.PLACE_SETTING,
                FragmentKey.TYPE: FrameDefinition.__name__,
                "filler_condition": [
                    position(
                        name=ArrangementName.PLATE_IN_FRONT_OF_SEAT,
                        held=RelationDefinition.IN_FRONT_OF,
                        related=[
                            (
                                ArgumentDefinition.IN_FRONT_OF_ARGUMENT1,
                                NeededThing.PLATE,
                            ),
                            (
                                ArgumentDefinition.IN_FRONT_OF_ARGUMENT2,
                                NeededThing.SEAT,
                            ),
                        ],
                    ),
                    position(
                        name=ArrangementName.FORK_LEFT_OF_PLATE,
                        held=RelationDefinition.LEFT_OF,
                        related=[
                            (ArgumentDefinition.LEFT_OF_ARGUMENT1, NeededThing.FORK),
                            (ArgumentDefinition.LEFT_OF_ARGUMENT2, NeededThing.PLATE),
                            (ArgumentDefinition.LEFT_OF_ARGUMENT3, NeededThing.SEAT),
                        ],
                    ),
                ],
            },
        ]
    }


# %% the activity in one home
class HomeFrame(StrEnum):
    """
    The names the statement for one home gives its frames.
    """

    PLACE_SETTING = "place_setting_here"
    """
    The frame of a place setting in the home.
    """

    TABLE_SET = "table_set_here"
    """
    The frame of the activity as a whole in the home.
    """


class HeldKind(StrEnum):
    """
    The kinds of thing the home of the tests holds, as it names them.
    """

    PLATE = "Plate"
    """
    What the home has for a plate.
    """

    FORK = "Fork"
    """
    What the home has for a fork.
    """

    SEAT = "Seat"
    """
    What the home has for a seat.
    """

    TABLE = "DiningTable"
    """
    What the home has for a table.
    """


def override_name(*, key: NeededThing) -> str:
    """
    :return: The name the statement for one home gives its override of the thing's
        slot.
    """
    return f"{key}_here"


def override(*, key: NeededThing, kind: str | None, reason: str) -> dict[str, Any]:
    """
    :return: An override of the thing's slot saying that the kind fills it in this
        home, or that nothing does when no kind is given, with the reason.
    """
    filled = (
        {"suppress_default": True}
        if kind is None
        else {"replacement_entity": [f"{ConceptPrefix.HYPOTHESIS}:{kind}"]}
    )
    return {
        FragmentKey.IDENTIFIER: override_name(key=key),
        FragmentKey.TYPE: SlotOverride.__name__,
        FragmentKey.LABEL: f"the {key} in this home",
        "overrides_slot": [slot_name(key=key)],
        "override_reason": reason,
        **filled,
    }


def home_statement() -> dict[str, Any]:
    """
    :return: A statement of what one home changes that holds together: the home's
        plates, forks, seats and table fill their slots, and nothing fills the slot of
        the spoon.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: HomeFrame.PLACE_SETTING,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "a place setting in this home",
                "parent_frame": TableForTwo.PLACE_SETTING,
                "has_override": [
                    override_name(key=NeededThing.PLATE),
                    override_name(key=NeededThing.FORK),
                    override_name(key=NeededThing.SPOON),
                    override_name(key=NeededThing.SEAT),
                ],
            },
            override(
                key=NeededThing.PLATE,
                kind=HeldKind.PLATE,
                reason="The home holds plates.",
            ),
            override(
                key=NeededThing.FORK, kind=HeldKind.FORK, reason="The home holds forks."
            ),
            override(
                key=NeededThing.SPOON,
                kind=None,
                reason="The home holds no spoon and nothing that stands in for one.",
            ),
            override(
                key=NeededThing.SEAT,
                kind=HeldKind.SEAT,
                reason="The home marks seats at its table.",
            ),
            {
                FragmentKey.IDENTIFIER: HomeFrame.TABLE_SET,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "a table set for two in this home",
                "parent_frame": TableForTwo.TABLE_SET,
                "has_override": [override_name(key=NeededThing.TABLE)],
            },
            override(
                key=NeededThing.TABLE,
                kind=HeldKind.TABLE,
                reason="The home holds a dining table.",
            ),
        ]
    }


# %% the steps
def specification_name(*, key: NeededThing) -> str:
    """
    :return: The name the statement of needs gives what the thing is in the activity.
    """
    return f"{key}_specification"


def step_name(*, key: NeededThing) -> str:
    """
    :return: The name the statement of steps gives the step bringing the thing.
    """
    return f"bring_{key}"


def step(*, key: NeededThing, before: NeededThing | None) -> dict[str, Any]:
    """
    :return: A step transporting the thing to its place, directly before the step
        bringing the other thing when one is given.
    """
    following = {} if before is None else {"directly_precedes": [step_name(key=before)]}
    return {
        FragmentKey.IDENTIFIER: step_name(key=key),
        FragmentKey.TYPE: ActivityStep.__name__,
        FragmentKey.LABEL: f"bring a {key} to its place",
        "has_action_kind": ActionKind.TRANSPORTING.name,
        "has_role_specification": [specification_name(key=key)],
        **following,
    }


def steps_statement(
    *, bringing: tuple[NeededThing, ...] | None = None
) -> dict[str, Any]:
    """
    :param bringing: The things the steps bring, in the order of the steps, when not
        the plate and then the fork.
    :return: A statement of the steps of the activity: one step for each thing, each
        directly before the next.
    """
    things = (NeededThing.PLATE, NeededThing.FORK) if bringing is None else bringing
    return {
        FragmentKey.FRAGMENTS: [
            step(key=key, before=following)
            for key, following in zip(things, [*things[1:], None])
        ]
    }


# %% how the steps relate to the instructions
def account_statement() -> dict[str, Any]:
    """
    :return: An account as a model states it: the plates and the forks are brought by
        their steps, and the spoons are dropped.
    """
    return {
        AccountKey.CARRIED_OUT: [
            {
                AccountKey.INSTRUCTION: 1,
                AccountKey.STEPS: [step_name(key=NeededThing.PLATE)],
            },
            {
                AccountKey.INSTRUCTION: 2,
                AccountKey.STEPS: [step_name(key=NeededThing.FORK)],
            },
        ],
        AccountKey.DROPPED: [
            {
                AccountKey.INSTRUCTION: 3,
                AccountKey.REASON: "The home leaves the spoon out.",
            }
        ],
        AccountKey.ADDED: [],
    }
