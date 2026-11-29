"""
The frame of a pouring as a model would state it: slots for the source, the
destination, the substance, the manipulator, the amount asked for and the spill
tolerated; a jug, a glass and water assumed where nothing is said; and the destination
having room for the amount.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.fragment_decoder import ConceptPrefix
from llm_reasoner.general_knowledge.description.stereotype import (
    StereotypeIdentifier,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
)

from .pouring_causal_model import comparison, quantity_name
from .tested_slices import RoleName


# %% names
class FrameName(StrEnum):
    """
    The names the statement gives its frame, slots and condition.
    """

    FRAME = "pouring_frame"
    """
    The frame holding the slots.
    """

    SOURCE = "source_slot"
    """
    The container poured from.
    """

    DESTINATION = "destination_slot"
    """
    The container poured into.
    """

    SUBSTANCE = "substance_slot"
    """
    What is poured.
    """

    MANIPULATOR = "manipulator_slot"
    """
    What holds and tilts the source.
    """

    AMOUNT = "amount_slot"
    """
    How much is to be poured.
    """

    TOLERANCE = "tolerance_slot"
    """
    How much may be spilled.
    """

    ROOM = "destination_has_room"
    """
    The destination can hold the amount asked for.
    """


class SlotKey(StrEnum):
    """
    The keys the statement gives its slots.
    """

    SOURCE = "source"
    """
    The slot of the container poured from.
    """

    DESTINATION = "destination"
    """
    The slot of the container poured into.
    """

    SUBSTANCE = "substance"
    """
    The slot of what is poured.
    """

    MANIPULATOR = "manipulator"
    """
    The slot of what holds and tilts the source.
    """

    AMOUNT = "amount"
    """
    The slot of how much is to be poured.
    """

    TOLERANCE = "spill tolerance"
    """
    The slot of how much may be spilled.
    """


class AssumedKind(StrEnum):
    """
    The kinds of thing the statement assumes for a slot when nothing is said.
    """

    JUG = "Jug"
    """
    What is typically poured from.
    """

    GLASS = "Glass"
    """
    What is typically poured into.
    """

    WATER = "Water"
    """
    What is typically poured.
    """


# %% the parts of the statement
def assumed(kind: AssumedKind) -> str:
    """
    :return: The kind as a statement writes a concept no linked ontology has.
    """
    return f"{ConceptPrefix.HYPOTHESIS}:{kind}"


def role_slot(
    name: FrameName, key: SlotKey, role: RoleName, *defaults: AssumedKind
) -> dict:
    """
    :return: A slot that has to be filled by exactly one thing, standing for the role,
        with those kinds assumed for it.
    """
    stated_defaults = (
        {"default_entity": [assumed(kind) for kind in defaults]} if defaults else {}
    )
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: SlotDefinition.__name__,
        FragmentKey.LABEL: f"the {key}",
        "slot_key": key.value,
        "stands_for_role": role + StereotypeIdentifier.SPECIFICATION_SUFFIX,
        "minimum_count": 1,
        "maximum_count": 1,
        **stated_defaults,
    }


def quantity_slot(
    name: FrameName, key: SlotKey, quantity: ParameterDefinition, minimum_count: int
) -> dict:
    """
    :return: A slot standing for the quantity, needing that many fillers.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: SlotDefinition.__name__,
        FragmentKey.LABEL: f"the {key}",
        "slot_key": key.value,
        "stands_for_parameter": quantity_name(quantity),
        "minimum_count": minimum_count,
    }


# %% the statement
def frame_statement() -> dict:
    """
    :return: A statement of a pouring's frame that holds together.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: FrameName.FRAME,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "pouring a liquid from one container into another",
                "has_slot": [
                    FrameName.SOURCE,
                    FrameName.DESTINATION,
                    FrameName.SUBSTANCE,
                    FrameName.MANIPULATOR,
                    FrameName.AMOUNT,
                    FrameName.TOLERANCE,
                ],
                "filler_condition": [
                    {
                        FragmentKey.IDENTIFIER: FrameName.ROOM,
                        FragmentKey.LABEL: "the destination has room for the amount",
                        **comparison(
                            ParameterDefinition.DESTINATION_CAPACITY,
                            ComparisonOperator.GREATER_OR_EQUAL,
                            ParameterDefinition.TARGET_AMOUNT,
                        ),
                    }
                ],
            },
            role_slot(
                FrameName.SOURCE, SlotKey.SOURCE, RoleName.SOURCE, AssumedKind.JUG
            ),
            role_slot(
                FrameName.DESTINATION,
                SlotKey.DESTINATION,
                RoleName.DESTINATION,
                AssumedKind.GLASS,
            ),
            role_slot(
                FrameName.SUBSTANCE,
                SlotKey.SUBSTANCE,
                RoleName.THEME,
                AssumedKind.WATER,
            ),
            role_slot(FrameName.MANIPULATOR, SlotKey.MANIPULATOR, RoleName.MANIPULATOR),
            quantity_slot(
                FrameName.AMOUNT, SlotKey.AMOUNT, ParameterDefinition.TARGET_AMOUNT, 1
            ),
            quantity_slot(
                FrameName.TOLERANCE,
                SlotKey.TOLERANCE,
                ParameterDefinition.SPILL_TOLERANCE,
                0,
            ),
        ]
    }
