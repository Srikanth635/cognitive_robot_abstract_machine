"""
The frame of pouring weissbier as a model would state it on top of the frame of a
pouring: a weissbier glass assumed for the destination, nothing assumed for the source
any more, a slot for the tilt rate, and the destination holding what is delivered.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.fragment_decoder import ConceptPrefix
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotOverride,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    ComparisonOperator,
)

from .pouring_causal_model import comparison
from .pouring_frame import FrameName, quantity_slot
from .tested_slices import RoleName


# %% names
class NarrowFrameName(StrEnum):
    """
    The names the statement gives the narrower frame and its parts.
    """

    FRAME = "pouring_weissbier_frame"
    """
    The frame of pouring weissbier.
    """

    GLASS = "weissbier_glass_assumed"
    """
    A weissbier glass is assumed for the destination.
    """

    NO_SOURCE = "no_source_assumed"
    """
    Nothing is assumed for the source any more.
    """

    TILT_RATE = "tilt_rate_slot"
    """
    How fast the source is tilted, which matters for a foaming drink.
    """

    FITS = "delivered_fits_destination"
    """
    The destination holds what is delivered.
    """


class NarrowKind(StrEnum):
    """
    The kinds the request and the statement name.
    """

    WEISSBIER = "Weissbier"
    """
    What the request asks to be poured.
    """

    WEISSBIER_GLASS = "WeissbierGlass"
    """
    What is then typically poured into.
    """


class NarrowSlotKey(StrEnum):
    """
    The keys of the slots the narrower frame has of its own.
    """

    TILT_RATE = "tilt rate"
    """
    The slot of how fast the source is tilted.
    """


# %% the request and the statement
def weissbier_kinds() -> RequestedKinds:
    """
    :return: The kinds of a request to pour weissbier.
    """
    return RequestedKinds(
        kind_by_role={RoleName.THEME.value: NarrowKind.WEISSBIER.value}
    )


def override(name: NarrowFrameName, slot: FrameName, **stated) -> dict:
    """
    :return: An override of that slot of the parent frame, stating those fields.
    """
    return {
        FragmentKey.IDENTIFIER: name,
        FragmentKey.TYPE: SlotOverride.__name__,
        FragmentKey.LABEL: name.replace("_", " "),
        "overrides_slot": [slot],
        **stated,
    }


def narrow_frame_statement() -> dict:
    """
    :return: A statement of the frame of pouring weissbier that holds together, for a
        description holding the frame of a pouring.
    """
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: NarrowFrameName.FRAME,
                FragmentKey.TYPE: FrameDefinition.__name__,
                FragmentKey.LABEL: "pouring weissbier into a glass",
                "parent_frame": FrameName.FRAME,
                "has_override": [NarrowFrameName.GLASS, NarrowFrameName.NO_SOURCE],
                "has_slot": [NarrowFrameName.TILT_RATE],
                "filler_condition": [
                    {
                        FragmentKey.IDENTIFIER: NarrowFrameName.FITS,
                        FragmentKey.LABEL: "the destination holds what is delivered",
                        **comparison(
                            ParameterDefinition.DELIVERED_AMOUNT,
                            ComparisonOperator.LESS_OR_EQUAL,
                            ParameterDefinition.DESTINATION_CAPACITY,
                        ),
                    }
                ],
            },
            override(
                NarrowFrameName.GLASS,
                FrameName.DESTINATION,
                replacement_entity=[
                    f"{ConceptPrefix.HYPOTHESIS}:{NarrowKind.WEISSBIER_GLASS}"
                ],
            ),
            override(
                NarrowFrameName.NO_SOURCE, FrameName.SOURCE, suppress_default=True
            ),
            quantity_slot(
                NarrowFrameName.TILT_RATE,
                NarrowSlotKey.TILT_RATE,
                ParameterDefinition.TILT_RATE,
                0,
            ),
        ]
    }
