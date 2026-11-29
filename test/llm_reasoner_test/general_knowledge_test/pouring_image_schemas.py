"""
An image-schema view of a pouring as a model would state it: the liquid is in the source,
moves over the source's mouth into the destination and is then in the destination, which
rests on a surface throughout.
"""

from __future__ import annotations

from enum import StrEnum

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    PathElement,
    SourcePathGoalSchema,
    SupportSchema,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)

from .pouring_force_dynamics import phase_name
from .tested_slices import RoleName, filler_names


# %% names
class SchemaName(StrEnum):
    """
    The names the statement gives its image schemas.
    """

    IN_SOURCE = "liquid_in_source"
    """
    The liquid is inside the source.
    """

    FLOW_PATH = "flow_path"
    """
    The liquid moves from the source into the destination.
    """

    IN_DESTINATION = "liquid_in_destination"
    """
    The liquid is inside the destination.
    """

    DESTINATION_RESTS = "destination_rests"
    """
    A surface carries the destination.
    """


class PlaceName(StrEnum):
    """
    The names the statement gives the places and parts it states itself.
    """

    SOURCE_MOUTH = "source_mouth"
    """
    The mouth of the source, which the liquid leaves over.
    """

    SURFACE = "surface"
    """
    What the destination stands on.
    """


# %% the statement
def phase_names(phases: list[PhaseKind]) -> list[str]:
    """
    :return: The names a stereotype gives the phases of those kinds.
    """
    return [phase_name(phase) for phase in phases]


def image_schema_view_statement() -> dict:
    """
    :return: A statement of a pouring's image schemas that holds together.
    """
    fillers = filler_names()
    return {
        FragmentKey.FRAGMENTS: [
            {
                FragmentKey.IDENTIFIER: SchemaName.IN_SOURCE,
                FragmentKey.TYPE: ContainmentSchema.__name__,
                FragmentKey.LABEL: "the liquid is in the source",
                "container": fillers[RoleName.SOURCE],
                "content": fillers[RoleName.THEME],
                "at_phase": phase_names(
                    [PhaseKind.APPROACH, PhaseKind.TILT_TO_FLOW_ONSET]
                ),
            },
            {
                FragmentKey.IDENTIFIER: SchemaName.FLOW_PATH,
                FragmentKey.TYPE: SourcePathGoalSchema.__name__,
                FragmentKey.LABEL: "the liquid moves into the destination",
                "source": fillers[RoleName.SOURCE],
                "goal": fillers[RoleName.DESTINATION],
                "theme": fillers[RoleName.THEME],
                "has_path_element": [
                    {
                        FragmentKey.TYPE: PathElement.__name__,
                        "location": fillers[RoleName.DESTINATION],
                        "position": 2,
                    },
                    {
                        FragmentKey.TYPE: PathElement.__name__,
                        "location": PlaceName.SOURCE_MOUTH,
                        "position": 1,
                    },
                ],
                "at_phase": phase_names([PhaseKind.STEADY_POUR]),
            },
            {
                FragmentKey.IDENTIFIER: SchemaName.IN_DESTINATION,
                FragmentKey.TYPE: ContainmentSchema.__name__,
                FragmentKey.LABEL: "the liquid is in the destination",
                "container": fillers[RoleName.DESTINATION],
                "content": fillers[RoleName.THEME],
                "at_phase": phase_names([PhaseKind.RETURN_UPRIGHT, PhaseKind.WITHDRAW]),
            },
            {
                FragmentKey.IDENTIFIER: SchemaName.DESTINATION_RESTS,
                FragmentKey.TYPE: SupportSchema.__name__,
                FragmentKey.LABEL: "a surface carries the destination",
                "supporter": PlaceName.SURFACE,
                "supported": fillers[RoleName.DESTINATION],
                "at_phase": phase_names(list(PhaseKind)),
            },
            {
                FragmentKey.IDENTIFIER: PlaceName.SOURCE_MOUTH,
                FragmentKey.TYPE: EntitySpecification.__name__,
                FragmentKey.LABEL: "the mouth of the source",
                "working_part_of": [fillers[RoleName.SOURCE]],
            },
            {
                FragmentKey.IDENTIFIER: PlaceName.SURFACE,
                FragmentKey.TYPE: EntitySpecification.__name__,
                FragmentKey.LABEL: "the surface the destination stands on",
            },
        ]
    }
