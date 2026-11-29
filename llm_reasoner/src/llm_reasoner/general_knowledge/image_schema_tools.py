"""
The tools reading the image-schema view of an action: what is inside, on or touching
what, along which path a thing moves, and where that changes, as a language model stated
it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from operator import attrgetter
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.image_schema_queries import (
    ImageSchemaQueries,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.store import KeptDescription
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import (
    DescriptionViewTool,
    ViewAnswers,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ImageSchemaDescription,
    SourcePathGoalSchema,
)
from llm_reasoner.ontology.vocabulary.terms import TermName


# %% names
class ImageSchemaToolFile(PathEnumeration):
    """
    The files defining the tools reading the image-schema view, each named for its tool.
    """

    LIST_IMAGE_SCHEMAS = (
        Path(__file__).parent / "tool_definitions" / "list_image_schemas.json"
    )
    """
    The schemas: what is inside, on or touching what, and the paths.
    """

    LIST_IMAGE_SCHEMA_CHANGES = (
        Path(__file__).parent / "tool_definitions" / "list_image_schema_changes.json"
    )
    """
    Where a schema begins or ends to hold between two phases.
    """


class ImageSchemaResultKey(StrEnum):
    """
    The keys of what the tools reading the image-schema view answer.
    """

    SCHEMAS = "schemas"
    """
    The image schemas.
    """

    LABEL = "label"
    """
    What a schema stands for, in the words of who stated it.
    """

    RELATES = "relates"
    """
    The things a schema relates, by the part each plays in it.
    """

    PATH = "path"
    """
    The places a path passes, in order.
    """

    PHASES = "phases"
    """
    The phases a schema holds in.
    """

    CHANGES = "changes"
    """
    The events at which schemas begin or end to hold.
    """

    FROM_PHASE = "from_phase"
    """
    The phase before a change.
    """

    TO_PHASE = "to_phase"
    """
    The phase after a change.
    """

    ENDS = "ends"
    """
    The schemas that stop to hold at an event.
    """

    BEGINS = "begins"
    """
    The schemas that start to hold at an event.
    """


# %% what the tools answer with
@dataclass(kw_only=True)
class ImageSchemaAnswers(ViewAnswers):
    """
    The image-schema view of one kept description, as the tools state its parts.
    """

    @property
    def queries(self) -> ImageSchemaQueries:
        """
        The queries over the description's image-schema view.
        """
        return ImageSchemaQueries(stereotype=self.kept.stereotype)

    def schema(self, *, stated: ImageSchemaDescription) -> dict[str, Any]:
        """
        :param stated: An image schema.
        :return: The schema: its class with its grade, its label, the things it
            relates by the part each plays, the places of a path in order, and the
            phases it holds in.
        """
        answered: dict[str, Any] = {
            **self.graded(value=type(stated).__name__),
            ImageSchemaResultKey.LABEL: stated.label,
            ImageSchemaResultKey.RELATES: {
                declared.name: self.wording.entity(specified=held)
                for declared, held in (
                    (declared, attrgetter(declared.name)(stated))
                    for declared in fields(stated)
                )
                if isinstance(held, EntitySpecification)
            },
        }
        if isinstance(stated, SourcePathGoalSchema):
            answered[ImageSchemaResultKey.PATH] = [
                self.wording.entity(specified=place.location)
                for place in self.queries.places_in_order(path=stated)
            ]
        answered[ImageSchemaResultKey.PHASES] = [
            self.wording.fragment_name(fragment=phase) for phase in stated.at_phase
        ]
        return answered


# %% the tools
@dataclass(kw_only=True)
class ListImageSchemas(DescriptionViewTool):
    """
    Answers which image schemas an action involves.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ImageSchemaToolFile.LIST_IMAGE_SCHEMAS

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.image_schemas,)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = ImageSchemaAnswers(kept=kept)
        return {
            ImageSchemaResultKey.SCHEMAS: [
                answers.schema(stated=stated) for stated in answers.queries.schemas()
            ]
        }


@dataclass(kw_only=True)
class ListImageSchemaChanges(DescriptionViewTool):
    """
    Answers at which events between two phases a schema begins or ends to hold.
    """

    @classproperty
    def definition_file(cls) -> Path:
        return ImageSchemaToolFile.LIST_IMAGE_SCHEMA_CHANGES

    @classproperty
    def views(cls) -> tuple[DescriptionSlice, ...]:
        return (DescriptionViews.phases, DescriptionViews.image_schemas)

    def answer_about_description(
        self, *, kept: KeptDescription, arguments: Mapping[str, Any]
    ) -> dict[str, Any]:
        answers = ImageSchemaAnswers(kept=kept)
        return {
            ImageSchemaResultKey.CHANGES: [
                {
                    **answers.graded(
                        value=TermName(iri=change.boundary.event_kind.value).local_name
                    ),
                    ImageSchemaResultKey.FROM_PHASE: answers.wording.fragment_name(
                        fragment=change.boundary.from_phase
                    ),
                    ImageSchemaResultKey.TO_PHASE: answers.wording.fragment_name(
                        fragment=change.boundary.to_phase
                    ),
                    ImageSchemaResultKey.ENDS: [
                        answers.schema(stated=ended) for ended in change.ending
                    ],
                    ImageSchemaResultKey.BEGINS: [
                        answers.schema(stated=begun) for begun in change.beginning
                    ],
                }
                for change in answers.queries.changes()
            ]
        }


# %% the catalogue
@dataclass(kw_only=True)
class ImageSchemaToolCatalogue:
    """
    The tools reading the image-schema view of an action.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    def tools(self) -> list[DescriptionViewTool]:
        """
        :return: One tool per lookup, in the order of the files defining them.
        """
        tool_classes: list[type[DescriptionViewTool]] = [
            ListImageSchemas,
            ListImageSchemaChanges,
        ]
        return [
            tool_class(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            )
            for tool_class in tool_classes
        ]
