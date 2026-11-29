"""
The predefined queries over the image-schema view of a stereotype, each asked in the
entity query language: which schemas hold where, what is inside what, along which path a
thing moves, and which schemas begin or end at the events between the phases.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from operator import attrgetter

from krrood.entity_query_language.factories import an, entity, in_, not_, variable
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.phase_queries import PhaseQueries
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    EntitySpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    EventBoundarySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.image_schemas import (
    ContainmentSchema,
    ImageSchemaDescription,
    PathElement,
    SourcePathGoalSchema,
)


# %% what the queries give
@dataclass(frozen=True, kw_only=True)
class ImageSchemaChange:
    """
    What changes of the spatial patterns at the event between two consecutive phases.
    """

    boundary: EventBoundarySpecification
    """
    The boundary between the two phases, whose event marks the change.
    """

    ending: list[ImageSchemaDescription]
    """
    The schemas holding in the phase the boundary leaves and no longer in the next.
    """

    beginning: list[ImageSchemaDescription]
    """
    The schemas holding in the phase the boundary leads to and not in the one before.
    """


# %% the queries
@dataclass(kw_only=True)
class ImageSchemaQueries:
    """
    The questions asked of the image-schema view of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def schemas(
        self, *, schema_type: type[ImageSchemaDescription] = ImageSchemaDescription
    ) -> list[ImageSchemaDescription]:
        """
        :param schema_type: The class of schema asked for, such as a containment.
        :return: Every schema of that class the stereotype states.
        """
        return list(an(entity(self._schema(schema_type=schema_type))).evaluate())

    def schemas_at(self, *, phase: PhaseSpecification) -> list[ImageSchemaDescription]:
        """
        :param phase: A phase.
        :return: The schemas holding in the phase.
        """
        schema = self._schema(schema_type=ImageSchemaDescription)
        return list(an(entity(schema).where(in_(phase, schema.at_phase))).evaluate())

    def containments_of(
        self, *, content: EntitySpecification
    ) -> list[ContainmentSchema]:
        """
        :param content: The specification of an entity.
        :return: The containments the entity is the content of: what it is inside.
        """
        containment = self._schema(schema_type=ContainmentSchema)
        return list(
            an(entity(containment).where(containment.content == content)).evaluate()
        )

    def containments_in(
        self, *, container: EntitySpecification
    ) -> list[ContainmentSchema]:
        """
        :param container: The specification of an entity.
        :return: The containments the entity is the container of: what is inside it.
        """
        containment = self._schema(schema_type=ContainmentSchema)
        return list(
            an(entity(containment).where(containment.container == container)).evaluate()
        )

    def paths_of(self, *, theme: EntitySpecification) -> list[SourcePathGoalSchema]:
        """
        :param theme: The specification of an entity.
        :return: The paths the entity moves along.
        """
        path = self._schema(schema_type=SourcePathGoalSchema)
        return list(an(entity(path).where(path.theme == theme)).evaluate())

    def schemas_involving(
        self, *, involved: EntitySpecification
    ) -> list[ImageSchemaDescription]:
        """
        :param involved: The specification of an entity.
        :return: The schemas relating the entity to something, whatever part it
            plays in them, and the paths passing it.
        """
        return [
            schema
            for schema in self.schemas()
            if any(
                attrgetter(declared.name)(schema) is involved
                for declared in fields(schema)
            )
            or (
                isinstance(schema, SourcePathGoalSchema)
                and any(place.location is involved for place in schema.has_path_element)
            )
        ]

    @staticmethod
    def places_in_order(*, path: SourcePathGoalSchema) -> list[PathElement]:
        """
        :param path: A path.
        :return: The places the path passes, from the first passed to the last.
        """
        return sorted(path.has_path_element, key=lambda place: place.position)

    def changes(self) -> list[ImageSchemaChange]:
        """
        :return: For each boundary along the phases in order at which a schema begins
            or ends to hold, what ends and what begins there.
        :raises ViewNotStated: When the stereotype states no phase structure.
        """
        phases = PhaseQueries(stereotype=self.stereotype)
        found = []
        for phase in phases.phases_in_order():
            boundary = phases.subgoal_boundary(phase=phase)
            if boundary is None:
                continue
            ending, beginning = (
                self._schema(schema_type=ImageSchemaDescription),
                self._schema(schema_type=ImageSchemaDescription),
            )
            change = ImageSchemaChange(
                boundary=boundary,
                ending=list(
                    an(
                        entity(ending).where(
                            in_(boundary.from_phase, ending.at_phase),
                            not_(in_(boundary.to_phase, ending.at_phase)),
                        )
                    ).evaluate()
                ),
                beginning=list(
                    an(
                        entity(beginning).where(
                            in_(boundary.to_phase, beginning.at_phase),
                            not_(in_(boundary.from_phase, beginning.at_phase)),
                        )
                    ).evaluate()
                ),
            )
            if change.ending or change.beginning:
                found.append(change)
        return found

    def _schema(self, *, schema_type: type[ImageSchemaDescription]) -> Any:
        """
        :param schema_type: A class of schema.
        :return: A variable ranging over the schemas of that class in the stereotype.
        """
        return variable(schema_type, domain=self.stereotype.fragments)
