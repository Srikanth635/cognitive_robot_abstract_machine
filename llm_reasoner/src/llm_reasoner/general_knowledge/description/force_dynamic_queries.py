"""
The predefined queries over the force-dynamic view of a stereotype, each asked in the
entity query language: the patterns, where they hold, who opposes whom, and where an
opposition turns over between two phases.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, in_, variable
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
from llm_reasoner.ontology.vocabulary.generated.perspectives.force_dynamics import (
    ForceDynamicDescription,
    Resultant,
)


# %% what the queries give
@dataclass(frozen=True, kw_only=True)
class ForceDynamicShift:
    """
    An opposition turning over between two consecutive phases: what becomes of one
    agonist is another thing after the event between them than before it.
    """

    boundary: EventBoundarySpecification
    """
    The boundary between the two phases, whose event marks the turn.
    """

    earlier: ForceDynamicDescription
    """
    The pattern holding in the phase the boundary leaves.
    """

    later: ForceDynamicDescription
    """
    The pattern of the same agonist holding in the phase the boundary leads to.
    """


# %% the queries
@dataclass(kw_only=True)
class ForceDynamicQueries:
    """
    The questions asked of the force-dynamic view of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def patterns(self) -> list[ForceDynamicDescription]:
        """
        :return: Every force-dynamic pattern the stereotype states.
        """
        return list(an(entity(self._pattern())).evaluate())

    def patterns_at(
        self, *, phase: PhaseSpecification
    ) -> list[ForceDynamicDescription]:
        """
        :param phase: A phase.
        :return: The patterns holding in the phase.
        """
        pattern = self._pattern()
        return list(an(entity(pattern).where(in_(phase, pattern.at_phase))).evaluate())

    def patterns_about(
        self, *, agonist: EntitySpecification
    ) -> list[ForceDynamicDescription]:
        """
        :param agonist: The specification of an entity.
        :return: The patterns whose agonist the entity is: what is said of whether it
            comes to move or to rest.
        """
        pattern = self._pattern()
        return list(
            an(entity(pattern).where(pattern.agonist.entity == agonist)).evaluate()
        )

    def patterns_opposed_by(
        self, *, antagonist: EntitySpecification
    ) -> list[ForceDynamicDescription]:
        """
        :param antagonist: The specification of an entity.
        :return: The patterns whose antagonist the entity is: what it holds back or
            fails to hold back.
        """
        pattern = self._pattern()
        return list(
            an(
                entity(pattern).where(pattern.antagonist.entity == antagonist)
            ).evaluate()
        )

    def patterns_resulting_in(
        self, *, result: Resultant
    ) -> list[ForceDynamicDescription]:
        """
        :param result: What becomes of an agonist.
        :return: The patterns whose agonist comes to that.
        """
        pattern = self._pattern()
        return list(
            an(entity(pattern).where(pattern.described_result == result)).evaluate()
        )

    def shifts(self) -> list[ForceDynamicShift]:
        """
        :return: Every turn of an opposition along the phases in order: for each
            boundary, each pair of patterns of one agonist, one holding before it and
            one after it, that say different things of what becomes of the agonist.
        :raises ViewNotStated: When the stereotype states no phase structure.
        """
        phases = PhaseQueries(stereotype=self.stereotype)
        found = []
        for phase in phases.phases_in_order():
            boundary = phases.subgoal_boundary(phase=phase)
            if boundary is None:
                continue
            earlier, later = self._pattern(), self._pattern()
            found.extend(
                ForceDynamicShift(boundary=boundary, earlier=before, later=after)
                for before in an(
                    entity(earlier).where(in_(boundary.from_phase, earlier.at_phase))
                ).evaluate()
                for after in an(
                    entity(later).where(
                        in_(boundary.to_phase, later.at_phase),
                        later.agonist.entity == before.agonist.entity,
                        later.described_result != before.described_result,
                    )
                ).evaluate()
            )
        return found

    def _pattern(self) -> Any:
        """
        :return: A variable ranging over the patterns of the stereotype.
        """
        return variable(ForceDynamicDescription, domain=self.stereotype.fragments)
