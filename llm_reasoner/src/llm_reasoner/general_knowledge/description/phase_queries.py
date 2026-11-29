"""
The predefined queries over the phase view of a stereotype, each asked in the entity
query language: the phases in order, the event each one ends at, what is sensed there,
what it is predicted from, and what a mismatch leads to.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from krrood.entity_query_language.factories import (
    an,
    entity,
    in_,
    not_,
    or_,
    variable,
    variable_from,
)
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.condition_meaning import (
    ConditionMeaning,
)
from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
    ParameterDefinition,
    ParameterSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    SensoryExpectation,
    SensoryModality,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseStructure,
    PhaseTransition,
)


# %% the queries
@dataclass(kw_only=True)
class PhaseQueries:
    """
    The questions asked of the phase view of one stereotype: how the action is
    controlled through its phases.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    # %% the phases
    def phase_structure(self) -> PhaseStructure:
        """
        :return: The phase structure of the action.
        :raises ViewNotStated: When the stereotype states none.
        """
        structure = variable(PhaseStructure, domain=self.stereotype.fragments)
        found = list(an(entity(structure)).evaluate())
        if not found:
            raise ViewNotStated(
                required_class_name=PhaseStructure.__name__,
                action_class_name=self.stereotype.action_class_name,
            )
        return found[0]

    def phases_in_order(self) -> list[PhaseSpecification]:
        """
        :return: The phases the action goes through when every sub-goal is attained:
            the initial phase, then each phase the sub-goal of the one before leads to.
        :raises ViewNotStated: When the stereotype states no phase structure.
        """
        ordered: list[PhaseSpecification] = []
        phase = self.phase_structure().initial_phase
        while phase is not None and not any(phase is passed for passed in ordered):
            ordered.append(phase)
            boundary = self.subgoal_boundary(phase=phase)
            phase = None if boundary is None else boundary.to_phase
        return ordered

    def final_phases(self) -> list[PhaseSpecification]:
        """
        :return: The phases of the structure no transition leaves: where the action
            ends, whether it succeeded or was given up.
        :raises ViewNotStated: When the stereotype states no phase structure.
        """
        members = self.phase_structure().has_member_phase
        left = [
            transition.from_phase
            for transition in self.transitions_leaving_any(phases=members)
        ]
        if not left:
            return list(members)
        phase = variable(PhaseSpecification, domain=members)
        return list(an(entity(phase).where(not_(in_(phase, left)))).evaluate())

    # %% the event a phase ends at
    def subgoal_boundary(
        self, *, phase: PhaseSpecification
    ) -> EventBoundarySpecification | None:
        """
        :param phase: A phase.
        :return: The boundary leaving the phase, whose event is the phase's sub-goal;
            ``None`` for a phase no boundary leaves.
        """
        boundary = self._boundary()
        found = list(
            an(entity(boundary).where(boundary.from_phase == phase)).evaluate()
        )
        return found[0] if found else None

    def boundaries_establishing(
        self, *, condition: ConditionSpecification
    ) -> list[EventBoundarySpecification]:
        """
        :param condition: A condition.
        :return: The boundaries whose event brings the condition about: those guarded
            by a condition saying the same.
        """
        boundary = self._boundary()
        return ConditionMeaning().fragments_stating(
            fragment=boundary,
            stated_by_fragment=boundary.guard_condition,
            condition=condition,
        )

    def boundaries_entering(
        self, *, phase: PhaseSpecification
    ) -> list[EventBoundarySpecification]:
        """
        :param phase: A phase.
        :return: The boundaries whose event the phase begins at.
        """
        boundary = self._boundary()
        return list(an(entity(boundary).where(boundary.to_phase == phase)).evaluate())

    def boundaries_of_kind(
        self, *, event_kind: DetectedEventKind
    ) -> list[EventBoundarySpecification]:
        """
        :param event_kind: A kind of event.
        :return: The boundaries whose event is of that kind.
        """
        boundary = self._boundary()
        return list(
            an(entity(boundary).where(boundary.event_kind == event_kind)).evaluate()
        )

    def boundaries_concerning(
        self, *, concerned: EntitySpecification
    ) -> list[EventBoundarySpecification]:
        """
        :param concerned: The specification of an entity.
        :return: The boundaries whose event happens to the entity or involves it.
        """
        boundary = self._boundary()
        return list(
            an(
                entity(boundary).where(
                    or_(
                        boundary.happens_to == concerned,
                        in_(concerned, boundary.involves),
                    )
                )
            ).evaluate()
        )

    # %% what is sensed at an event
    def control_points(
        self, *, boundary: EventBoundarySpecification
    ) -> list[ControlPointSpecification]:
        """
        :param boundary: A boundary.
        :return: The points at the boundary where what is sensed is compared with
            what is expected.
        """
        point = self._control_point()
        return list(an(entity(point).where(point.at_boundary == boundary)).evaluate())

    def expectations(
        self, *, boundary: EventBoundarySpecification
    ) -> list[SensoryExpectation]:
        """
        :param boundary: A boundary.
        :return: What is expected to be sensed when the event of the boundary happens.
        """
        point = self._control_point()
        expectation = variable_from(point.has_expectation)
        return self._each_once(
            found=an(
                entity(expectation).where(point.at_boundary == boundary)
            ).evaluate()
        )

    def boundaries_sensed_by(
        self, *, modality: SensoryModality
    ) -> list[EventBoundarySpecification]:
        """
        :param modality: A sensory modality.
        :return: The boundaries whose event is expected to be sensed in the modality.
        """
        boundary = self._boundary()
        point = self._control_point()
        expectation = variable_from(point.has_expectation)
        return self._each_once(
            found=an(
                entity(boundary).where(
                    point.at_boundary == boundary, in_(modality, expectation.modality)
                )
            ).evaluate()
        )

    def unmonitored_boundaries(self) -> list[EventBoundarySpecification]:
        """
        :return: The boundaries no control point sits at: events the action is not
            described to sense.
        """
        monitored = [
            point.at_boundary for point in an(entity(self._control_point())).evaluate()
        ]
        boundary = self._boundary()
        if not monitored:
            return list(an(entity(boundary)).evaluate())
        return list(
            an(entity(boundary).where(not_(in_(boundary, monitored)))).evaluate()
        )

    # %% what an expectation is predicted from
    def prediction_quantities(
        self, *, boundary: EventBoundarySpecification
    ) -> list[ParameterSpecification]:
        """
        :param boundary: A boundary.
        :return: The quantities what is sensed at the boundary is predicted from.
        """
        point = self._control_point()
        expectation = variable_from(point.has_expectation)
        quantity = variable_from(expectation.prediction_basis)
        return self._each_once(
            found=an(entity(quantity).where(point.at_boundary == boundary)).evaluate()
        )

    def boundaries_predicted_from(
        self, *, quantity: ParameterDefinition
    ) -> list[EventBoundarySpecification]:
        """
        :param quantity: A quantity.
        :return: The boundaries at which something sensed is predicted from the
            quantity.
        """
        boundary = self._boundary()
        point = self._control_point()
        expectation = variable_from(point.has_expectation)
        basis = variable_from(expectation.prediction_basis)
        return self._each_once(
            found=an(
                entity(boundary).where(
                    point.at_boundary == boundary,
                    basis.has_parameter_definition == quantity,
                )
            ).evaluate()
        )

    # %% what a mismatch leads to
    def mismatch_transitions(
        self, *, boundary: EventBoundarySpecification
    ) -> list[PhaseTransition]:
        """
        :param boundary: A boundary.
        :return: The transitions taken when what is sensed at the boundary does not
            match what is expected.
        """
        point = self._control_point()
        transition = variable(PhaseTransition, domain=self.stereotype.fragments)
        return self._each_once(
            found=an(
                entity(transition).where(
                    point.at_boundary == boundary,
                    point.mismatch_transition == transition,
                )
            ).evaluate()
        )

    def transitions_leaving(
        self,
        *,
        phase: PhaseSpecification,
        transition_type: type[PhaseTransition] = PhaseTransition,
    ) -> list[PhaseTransition]:
        """
        :param phase: A phase.
        :param transition_type: The class of transition asked for, such as a
            recovery.
        :return: The transitions of that class leaving the phase.
        """
        transition = variable(transition_type, domain=self.stereotype.fragments)
        return list(
            an(entity(transition).where(transition.from_phase == phase)).evaluate()
        )

    def transitions_leaving_any(
        self, *, phases: list[PhaseSpecification]
    ) -> list[PhaseTransition]:
        """
        :param phases: Phases.
        :return: The transitions leaving one of the phases.
        """
        transition = variable(PhaseTransition, domain=self.stereotype.fragments)
        return list(
            an(entity(transition).where(in_(transition.from_phase, phases))).evaluate()
        )

    # %% what the queries range over
    def _boundary(self) -> Any:
        """
        :return: A variable ranging over the event boundaries of the stereotype.
        """
        return variable(EventBoundarySpecification, domain=self.stereotype.fragments)

    def _control_point(self) -> Any:
        """
        :return: A variable ranging over the control points of the stereotype.
        """
        return variable(ControlPointSpecification, domain=self.stereotype.fragments)

    @staticmethod
    def _each_once(*, found: Iterable[Any]) -> list[Any]:
        """
        :param found: What a query found, a fragment once for each way it was found.
        :return: Every fragment found, once, in the order first found.
        """
        return list({id(fragment): fragment for fragment in found}.values())
