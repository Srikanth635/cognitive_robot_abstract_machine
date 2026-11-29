"""
The predefined queries over the failure and recovery view of a stereotype, each asked in
the entity query language: the ways the action can fail, where, what may have caused
each, what is done about each, and where the need for a recovery is noticed.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, in_, not_, variable
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.integrations.diagnostic_causal_bridge import (
    DiagnosticCausalAssociation,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.planning.failure_diagnosis import (
    DiagnosticHypothesis,
    FailureKind,
    FailureSpecification,
    RecoveryOption,
)


# %% the queries
@dataclass(kw_only=True)
class FailureQueries:
    """
    The questions asked of the failure and recovery view of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    # %% the failures
    def failures(self) -> list[FailureSpecification]:
        """
        :return: Every way of failing the stereotype states.
        """
        return list(an(entity(self._failure())).evaluate())

    def failures_of_kind(
        self, *, failure_kind: FailureKind
    ) -> list[FailureSpecification]:
        """
        :param failure_kind: A kind of failure.
        :return: The ways of failing that are cases of the kind.
        """
        failure = self._failure()
        return list(
            an(entity(failure).where(failure.failure_kind == failure_kind)).evaluate()
        )

    def failures_occurring_during(
        self, *, phase: PhaseSpecification
    ) -> list[FailureSpecification]:
        """
        :param phase: A phase.
        :return: The ways of failing that may come about during the phase.
        """
        failure = self._failure()
        return list(
            an(entity(failure).where(in_(phase, failure.may_occur_during))).evaluate()
        )

    def failures_without_recovery(self) -> list[FailureSpecification]:
        """
        :return: The ways of failing no recovery addresses: those the action can only
            give up on.
        """
        addressed = [
            failure
            for recovery in self.recoveries()
            for failure in recovery.addresses_failure
        ]
        failure = self._failure()
        return list(an(entity(failure).where(not_(in_(failure, addressed)))).evaluate())

    # %% their causes
    def hypotheses_explaining(
        self, *, failure: FailureSpecification
    ) -> list[DiagnosticHypothesis]:
        """
        :param failure: A way of failing.
        :return: The proposed causes of it.
        """
        hypothesis = variable(DiagnosticHypothesis, domain=self.stereotype.fragments)
        return list(
            an(
                entity(hypothesis).where(in_(failure, hypothesis.explains_failure))
            ).evaluate()
        )

    def associations_explaining(
        self, *, hypothesis: DiagnosticHypothesis
    ) -> list[DiagnosticCausalAssociation]:
        """
        :param hypothesis: A proposed cause of a failure.
        :return: The associations stating which causal link would explain it.
        """
        association = variable(
            DiagnosticCausalAssociation, domain=self.stereotype.fragments
        )
        return list(
            an(
                entity(association).where(association.hypothesis == hypothesis)
            ).evaluate()
        )

    # %% what is done about them
    def recoveries(self) -> list[RecoveryOption]:
        """
        :return: Every recovery the stereotype states.
        """
        return list(an(entity(self._recovery())).evaluate())

    def recoveries_addressing(
        self, *, failure: FailureSpecification
    ) -> list[RecoveryOption]:
        """
        :param failure: A way of failing.
        :return: The recoveries that are responses to it.
        """
        recovery = self._recovery()
        return list(
            an(
                entity(recovery).where(in_(failure, recovery.addresses_failure))
            ).evaluate()
        )

    def recoveries_resuming_out_of(
        self, *, phase: PhaseSpecification
    ) -> list[RecoveryOption]:
        """
        :param phase: A phase.
        :return: The recoveries whose transition leaves the phase: what is done about
            a failure there.
        """
        recovery = self._recovery()
        return list(
            an(
                entity(recovery).where(recovery.resumes_through.from_phase == phase)
            ).evaluate()
        )

    def control_points_triggering(
        self, *, recovery: RecoveryOption
    ) -> list[ControlPointSpecification]:
        """
        :param recovery: A recovery.
        :return: The control points whose mismatch leads to the transition the
            recovery resumes through: where the need for it is noticed. Empty for a
            recovery naming no transition.
        """
        if recovery.resumes_through is None:
            return []
        point = variable(ControlPointSpecification, domain=self.stereotype.fragments)
        return list(
            an(
                entity(point).where(
                    point.mismatch_transition == recovery.resumes_through
                )
            ).evaluate()
        )

    # %% what the queries range over
    def _failure(self) -> Any:
        """
        :return: A variable ranging over the ways of failing the stereotype states.
        """
        return variable(FailureSpecification, domain=self.stereotype.fragments)

    def _recovery(self) -> Any:
        """
        :return: A variable ranging over the recoveries the stereotype states.
        """
        return variable(RecoveryOption, domain=self.stereotype.fragments)
