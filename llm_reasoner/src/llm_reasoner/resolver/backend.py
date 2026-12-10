"""
The resolver: a krrood generative backend that reads the open slots of a query, has an
orchestrator resolve them, and answers with the instances that meet the query's
conditions.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from krrood.entity_query_language.backends import GenerativeBackend
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.quantifiers import An
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from krrood.utils import T
from typing_extensions import Any, Iterable

from llm_reasoner.orchestrator import Orchestrator, QueryResolution
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.exceptions import (
    NoCandidateReferents,
    ReferentSlotHasNoDomain,
)
from llm_reasoner.resolver.reflection import Slot, SlotKind, SlotReflector


# %% what settling a match gives
@dataclass(frozen=True, kw_only=True)
class SettledMatch:
    """
    What settling an underspecified match gave: the instances its open slots were given,
    or none and the slots the orchestrator left open.
    """

    instances: list[Any]
    """
    The instances described, best first; none when slots were left open.
    """

    resolution: QueryResolution | None
    """
    How the orchestrator answered; ``None`` when the match left nothing open.
    """


# %% backend


@dataclass(kw_only=True)
class LanguageModelBackend(GenerativeBackend):
    """
    Resolves an underspecified match: it reads the match's slots, takes the values of
    the open ones from its orchestrator, and constructs the instances they describe.

    .. note:: The backend decides no value itself. What resolves a slot is a sub-agent
        below the orchestrator, and the match's conditions are applied to the result.
    """

    orchestrator: Orchestrator
    """
    The agent that resolves what the query leaves open, through the sub-agents below it.
    """

    task: Task | None = None
    """
    What the actions resolved serve, told to the orchestrator with every query; nothing
    is told when ``None``.
    """

    def __deepcopy__(self, memo: dict[int, Any]) -> LanguageModelBackend:
        """
        :return: This backend itself, so every copy of what holds it, such as the
            context a plan's candidates are tried in, asks the one orchestrator.
        """
        return self

    # %% evaluation
    def _evaluate(self, *, expression: Match[T]) -> Iterable[T]:
        self._warn_or_raise_on_unresolved_cause_(expression=expression)
        reflector = SlotReflector(stated_types=self.orchestrator.stated_types)
        slots = self._slots(expression=expression, reflector=reflector)
        assignments: list[dict[str, Any]] = [{}]
        if any(slot.is_open for slot in slots):
            assignments = self.orchestrator.slot_assignments(
                request=verbalize_expression(expression, backend=self),
                slots=slots,
                task=self.task,
                individuals_named_in_conditions=(
                    reflector.individuals_named_in_conditions(expression=expression)
                ),
            )
        yield from self._instances(
            expression=expression, slots=slots, assignments=assignments
        )

    def settle(self, *, expression: Match[T]) -> SettledMatch:
        """
        :param expression: An underspecified match.
        :return: The instances the orchestrator's values for its open slots describe,
            best first, or, when the orchestrator leaves slots open, none and how it
            answered; nothing is run.
        """
        self._warn_or_raise_on_unresolved_cause_(expression=expression)
        reflector = SlotReflector(stated_types=self.orchestrator.stated_types)
        slots = self._slots(expression=expression, reflector=reflector)
        if not any(slot.is_open for slot in slots):
            return SettledMatch(
                instances=list(
                    self._instances(
                        expression=expression, slots=slots, assignments=[{}]
                    )
                ),
                resolution=None,
            )
        resolution = self.orchestrator.resolve(
            request=verbalize_expression(expression, backend=self),
            slots=slots,
            task=self.task,
            individuals_named_in_conditions=(
                reflector.individuals_named_in_conditions(expression=expression)
            ),
        )
        if resolution.slots_left_open:
            return SettledMatch(instances=[], resolution=resolution)
        return SettledMatch(
            instances=list(
                self._instances(
                    expression=expression,
                    slots=slots,
                    assignments=resolution.assignments,
                )
            ),
            resolution=resolution,
        )

    def _slots(self, *, expression: Match[T], reflector: SlotReflector) -> list[Slot]:
        """
        :return: Every slot of the match, those it leaves to defaults included.
        :raises ReferentSlotHasNoDomain: When a slot asking for an individual is given
            nothing to choose from.
        :raises NoCandidateReferents: When what it is given to choose from is empty.
        """
        slots = [
            *reflector.reflect(expression=expression),
            *reflector.defaulted_slots(expression=expression),
        ]
        self._refuse_slots_without_candidates(slots=slots)
        return slots

    def _instances(
        self,
        *,
        expression: Match[T],
        slots: list[Slot],
        assignments: list[dict[str, Any]],
    ) -> Iterable[T]:
        """
        :param assignments: The values of the open slots, one mapping per instance.
        :return: The instances the values describe that meet the match, as its
            quantifier lets them through.
        """
        defaulted_fields = {
            slot.path: slot.attribute_name
            for slot in slots
            if slot.kind is SlotKind.DEFAULTED
        }
        constructed = [
            self._constructed(
                expression=expression,
                assignment=assignment,
                defaulted_fields=defaulted_fields,
            )
            for assignment in assignments
        ]
        yield from self._quantified(
            expression=expression,
            instances=self._meeting(expression=expression, instances=constructed),
        )

    @staticmethod
    def _refuse_slots_without_candidates(*, slots: list[Slot]) -> None:
        """
        :param slots: Every reflected slot.
        :raises ReferentSlotHasNoDomain: When a slot asking for an individual is given
            nothing to choose from.
        :raises NoCandidateReferents: When what it is given to choose from is empty.
        """
        for slot in slots:
            if not slot.selects_a_candidate:
                continue
            if slot.candidates is None:
                raise ReferentSlotHasNoDomain(
                    slot_path=slot.path, type_name=slot.type_name
                )
            if not slot.candidates:
                raise NoCandidateReferents(
                    slot_path=slot.path, type_name=slot.type_name
                )

    # %% construction and conditions
    @staticmethod
    def _constructed(
        *,
        expression: Match[T],
        assignment: dict[str, Any],
        defaulted_fields: dict[str, str],
    ) -> T:
        """
        :param expression: The match being resolved.
        :param assignment: The values of the open slots and of the defaults replaced, by
            access path.
        :param defaulted_fields: The field names of the defaults that may be replaced,
            by access path.
        :return: The instance the match describes with those values, built by the
            factory the match names, with the replaced defaults in place of its own.
        """
        instance = expression._construct_instance_from_bindings_(
            bindings={
                expression._find_assigned_variable_(access_path_name=path)._id_: value
                for path, value in assignment.items()
                if path not in defaulted_fields
            }
        )
        replaced = {
            defaulted_fields[path]: value
            for path, value in assignment.items()
            if path in defaulted_fields
        }
        if not replaced:
            return instance
        return dataclasses.replace(instance, **replaced)

    @staticmethod
    def _meeting(*, expression: Match[T], instances: list[T]) -> list[T]:
        """
        :param expression: The match being resolved.
        :param instances: Instances constructed for the match.
        :return: Those satisfying the match: the values it states and its conditions.
        """
        satisfying = expression._select_satisfying_(instances=instances)
        return list(satisfying._quantify_(quantifier_type=An)._evaluate_natively_())

    @staticmethod
    def _quantified(*, expression: Match[T], instances: list[T]) -> list[T]:
        """
        :param expression: The match being resolved.
        :param instances: Instances satisfying the match.
        :return: The instances as the match's quantifier lets them through, none when
            there are none.
        """
        if not instances:
            return []
        satisfying = expression._select_satisfying_(instances=instances)
        return list(
            satisfying._quantify_(
                quantifier_type=expression._quantifier_type_
            )._evaluate_natively_()
        )
