"""
The resolver: a krrood generative backend that fills the open slots of a query with a
language model's answer, asks again when an answer is refused, and keeps only the
instances that meet the query's conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.entity_query_language.backends import GenerativeBackend
from krrood.entity_query_language.factories import entity
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.quantifiers import An
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from krrood.utils import T
from typing_extensions import Any, Iterable

from llm_reasoner.clients.base import CompletionRequest, Exchange, LanguageModelClient
from llm_reasoner.resolver.answers import AnswerDecoder
from llm_reasoner.resolver.context import ReprCandidateRenderer, Task
from llm_reasoner.resolver.exceptions import (
    NoCandidateReferents,
    ReferentSlotHasNoDomain,
    RepairBudgetExhausted,
)
from llm_reasoner.resolver.prompts import PromptBuilder, SourceDetail
from llm_reasoner.resolver.referents import IntegerTokens
from llm_reasoner.resolver.reflection import Slot, SlotReflector
from llm_reasoner.resolver.rejections import NoValidCandidates, Rejection


# %% what an answer rests on
@dataclass(frozen=True, kw_only=True)
class Justification:
    """
    Why the model chose the values of one resolved instance.
    """

    instance: Any
    """
    The resolved instance.
    """

    why: str
    """
    The model's explanation of what it chose for the instance.
    """


# %% backend
@dataclass(kw_only=True)
class LanguageModelBackend(GenerativeBackend):
    """
    Resolves an underspecified match by asking a language model.

    Values are generated; individuals are chosen among candidates, never invented.

    .. note:: A model generates unsoundly, so the match's conditions are stated in the
        prompt and also applied to what the answer constructs.
    """

    client: LanguageModelClient
    """
    The model asked.
    """

    task: Task | None = None
    """
    What the caller is trying to achieve, when the query alone does not say.
    """

    number_of_candidates: int = 3
    """
    How many alternatives to request when the query sets no limit.
    """

    max_repairs: int = 1
    """
    How often a refused answer is sent back before giving up.
    """

    source_detail: SourceDetail = SourceDetail.FULL
    """
    How much of the queried type's definition is put in the prompt.
    """

    candidate_renderer: ReprCandidateRenderer = field(
        default_factory=ReprCandidateRenderer
    )
    """
    Describes the candidates of slots to the model.
    """

    log: list[Exchange] = field(default_factory=list, init=False)
    """
    Every exchange with the model, in order, refused answers included.
    """

    justifications: list[Justification] = field(default_factory=list, init=False)
    """
    Why each instance of the latest resolution was chosen.
    """

    @property
    def prompt_builder(self) -> PromptBuilder:
        """
        The builder of this backend's prompts, set up from its fields.
        """
        return PromptBuilder(
            referent_naming=IntegerTokens(renderer=self.candidate_renderer),
            source_detail=self.source_detail,
        )

    # %% evaluation
    def _evaluate(self, *, expression: Match[T]) -> Iterable[T]:
        self._warn_or_raise_on_unresolved_cause_(expression=expression)
        self.justifications = []
        slots = SlotReflector().reflect(expression=expression)
        self._refuse_slots_without_candidates(slots=slots)
        if any(slot.is_open for slot in slots):
            yield from self._ask(expression=expression, slots=slots)
            return
        fully_given = self._constructed(expression=expression, assignment={})
        yield from self._quantified(
            expression=expression,
            instances=self._meeting(expression=expression, instances=[fully_given]),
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

    # %% asking
    def _ask(self, *, expression: Match[T], slots: list[Slot]) -> list[T]:
        """
        :param expression: The match being resolved.
        :param slots: Every reflected slot.
        :return: The instances the first accepted answer constructs.
        :raises RepairBudgetExhausted: When every answer, repairs included, is refused.
        """
        builder = self.prompt_builder
        open_slots = [slot for slot in slots if slot.is_open]
        number_of_candidates = expression._limit_ or self.number_of_candidates
        decoder = AnswerDecoder(
            open_slots=open_slots, referent_naming=builder.referent_naming
        )
        answer_schema = builder.output_schema(
            open_slots=open_slots, number_of_candidates=number_of_candidates
        )
        system_prompt = builder.system_prompt().render()
        prompt = builder.request_prompt(
            expression=expression,
            slots=slots,
            number_of_candidates=number_of_candidates,
            task=self.task,
            backend=self,
        )
        for attempt in range(self.max_repairs + 1):
            request = CompletionRequest(
                system_prompt=system_prompt,
                user_prompt=prompt.render(),
                answer_schema=answer_schema,
            )
            answer = self.client.complete(request=request)
            self.log.append(
                Exchange(
                    request=request,
                    answer=answer,
                    client_identity=self.client.identity,
                    attempt=attempt,
                )
            )
            judged = self._judged(expression=expression, decoder=decoder, answer=answer)
            if not isinstance(judged, Rejection):
                return judged
            prompt = builder.repair_prompt(
                prompt=prompt, answer=answer, rejection=judged
            )
        raise RepairBudgetExhausted(
            attempts=self.max_repairs + 1, last_rejection=judged
        )

    def _judged(
        self, *, expression: Match[T], decoder: AnswerDecoder, answer: Any
    ) -> list[T] | Rejection:
        """
        :param expression: The match being resolved.
        :param decoder: Reads the answers to the request.
        :param answer: The model's answer, as parsed JSON data.
        :return: The instances the answer constructs that meet the match's conditions,
            each kept with its justification; or why the answer is refused.
        """
        decoded = decoder.decode(answer=answer)
        if isinstance(decoded, Rejection):
            return decoded
        constructed = [
            self._constructed(expression=expression, assignment=element.assignment)
            for element in decoded
        ]
        meeting = self._meeting(expression=expression, instances=constructed)
        if not meeting:
            return NoValidCandidates(
                constructed=len(constructed),
                broken_conditions=self._broken_conditions(
                    expression=expression, instances=constructed
                ),
            )
        self.justifications = [
            Justification(instance=instance, why=element.why)
            for instance, element in zip(constructed, decoded)
            if any(instance is kept for kept in meeting)
        ]
        return self._quantified(expression=expression, instances=meeting)

    # %% construction and conditions
    @staticmethod
    def _constructed(*, expression: Match[T], assignment: dict[str, Any]) -> T:
        """
        :param expression: The match being resolved.
        :param assignment: The values of the open slots, by access path.
        :return: The instance the match describes with those values, built by the
            factory the match names.
        """
        return expression._construct_instance_from_bindings_(
            bindings={
                expression._find_assigned_variable_(access_path_name=path)._id_: value
                for path, value in assignment.items()
            }
        )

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

    @staticmethod
    def _broken_conditions(*, expression: Match[T], instances: list[T]) -> list[str]:
        """
        :param expression: The match being resolved.
        :param instances: Instances constructed for the match.
        :return: The conditions of the match none of the instances meets, in English.
        """
        expression._variable_._update_domain_(domain=instances)
        return [
            verbalize_expression(condition)
            for condition in expression._where_conditions_
            if not list(
                entity(expression._variable_)
                .where(condition)
                ._quantify_(quantifier_type=An)
                ._evaluate_natively_()
            )
        ]
