"""
Tests of resolving an underspecified krrood query with a language model: the slots read
from the query, the prompts built from them, and the answer turned into instances.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest
from krrood.entity_query_language.factories import an, the, variable
from krrood.entity_query_language.predicate import Symbol
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.exceptions import (
    AmbiguousReferent,
    NoCandidateReferents,
    NoFittingReferent,
    ReferentSlotHasNoDomain,
    RepairBudgetExhausted,
    UnsatisfiableRequest,
)
from llm_reasoner.resolver.prompt_format import (
    AcceptedType,
    AcceptKey,
    BlockAttribute,
    PromptSection,
    RuleName,
    SchemaKey,
    SlotKey,
)
from llm_reasoner.resolver.prompts import RequestAnswerKey, SourceDetail
from llm_reasoner.resolver.referents import IntegerTokens, ReferentAnswerKey
from llm_reasoner.resolver.reflection import Slot, SlotGroup, SlotKind, SlotReflector
from llm_reasoner.resolver.rejections import (
    AnswerMalformed,
    MalformedAnswerReason,
    MissingSlotInResponse,
    NoValidCandidates,
    Rejection,
    SlotValueRejected,
    UnknownSlotInResponse,
)

from .prompt_sections import RenderedPrompt
from .resolver_mimics import (
    ActionDocumentedInParagraphs,
    ActionInheritingItsPlan,
    ActionOnAKindOfContainer,
    ActionPlannedByItsParent,
    ActionWithADefaultChoice,
    ActionWithANestedDescription,
    ActionWithAValueOfSeveralTypes,
    ActionWithBodyAndValueSlots,
    Bowl,
    CandidateBody,
    Container,
    Cup,
    Grip,
    LimitsSpeed,
    Side,
)
from .scripted_answers import ScriptedAnswer
from .scripted_client import ScriptedClient


# %% helpers
def slot_path(owner: type, *attribute_names: str) -> str:
    """
    :return: The access path of an attribute of a queried type, as a slot names it.
    """
    return ".".join([owner.__name__, *attribute_names])


def tilt_query(*bodies: CandidateBody) -> Match:
    """
    :return: A query for a tilting action whose body, among those given, and angle are
        both left open.
    """
    return the(ActionWithBodyAndValueSlots)(
        source=variable(CandidateBody, list(bodies)), angle=...
    )


def backend_answering(*answers: ScriptedAnswer, **settings) -> LanguageModelBackend:
    """
    :return: A backend whose model gives those answers, in order.
    """
    return LanguageModelBackend(
        client=ScriptedClient(answers=[answer.data() for answer in answers]),
        **settings,
    )


def reflected(query: Match) -> list[Slot]:
    return SlotReflector().reflect(expression=query)


def request_prompt(query: Match, **settings) -> RenderedPrompt:
    """
    :return: The prompt a backend with those settings asks the query with.
    """
    backend = backend_answering(**settings)
    prompt = backend.prompt_builder.request_prompt(
        expression=query,
        slots=reflected(query),
        number_of_candidates=backend.number_of_candidates,
        task=backend.task,
        backend=backend,
    )
    return RenderedPrompt(text=prompt.render())


def declared_field(owner: type, name: str) -> dataclasses.Field:
    (declared,) = [
        declared for declared in dataclasses.fields(owner) if declared.name == name
    ]
    return declared


@pytest.fixture
def jug() -> CandidateBody:
    return CandidateBody(name="jug")


@pytest.fixture
def pot() -> CandidateBody:
    return CandidateBody(name="pot")


# %% the slots read from a query
class TestSlotReflection:
    def test_a_slot_carries_every_paragraph_of_its_fields_docstring(self):
        (tilt,) = reflected(the(ActionDocumentedInParagraphs)(tilt=...))
        documented = AttributeDocstrings(described_class=ActionDocumentedInParagraphs)
        assert tilt.docstring == documented.by_attribute_name()[tilt.attribute_name]
        assert len(tilt.docstring.split("\n\n")) == 2

    def test_a_slot_for_a_field_a_mixin_declares_carries_the_mixins_docstring(self):
        (speed_limit,) = reflected(the(ActionDocumentedInParagraphs)(speed_limit=...))
        documented = AttributeDocstrings(described_class=LimitsSpeed)
        assert (
            speed_limit.docstring
            == documented.by_attribute_name()[speed_limit.attribute_name]
        )

    def test_a_given_value_is_a_bound_slot(self, jug):
        source, side = reflected(
            the(ActionWithADefaultChoice)(
                source=variable(CandidateBody, [jug]), side=Side.LEFT
            )
        )
        assert (source.kind, side.kind) == (SlotKind.REFERENT, SlotKind.BOUND)
        assert side.bound_value is Side.LEFT

    def test_a_variable_without_a_domain_ranges_over_the_instances_krrood_knows(
        self, jug
    ):
        source, _ = reflected(
            the(ActionWithBodyAndValueSlots)(source=variable(CandidateBody), angle=...)
        )
        assert any(candidate is jug for candidate in source.candidates)

    def test_a_slot_declared_as_a_type_ranges_over_the_kind_and_its_subclasses(self):
        (kind,) = reflected(the(ActionOnAKindOfContainer)(container_kind=...))
        assert kind.kind is SlotKind.SORTAL
        assert kind.candidates == [Container, Cup, Bowl]

    def test_a_slot_of_several_generatable_types_is_a_value(self):
        (amount,) = reflected(the(ActionWithAValueOfSeveralTypes)(amount=...))
        assert amount.kind is SlotKind.VALUE
        assert amount.decodable_types == [int, str]

    def test_a_slot_inside_a_nested_description_names_what_it_is_filled_through(self):
        (force,) = reflected(
            the(ActionWithANestedDescription)(grip=the(Grip)(force=...))
        )
        documented = AttributeDocstrings(described_class=ActionWithANestedDescription)
        assert force.group == SlotGroup(
            path=slot_path(ActionWithANestedDescription, "grip"),
            described_type=Grip,
            docstring=documented.by_attribute_name()["grip"],
        )


# %% the prompts
class TestPrompt:
    def test_every_open_slot_is_asked_for_with_its_docstring(self, jug):
        prompt = request_prompt(tilt_query(jug))
        documented = AttributeDocstrings(described_class=ActionWithBodyAndValueSlots)
        meanings = {
            name: prompt.slot_entry(path=slot_path(ActionWithBodyAndValueSlots, name))[
                SlotKey.MEANING
            ]
            for name in ("source", "angle")
        }
        assert meanings == documented.by_attribute_name()

    def test_the_request_states_the_query_with_its_conditions(self, jug):
        query = tilt_query(jug)
        query.where(query._variable_.angle < 1.0)
        backend = backend_answering()
        prompt = request_prompt(query)
        assert prompt.bodies(section=PromptSection.REQUEST) == [
            verbalize_expression(query, backend=backend)
        ]

    def test_the_task_is_stated_only_when_the_caller_gives_one(self, jug):
        task = Task(goal="Pour slowly; the glass is nearly full.")
        with_task = request_prompt(tilt_query(jug), task=task)
        without_task = request_prompt(tilt_query(jug))
        assert with_task.bodies(section=PromptSection.TASK) == [task.goal]
        assert without_task.bodies(section=PromptSection.TASK) == []

    def test_a_candidate_is_listed_under_its_token_with_its_description(self, jug, pot):
        prompt = request_prompt(tilt_query(jug, pot))
        naming = IntegerTokens()
        (source, _) = reflected(tilt_query(jug, pot))
        entry = prompt.slot_entry(path=source.path)
        assert entry[SlotKey.CANDIDATES] == naming.listed_candidates(slot=source)
        assert entry[SlotKey.ACCEPTS] == [naming.accepted]
        assert naming.accepted[AcceptKey.TYPE] == AcceptedType.NUMBER

    def test_a_value_slot_is_stated_as_data_from_its_definition(self, jug):
        prompt = request_prompt(tilt_query(jug))
        entry = prompt.slot_entry(path=slot_path(ActionWithBodyAndValueSlots, "angle"))
        angle = declared_field(ActionWithBodyAndValueSlots, "angle")
        assert entry[SlotKey.DEFAULT] == angle.default
        assert entry[SlotKey.ACCEPTS] == [{AcceptKey.TYPE: AcceptedType.NUMBER}]

    def test_a_default_is_shown_as_an_answer_would_write_it(self, jug):
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=...
        )
        entry = request_prompt(query).slot_entry(
            path=slot_path(ActionWithADefaultChoice, "side")
        )
        side = declared_field(ActionWithADefaultChoice, "side")
        assert entry[SlotKey.DEFAULT] == side.default.name
        assert entry[SlotKey.ACCEPTS] == [
            {AcceptKey.ENUM: [member.name for member in Side]}
        ]

    def test_a_given_value_is_shown_as_an_answer_would_write_it(self, jug):
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=Side.LEFT
        )
        given = request_prompt(query).data(section=PromptSection.GIVEN)
        assert given == [
            {
                SlotKey.PATH: slot_path(ActionWithADefaultChoice, "side"),
                SlotKey.VALUE: Side.LEFT.name,
            }
        ]

    def test_a_slot_whose_field_defaults_to_nothing_accepts_null(self, jug):
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), depth=...
        )
        entry = request_prompt(query).slot_entry(
            path=slot_path(ActionWithADefaultChoice, "depth")
        )
        assert entry[SlotKey.ACCEPTS] == [
            {AcceptKey.TYPE: AcceptedType.NUMBER},
            {AcceptKey.TYPE: AcceptedType.NULL},
        ]

    def test_a_slot_of_several_types_accepts_each_of_them(self):
        query = the(ActionWithAValueOfSeveralTypes)(amount=...)
        entry = request_prompt(query).slot_entry(
            path=slot_path(ActionWithAValueOfSeveralTypes, "amount")
        )
        assert entry[SlotKey.ACCEPTS] == [
            {AcceptKey.TYPE: AcceptedType.NUMBER},
            {AcceptKey.TYPE: AcceptedType.STRING},
        ]

    def test_the_answer_schema_asks_for_every_open_slot_and_the_limit(self, jug):
        query = an(ActionWithBodyAndValueSlots)(
            source=variable(CandidateBody, [jug]), angle=...
        )
        query.limit(n=2)
        backend = backend_answering(ScriptedAnswer.BODY_AND_ANGLE_CHOSEN)
        list(query.evaluate(backend=backend))
        (exchange,) = backend.log
        schema = exchange.request.answer_schema
        open_paths = [slot.path for slot in reflected(query)]
        assert schema[SchemaKey.MAX_ITEMS] == query._limit_
        assert schema[SchemaKey.ITEMS][SchemaKey.REQUIRED] == [
            *open_paths,
            RequestAnswerKey.WHY,
        ]
        assert (
            RenderedPrompt(text=exchange.request.user_prompt).data(
                section=PromptSection.OUTPUT
            )
            == schema
        )

    def test_the_rules_are_each_stated_once_under_their_name(self):
        rules = backend_answering().prompt_builder.rules()
        assert [rule.name for rule in rules] == list(RuleName)

    def test_the_verdicts_are_offered_only_for_slots_with_candidates(self):
        for rule in (
            IntegerTokens.no_fitting_candidate_rule,
            IntegerTokens.equally_fitting_rule,
        ):
            assert f'"{SlotKey.CANDIDATES}"' in rule.text

    def test_every_prompt_is_made_only_of_tagged_sections(self, jug):
        backend = backend_answering(
            ScriptedAnswer.ANSWER_NOT_AN_ARRAY, ScriptedAnswer.BODY_AND_ANGLE_CHOSEN
        )
        list(tilt_query(jug).evaluate(backend=backend))
        prompts = [backend.log[0].request.system_prompt] + [
            exchange.request.user_prompt for exchange in backend.log
        ]
        assert [
            RenderedPrompt(text=prompt).text_outside_sections() for prompt in prompts
        ] == [""] * 3


class TestSourceShown:
    def test_the_backend_shows_the_source_of_the_queried_type_by_default(self, jug):
        prompt = request_prompt(tilt_query(jug))
        (source,) = prompt.bodies(section=PromptSection.SOURCE)
        assert inspect.getsource(ActionWithBodyAndValueSlots).rstrip() in source

    def test_the_source_of_a_parent_in_the_same_module_is_shown_too(self, jug):
        query = the(ActionInheritingItsPlan)(source=variable(CandidateBody, [jug]))
        shown = "\n".join(request_prompt(query).bodies(section=PromptSection.SOURCE))
        assert inspect.getsource(ActionPlannedByItsParent).rstrip() in shown
        assert inspect.getsource(Symbol).rstrip() not in shown

    def test_only_the_docstrings_are_shown_when_the_signature_is_asked_for(self, jug):
        prompt = request_prompt(tilt_query(jug), source_detail=SourceDetail.SIGNATURE)
        assert prompt.bodies(section=PromptSection.SOURCE) == []
        assert prompt.bodies(section=PromptSection.DESCRIPTION) == [
            inspect.getdoc(ActionWithBodyAndValueSlots)
        ]

    def test_no_type_is_described_when_none_is_asked_for(self, jug):
        prompt = request_prompt(tilt_query(jug), source_detail=SourceDetail.NONE)
        assert prompt.bodies(section=PromptSection.SOURCE) == []
        assert prompt.bodies(section=PromptSection.DESCRIPTION) == []


# %% resolution
class TestResolution:
    def test_the_answer_chooses_the_body_and_sets_the_angle(self, jug):
        (expected,) = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN.data()
        backend = backend_answering(ScriptedAnswer.BODY_AND_ANGLE_CHOSEN)
        (action,) = tilt_query(jug).evaluate(backend=backend)
        assert action.source is jug
        assert action.angle == expected[slot_path(type(action), "angle")]
        assert [exchange.attempt for exchange in backend.log] == [0]

    def test_a_token_names_the_candidate_listed_under_it(self, jug, pot):
        backend = backend_answering(ScriptedAnswer.SECOND_BODY_AND_ANGLE_CHOSEN)
        (action,) = tilt_query(jug, pot).evaluate(backend=backend)
        assert action.source is pot

    def test_the_explanation_of_an_answer_is_kept_with_its_instance(self, jug):
        (expected,) = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN_WITH_WHY.data()
        backend = backend_answering(ScriptedAnswer.BODY_AND_ANGLE_CHOSEN_WITH_WHY)
        (action,) = tilt_query(jug).evaluate(backend=backend)
        (justification,) = backend.justifications
        assert justification.instance is action
        assert justification.why == expected[RequestAnswerKey.WHY]

    def test_every_element_of_an_answer_is_resolved(self, jug):
        expected = ScriptedAnswer.TWO_ANGLES_FOR_THE_BODY.data()
        backend = backend_answering(ScriptedAnswer.TWO_ANGLES_FOR_THE_BODY)
        query = an(ActionWithBodyAndValueSlots)(
            source=variable(CandidateBody, [jug]), angle=...
        )
        actions = list(query.evaluate(backend=backend))
        angle = slot_path(ActionWithBodyAndValueSlots, "angle")
        assert [action.angle for action in actions] == [
            element[angle] for element in expected
        ]

    def test_slots_whose_fields_default_to_nothing_may_be_left_empty(self, jug):
        backend = backend_answering(ScriptedAnswer.DEPTH_AND_SUPPORT_LEFT_EMPTY)
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]),
            depth=...,
            support=variable(CandidateBody, [jug]),
        )
        (action,) = query.evaluate(backend=backend)
        assert action.source is jug
        assert (action.depth, action.support) == (None, None)

    def test_an_enumeration_is_answered_by_the_name_of_its_member(self, jug):
        (expected,) = ScriptedAnswer.SIDE_NAMED.data()
        backend = backend_answering(ScriptedAnswer.SIDE_NAMED)
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=...
        )
        (action,) = query.evaluate(backend=backend)
        assert action.side is Side[expected[slot_path(type(action), "side")]]

    def test_a_kind_is_chosen_by_its_token(self):
        (expected,) = ScriptedAnswer.KIND_CHOSEN.data()
        backend = backend_answering(ScriptedAnswer.KIND_CHOSEN)
        query = the(ActionOnAKindOfContainer)(container_kind=...)
        (kind,) = reflected(query)
        (action,) = query.evaluate(backend=backend)
        assert action.container_kind is kind.candidates[expected[kind.path]]

    @pytest.mark.parametrize(
        "answer", [ScriptedAnswer.AMOUNT_AS_A_WORD, ScriptedAnswer.AMOUNT_AS_A_COUNT]
    )
    def test_a_slot_of_several_types_takes_a_value_of_any_of_them(self, answer):
        (expected,) = answer.data()
        backend = backend_answering(answer)
        (action,) = the(ActionWithAValueOfSeveralTypes)(amount=...).evaluate(
            backend=backend
        )
        assert action.amount == expected[slot_path(type(action), "amount")]
        assert type(action.amount) is type(expected[slot_path(type(action), "amount")])

    def test_a_nested_description_is_filled_through_its_slot(self):
        (expected,) = ScriptedAnswer.GRIP_FORCE_CHOSEN.data()
        backend = backend_answering(ScriptedAnswer.GRIP_FORCE_CHOSEN)
        query = the(ActionWithANestedDescription)(grip=the(Grip)(force=...))
        (action,) = query.evaluate(backend=backend)
        assert action.grip.force == expected[slot_path(type(action), "grip", "force")]

    def test_a_query_leaving_nothing_open_is_constructed_without_asking(self, jug):
        angle = declared_field(ActionWithBodyAndValueSlots, "angle").default
        backend = backend_answering()
        query = the(ActionWithBodyAndValueSlots)(source=jug, angle=angle)
        (action,) = query.evaluate(backend=backend)
        assert (action.source, action.angle) == (jug, angle)
        assert backend.client.requests == []

    def test_a_query_leaving_nothing_open_and_breaking_its_condition_yields_nothing(
        self, jug
    ):
        angle = declared_field(ActionWithBodyAndValueSlots, "angle").default
        query = an(ActionWithBodyAndValueSlots)(source=jug, angle=angle)
        query.where(query._variable_.angle > angle)
        assert list(query.evaluate(backend=backend_answering())) == []


# %% refused answers
class TestRepair:
    def test_a_refused_answer_is_sent_back_once_with_why_as_data(self, jug):
        backend = backend_answering(
            ScriptedAnswer.ANSWER_NOT_AN_ARRAY, ScriptedAnswer.BODY_AND_ANGLE_CHOSEN
        )
        (action,) = tilt_query(jug).evaluate(backend=backend)
        repair = RenderedPrompt(text=backend.log[1].request.user_prompt)
        rejection = AnswerMalformed(reason=MalformedAnswerReason.NOT_A_FILLED_ARRAY)
        assert action.source is jug
        assert [exchange.attempt for exchange in backend.log] == [0, 1]
        assert repair.data(section=PromptSection.REJECTION) == rejection.details()
        assert (
            repair.data(section=PromptSection.REJECTED_ANSWER)
            == ScriptedAnswer.ANSWER_NOT_AN_ARRAY.data()
        )
        assert f'{BlockAttribute.KIND}="{type(rejection).__name__}"' in repair.text

    @pytest.mark.parametrize(
        ("answer", "rejection_type"),
        [
            (ScriptedAnswer.ANSWER_NOT_AN_ARRAY, AnswerMalformed),
            (ScriptedAnswer.ELEMENT_NOT_AN_OBJECT, AnswerMalformed),
            (ScriptedAnswer.UNKNOWN_SLOT_ANSWERED, UnknownSlotInResponse),
            (ScriptedAnswer.ANGLE_LEFT_UNANSWERED, MissingSlotInResponse),
            (ScriptedAnswer.ANGLE_AS_TEXT, SlotValueRejected),
            (ScriptedAnswer.TOKEN_OUT_OF_RANGE, SlotValueRejected),
        ],
    )
    def test_an_answer_the_slots_do_not_accept_is_refused(
        self, jug, answer: ScriptedAnswer, rejection_type: type[Rejection]
    ):
        backend = backend_answering(answer, max_repairs=0)
        with pytest.raises(RepairBudgetExhausted) as raised:
            list(tilt_query(jug).evaluate(backend=backend))
        assert type(raised.value.last_rejection) is rejection_type
        assert raised.value.attempts == len(backend.log)

    def test_an_answer_breaking_a_condition_is_sent_back_naming_it(self, jug):
        (expected,) = ScriptedAnswer.BODY_AND_SMALL_ANGLE_CHOSEN.data()
        (refused,) = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN.data()
        angle = slot_path(ActionWithBodyAndValueSlots, "angle")
        backend = backend_answering(
            ScriptedAnswer.BODY_AND_ANGLE_CHOSEN,
            ScriptedAnswer.BODY_AND_SMALL_ANGLE_CHOSEN,
        )
        query = tilt_query(jug)
        condition = query._variable_.angle < (expected[angle] + refused[angle]) / 2
        query.where(condition)
        (action,) = query.evaluate(backend=backend)
        repair = RenderedPrompt(text=backend.log[1].request.user_prompt)
        assert action.angle == expected[angle]
        assert (
            repair.data(section=PromptSection.REJECTION)
            == NoValidCandidates(
                constructed=1, broken_conditions=[verbalize_expression(condition)]
            ).details()
        )

    def test_answers_breaking_a_condition_every_time_end_the_resolution(self, jug):
        backend = backend_answering(*[ScriptedAnswer.BODY_AND_ANGLE_CHOSEN] * 2)
        query = tilt_query(jug)
        query.where(query._variable_.angle < 0.0)
        with pytest.raises(RepairBudgetExhausted) as raised:
            list(query.evaluate(backend=backend))
        assert type(raised.value.last_rejection) is NoValidCandidates
        assert raised.value.attempts == backend.max_repairs + 1


# %% verdicts and slots that cannot be filled
class TestVerdicts:
    def test_an_answer_may_say_the_conditions_cannot_all_hold(self, jug):
        (expected,) = ScriptedAnswer.REQUEST_UNSATISFIABLE.data()
        backend = backend_answering(ScriptedAnswer.REQUEST_UNSATISFIABLE)
        query = tilt_query(jug)
        query.where(query._variable_.angle < 1.0, query._variable_.angle > 2.0)
        with pytest.raises(UnsatisfiableRequest) as raised:
            list(query.evaluate(backend=backend))
        assert raised.value.reason == expected[RequestAnswerKey.UNSATISFIABLE]
        assert [exchange.attempt for exchange in backend.log] == [0]

    def test_an_answer_may_say_no_candidate_fits(self, jug):
        (expected,) = ScriptedAnswer.SOURCE_HAS_NO_FITTING_CANDIDATE.data()
        source = slot_path(ActionWithBodyAndValueSlots, "source")
        backend = backend_answering(ScriptedAnswer.SOURCE_HAS_NO_FITTING_CANDIDATE)
        with pytest.raises(NoFittingReferent) as raised:
            list(tilt_query(jug).evaluate(backend=backend))
        assert raised.value.slot_path == source
        assert (
            raised.value.reason
            == expected[source][ReferentAnswerKey.NO_FITTING_CANDIDATE]
        )

    def test_an_answer_may_name_equally_fitting_candidates(self, jug, pot):
        backend = backend_answering(ScriptedAnswer.SOURCE_EQUALLY_FITTING)
        with pytest.raises(AmbiguousReferent) as raised:
            list(tilt_query(jug, pot).evaluate(backend=backend))
        assert [
            candidate is body
            for candidate, body in zip(raised.value.candidates, [jug, pot])
        ] == [True, True]

    def test_a_slot_asking_for_an_individual_needs_something_to_choose_from(self):
        query = the(ActionWithBodyAndValueSlots)(source=..., angle=...)
        with pytest.raises(ReferentSlotHasNoDomain) as raised:
            list(query.evaluate(backend=backend_answering()))
        assert raised.value.slot_path == slot_path(
            ActionWithBodyAndValueSlots, "source"
        )

    def test_a_slot_whose_candidates_are_none_is_refused(self):
        with pytest.raises(NoCandidateReferents) as raised:
            list(tilt_query().evaluate(backend=backend_answering()))
        assert raised.value.type_name == CandidateBody.__name__
