"""
Tests of the parts a resolution is made of: the slots read from a query, the prompts
built from them, and an answer read back into slot values.
"""

from __future__ import annotations

import inspect

import pytest
from krrood.entity_query_language.factories import the, variable
from krrood.entity_query_language.predicate import Symbol
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.resolver.answers import AnswerDecoder
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.exceptions import (
    AmbiguousReferent,
    NoFittingReferent,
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
from llm_reasoner.resolver.prompts import PromptBuilder, RequestAnswerKey, SourceDetail
from llm_reasoner.resolver.referents import IntegerTokens, ReferentAnswerKey
from llm_reasoner.resolver.reflection import SlotGroup, SlotKind, SlotReflector
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.rejections import (
    AnswerMalformed,
    MalformedAnswerReason,
    MissingSlotInResponse,
    NoValidCandidates,
    SlotValueRejected,
    UnknownSlotInResponse,
)

from .prompt_sections import RenderedPrompt
from .resolver_mimics import (
    ActionDocumentedInParagraphs,
    ActionInheritingItsPlan,
    ActionOnAKindOfContainer,
    ActionPassingAPlace,
    ActionToAPlace,
    ActionPlannedByItsParent,
    ActionWithADefaultChoice,
    ActionWithANestedDescription,
    ActionWithAParameterFromAMixin,
    ActionWithAValueOfSeveralTypes,
    ActionWithBodyAndValueSlots,
    Bowl,
    CandidateBody,
    Container,
    Cup,
    Grip,
    LimitsSpeed,
    Place,
    Side,
)
from .resolver_queries import (
    declared_field,
    defaulted_slots,
    open_slots,
    reflected,
    slot_path,
    tilt_query,
)
from .scripted_answers import ScriptedAnswer


# %% helpers
def request_prompt(query: Match, **settings) -> RenderedPrompt:
    """
    :return: The prompt asking for the query's open slots, built with those settings.
    """
    prompt = PromptBuilder(source_detail=SourceDetail.FULL).request_prompt(
        expression=query,
        slots=reflected(query),
        **{"number_of_candidates": 1, **settings},
    )
    return RenderedPrompt(text=prompt.render())


def decoder_of(query: Match) -> AnswerDecoder:
    """
    :return: What reads the answers to the query's open slots.
    """
    return AnswerDecoder(open_slots=open_slots(query))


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


# %% the fields a query leaves to their defaults
class TestDefaultedSlots:
    def test_the_fields_left_out_that_a_model_can_state_are_defaulted_slots(self, jug):
        slots = defaulted_slots(
            the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        )
        assert [slot.path for slot in slots if slot.kind is SlotKind.DEFAULTED] == [
            slot_path(ActionWithADefaultChoice, "side"),
            slot_path(ActionWithADefaultChoice, "depth"),
        ]

    def test_a_field_the_query_names_is_no_defaulted_slot(self, jug):
        slots = defaulted_slots(
            the(ActionWithADefaultChoice)(
                source=variable(CandidateBody, [jug]), depth=...
            )
        )
        assert [slot.path for slot in slots] == [
            slot_path(ActionWithADefaultChoice, "side"),
            slot_path(ActionWithADefaultChoice, "support"),
        ]

    def test_a_field_declaring_no_default_is_no_defaulted_slot(self):
        assert defaulted_slots(the(ActionWithAValueOfSeveralTypes)()) == []

    def test_a_defaulted_slot_keeps_its_fields_default_and_is_not_open(self, jug):
        side, *_ = defaulted_slots(
            the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        )
        assert (side.kind, side.is_open, side.declared_default.value) == (
            SlotKind.DEFAULTED,
            False,
            declared_field(ActionWithADefaultChoice, "side").default,
        )

    def test_a_field_left_out_that_no_model_can_state_is_kept_unstatable(self, jug):
        slots = defaulted_slots(
            the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        )
        assert {slot.attribute_name: slot.kind for slot in slots} == {
            "side": SlotKind.DEFAULTED,
            "depth": SlotKind.DEFAULTED,
            "support": SlotKind.UNSTATABLE,
        }

    def test_an_unstatable_default_is_not_open(self, jug):
        *_, support = defaulted_slots(
            the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        )
        assert support.is_open is False

    def test_a_field_a_specialised_class_declares_is_inherited_not_defaulted(self):
        slots = defaulted_slots(the(ActionDocumentedInParagraphs)())
        assert {slot.attribute_name: slot.kind for slot in slots} == {
            "speed_limit": SlotKind.INHERITED,
            "tilt": SlotKind.DEFAULTED,
        }

    def test_a_field_a_parameter_mixin_declares_is_defaulted_not_inherited(self):
        slots = defaulted_slots(the(ActionWithAParameterFromAMixin)())
        assert {slot.attribute_name: slot.kind for slot in slots} == {
            "speed_limit": SlotKind.INHERITED,
            "clearance": SlotKind.DEFAULTED,
            "tilt": SlotKind.DEFAULTED,
        }


# %% slots a sub-agent states in a form of its own
class TestStatedSlots:
    def test_an_open_slot_of_a_type_a_subagent_states_is_stated_and_open(self):
        (destination,) = SlotReflector(stated_types=(Place,)).reflect(
            expression=the(ActionToAPlace)(destination=...)
        )
        assert (destination.kind, destination.is_open) == (SlotKind.STATED, True)

    def test_an_open_slot_of_a_type_no_subagent_states_is_no_stated_slot(self):
        (destination,) = reflected(the(ActionToAPlace)(destination=...))
        assert destination.kind is not SlotKind.STATED

    def test_a_field_left_out_of_a_type_a_subagent_states_is_a_defaulted_slot(self):
        slots = SlotReflector(stated_types=(Place,)).defaulted_slots(
            expression=the(ActionPassingAPlace)(destination=...)
        )
        assert [(slot.path, slot.kind) for slot in slots] == [
            (slot_path(ActionPassingAPlace, "waypoint"), SlotKind.DEFAULTED)
        ]


# %% the request prompt
class TestRequestPrompt:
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
        assert request_prompt(query).bodies(section=PromptSection.REQUEST) == [
            verbalize_expression(query)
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

    def test_the_answer_schema_asks_for_every_open_slot_up_to_the_number_wanted(
        self, jug
    ):
        query = tilt_query(jug)
        number_of_candidates = 2
        schema = PromptBuilder.output_schema(
            open_slots=open_slots(query), number_of_candidates=number_of_candidates
        )
        prompt = request_prompt(query, number_of_candidates=number_of_candidates)
        assert schema[SchemaKey.MAX_ITEMS] == number_of_candidates
        assert schema[SchemaKey.ITEMS][SchemaKey.REQUIRED] == [
            *(slot.path for slot in open_slots(query)),
            RequestAnswerKey.WHY,
        ]
        assert prompt.data(section=PromptSection.OUTPUT) == schema


class TestSourceShown:
    def test_the_source_of_the_queried_type_is_shown_in_full(self, jug):
        (source,) = request_prompt(tilt_query(jug)).bodies(section=PromptSection.SOURCE)
        assert inspect.getsource(ActionWithBodyAndValueSlots).rstrip() in source

    def test_the_source_of_a_parent_in_the_same_module_is_shown_too(self, jug):
        query = the(ActionInheritingItsPlan)(source=variable(CandidateBody, [jug]))
        shown = "\n".join(request_prompt(query).bodies(section=PromptSection.SOURCE))
        assert inspect.getsource(ActionPlannedByItsParent).rstrip() in shown
        assert inspect.getsource(Symbol).rstrip() not in shown

    def test_only_the_docstrings_are_shown_when_the_signature_is_asked_for(self, jug):
        prompt = PromptBuilder(source_detail=SourceDetail.SIGNATURE).request_prompt(
            expression=tilt_query(jug),
            slots=reflected(tilt_query(jug)),
            number_of_candidates=1,
        )
        rendered = RenderedPrompt(text=prompt.render())
        assert rendered.bodies(section=PromptSection.SOURCE) == []
        assert rendered.bodies(section=PromptSection.DESCRIPTION) == [
            inspect.getdoc(ActionWithBodyAndValueSlots)
        ]

    def test_no_type_is_described_when_none_is_asked_for(self, jug):
        prompt = PromptBuilder(source_detail=SourceDetail.NONE).request_prompt(
            expression=tilt_query(jug),
            slots=reflected(tilt_query(jug)),
            number_of_candidates=1,
        )
        rendered = RenderedPrompt(text=prompt.render())
        assert rendered.bodies(section=PromptSection.SOURCE) == []
        assert rendered.bodies(section=PromptSection.DESCRIPTION) == []


# %% the system and repair prompts
class TestSystemAndRepairPrompts:
    def test_the_rules_are_each_stated_once_under_their_name(self):
        assert [rule.name for rule in PromptBuilder().rules()] == list(RuleName)

    def test_the_verdicts_are_offered_only_for_slots_with_candidates(self):
        for rule in (
            IntegerTokens.no_fitting_candidate_rule,
            IntegerTokens.equally_fitting_rule,
        ):
            assert f'"{SlotKey.CANDIDATES}"' in rule.text

    def test_a_refused_answer_is_sent_back_with_why_as_data(self, jug):
        builder = PromptBuilder()
        query = tilt_query(jug)
        request = builder.request_prompt(
            expression=query, slots=reflected(query), number_of_candidates=1
        )
        answer = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN.data()
        rejection = NoValidCandidates(constructed=1, broken_conditions=["too steep"])
        repair = RenderedPrompt(
            text=builder.repair_prompt(
                prompt=request, answer=answer, rejection=rejection
            ).render()
        )
        assert repair.text.startswith(request.render())
        assert repair.data(section=PromptSection.REJECTED_ANSWER) == answer
        assert repair.data(section=PromptSection.REJECTION) == rejection.details()
        assert f'{BlockAttribute.KIND}="{type(rejection).__name__}"' in repair.text

    def test_every_prompt_is_made_only_of_tagged_sections(self, jug):
        builder = PromptBuilder()
        query = tilt_query(jug)
        request = builder.request_prompt(
            expression=query, slots=reflected(query), number_of_candidates=1
        )
        repair = builder.repair_prompt(
            prompt=request,
            answer=ScriptedAnswer.ANSWER_NOT_AN_ARRAY.data(),
            rejection=AnswerMalformed(reason=MalformedAnswerReason.NOT_A_FILLED_ARRAY),
        )
        prompts = [builder.system_prompt(), request, repair]
        assert [
            RenderedPrompt(text=prompt.render()).text_outside_sections()
            for prompt in prompts
        ] == [""] * len(prompts)


# %% an answer read back into slot values
class TestAnswerDecoding:
    def test_a_token_and_a_number_become_the_body_and_the_angle(self, jug):
        (expected,) = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN.data()
        (element,) = decoder_of(tilt_query(jug)).decode(
            answer=ScriptedAnswer.BODY_AND_ANGLE_CHOSEN.data()
        )
        source = slot_path(ActionWithBodyAndValueSlots, "source")
        angle = slot_path(ActionWithBodyAndValueSlots, "angle")
        assert element.assignment[source] is jug
        assert element.assignment[angle] == expected[angle]

    def test_a_token_names_the_candidate_listed_under_it(self, jug, pot):
        (element,) = decoder_of(tilt_query(jug, pot)).decode(
            answer=ScriptedAnswer.SECOND_BODY_AND_ANGLE_CHOSEN.data()
        )
        assert element.assignment[slot_path(ActionWithBodyAndValueSlots, "source")] is (
            pot
        )

    def test_the_explanation_of_an_element_is_kept_with_it(self, jug):
        (expected,) = ScriptedAnswer.BODY_AND_ANGLE_CHOSEN_WITH_WHY.data()
        (element,) = decoder_of(tilt_query(jug)).decode(
            answer=ScriptedAnswer.BODY_AND_ANGLE_CHOSEN_WITH_WHY.data()
        )
        assert element.why == expected[RequestAnswerKey.WHY]

    def test_every_element_of_an_answer_is_decoded(self, jug):
        expected = ScriptedAnswer.TWO_ANGLES_FOR_THE_BODY.data()
        decoded = decoder_of(tilt_query(jug)).decode(
            answer=ScriptedAnswer.TWO_ANGLES_FOR_THE_BODY.data()
        )
        angle = slot_path(ActionWithBodyAndValueSlots, "angle")
        assert [element.assignment[angle] for element in decoded] == [
            element[angle] for element in expected
        ]

    def test_slots_whose_fields_default_to_nothing_may_be_left_empty(self, jug):
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]),
            depth=...,
            support=variable(CandidateBody, [jug]),
        )
        (element,) = decoder_of(query).decode(
            answer=ScriptedAnswer.DEPTH_AND_SUPPORT_LEFT_EMPTY.data()
        )
        assert element.assignment == {
            slot_path(ActionWithADefaultChoice, "source"): jug,
            slot_path(ActionWithADefaultChoice, "depth"): None,
            slot_path(ActionWithADefaultChoice, "support"): None,
        }

    def test_an_enumeration_is_answered_by_the_name_of_its_member(self, jug):
        (expected,) = ScriptedAnswer.SIDE_NAMED.data()
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=...
        )
        (element,) = decoder_of(query).decode(answer=ScriptedAnswer.SIDE_NAMED.data())
        side = slot_path(ActionWithADefaultChoice, "side")
        assert element.assignment[side] is Side[expected[side]]

    def test_a_kind_is_chosen_by_its_token(self):
        (expected,) = ScriptedAnswer.KIND_CHOSEN.data()
        query = the(ActionOnAKindOfContainer)(container_kind=...)
        (kind,) = reflected(query)
        (element,) = decoder_of(query).decode(answer=ScriptedAnswer.KIND_CHOSEN.data())
        assert element.assignment[kind.path] is kind.candidates[expected[kind.path]]

    @pytest.mark.parametrize(
        "answer", [ScriptedAnswer.AMOUNT_AS_A_WORD, ScriptedAnswer.AMOUNT_AS_A_COUNT]
    )
    def test_a_slot_of_several_types_takes_a_value_of_any_of_them(
        self, answer: ScriptedAnswer
    ):
        (expected,) = answer.data()
        amount = slot_path(ActionWithAValueOfSeveralTypes, "amount")
        (element,) = decoder_of(the(ActionWithAValueOfSeveralTypes)(amount=...)).decode(
            answer=answer.data()
        )
        assert element.assignment[amount] == expected[amount]
        assert type(element.assignment[amount]) is type(expected[amount])

    def test_a_slot_inside_a_nested_description_is_answered_by_its_path(self):
        (expected,) = ScriptedAnswer.GRIP_FORCE_CHOSEN.data()
        query = the(ActionWithANestedDescription)(grip=the(Grip)(force=...))
        (element,) = decoder_of(query).decode(
            answer=ScriptedAnswer.GRIP_FORCE_CHOSEN.data()
        )
        assert element.assignment == expected


class TestRefusedAnswers:
    @pytest.mark.parametrize(
        ("answer", "rejection"),
        [
            (
                ScriptedAnswer.ANSWER_NOT_AN_ARRAY,
                AnswerMalformed(reason=MalformedAnswerReason.NOT_A_FILLED_ARRAY),
            ),
            (
                ScriptedAnswer.ELEMENT_NOT_AN_OBJECT,
                AnswerMalformed(reason=MalformedAnswerReason.ELEMENT_NOT_AN_OBJECT),
            ),
            (
                ScriptedAnswer.ANGLE_LEFT_UNANSWERED,
                MissingSlotInResponse(
                    slot_path=slot_path(ActionWithBodyAndValueSlots, "angle")
                ),
            ),
        ],
    )
    def test_an_answer_missing_the_shape_asked_for_is_refused(
        self, jug, answer: ScriptedAnswer, rejection: Rejection
    ):
        assert decoder_of(tilt_query(jug)).decode(answer=answer.data()) == rejection

    def test_an_answer_naming_a_slot_not_asked_for_is_refused(self, jug):
        query = tilt_query(jug)
        known_paths = [slot.path for slot in open_slots(query)]
        (element,) = ScriptedAnswer.UNKNOWN_SLOT_ANSWERED.data()
        (unknown_path,) = [path for path in element if path not in known_paths]
        assert decoder_of(query).decode(
            answer=ScriptedAnswer.UNKNOWN_SLOT_ANSWERED.data()
        ) == UnknownSlotInResponse(slot_path=unknown_path, known_paths=known_paths)

    @pytest.mark.parametrize(
        ("answer", "refused_attribute"),
        [
            (ScriptedAnswer.ANGLE_AS_TEXT, "angle"),
            (ScriptedAnswer.TOKEN_OUT_OF_RANGE, "source"),
        ],
    )
    def test_a_value_a_slot_does_not_accept_is_refused(
        self, jug, answer: ScriptedAnswer, refused_attribute: str
    ):
        (element,) = answer.data()
        refused_path = slot_path(ActionWithBodyAndValueSlots, refused_attribute)
        rejection = decoder_of(tilt_query(jug)).decode(answer=answer.data())
        assert type(rejection) is SlotValueRejected
        assert (rejection.slot_path, rejection.value) == (
            refused_path,
            element[refused_path],
        )


class TestVerdicts:
    def test_an_answer_may_say_the_conditions_cannot_all_hold(self, jug):
        (expected,) = ScriptedAnswer.REQUEST_UNSATISFIABLE.data()
        with pytest.raises(UnsatisfiableRequest) as raised:
            decoder_of(tilt_query(jug)).decode(
                answer=ScriptedAnswer.REQUEST_UNSATISFIABLE.data()
            )
        assert raised.value.reason == expected[RequestAnswerKey.UNSATISFIABLE]

    def test_an_answer_may_say_no_candidate_fits(self, jug):
        (expected,) = ScriptedAnswer.SOURCE_HAS_NO_FITTING_CANDIDATE.data()
        source = slot_path(ActionWithBodyAndValueSlots, "source")
        with pytest.raises(NoFittingReferent) as raised:
            decoder_of(tilt_query(jug)).decode(
                answer=ScriptedAnswer.SOURCE_HAS_NO_FITTING_CANDIDATE.data()
            )
        assert raised.value.slot_path == source
        assert (
            raised.value.reason
            == expected[source][ReferentAnswerKey.NO_FITTING_CANDIDATE]
        )

    def test_an_answer_may_name_equally_fitting_candidates(self, jug, pot):
        with pytest.raises(AmbiguousReferent) as raised:
            decoder_of(tilt_query(jug, pot)).decode(
                answer=ScriptedAnswer.SOURCE_EQUALLY_FITTING.data()
            )
        assert [
            candidate is body
            for candidate, body in zip(raised.value.candidates, [jug, pot])
        ] == [True, True]
