"""
The prompts a model resolves a query from: the system prompt stating its role, what each
section of a request means and the rules it answers by, and the request itself, made of
tagged sections whose data is JSON.
"""

from __future__ import annotations

import enum
import inspect
import json
from dataclasses import dataclass, field
from enum import StrEnum

from krrood.entity_query_language.backends import QueryBackend
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from typing_extensions import Any

from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.prompt_format import (
    AcceptedType,
    AcceptKey,
    BlockAttribute,
    CandidateKey,
    PromptSection,
    RuleName,
    SchemaKey,
    SchemaType,
    SlotKey,
)
from llm_reasoner.resolver.referents import IntegerTokens
from llm_reasoner.resolver.reflection import Slot, SlotKind
from llm_reasoner.resolver.rejections import Rejection


# %% answer keys
class RequestAnswerKey(StrEnum):
    """
    The keys of an answer that speak for the request rather than fill a slot.
    """

    UNSATISFIABLE = "unsatisfiable"
    """
    Says that the request's conditions cannot all hold together, and why.
    """

    WHY = "why"
    """
    Says, in one sentence, why an element's values were chosen.
    """


# %% type descriptions
class SourceDetail(enum.Enum):
    """
    How much of the queried type's definition is put in the prompt.
    """

    NONE = enum.auto()
    """
    Nothing: the slots section alone describes what is to be produced.
    """

    SIGNATURE = enum.auto()
    """
    The docstring of every class contributing a slot, which says what each class is.
    """

    FULL = enum.auto()
    """
    The source of every class contributing a slot, which shows what the class does with
    each value where a field's docstring leaves that unsaid.
    """


# %% prompt assembly
@dataclass(kw_only=True)
class PromptBuilder:
    """
    Assembles the prompts of a resolution: the request and the slots from the query
    alone, and the caller's task in a section of its own.
    """

    referent_naming: IntegerTokens = field(default_factory=IntegerTokens)
    """
    How the candidates of slots are named and described.
    """

    source_detail: SourceDetail = SourceDetail.SIGNATURE
    """
    How much of the queried type's definition to include.
    """

    role: str = "Fill the open slots of a partially specified object."
    """
    What the model is asked to do.
    """

    json_indent: int = 2
    """
    The indentation of the JSON data a prompt holds.
    """

    rejected_answer_length: int = 2000
    """
    The most characters of a refused answer a repair repeats.
    """

    # %% the system prompt
    def system_prompt(self) -> Prompt:
        """
        :return: The system prompt: the model's role, what each section of a request
            means, and the rules it answers by.
        """
        return Prompt(
            blocks=[
                PromptBlock(section=PromptSection.ROLE, body=self.role),
                PromptBlock(
                    section=PromptSection.INPUTS,
                    body="\n".join(
                        f"- <{section}>: {meaning}"
                        for section, meaning in self.input_meanings().items()
                    ),
                ),
                PromptBlock(
                    section=PromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    @staticmethod
    def input_meanings() -> dict[PromptSection, str]:
        """
        :return: What each section of a request means, in the order a request may hold
            them.
        """
        return {
            PromptSection.REQUEST: "the query in English: what to generate, what "
            "it is given and the conditions it must meet.",
            PromptSection.TASK: "what the caller is trying to achieve: intent to "
            "serve, not fact about the world.",
            PromptSection.SOURCE: "the definition of a type holding slots, showing "
            "what it does with each value.",
            PromptSection.DESCRIPTION: "the docstring of a type holding slots.",
            PromptSection.SLOTS: "one entry per open slot: its path, type, meaning, "
            "what it accepts, its default and its candidates.",
            PromptSection.GIVEN: "the values the query fixes.",
            PromptSection.OUTPUT: "the JSON schema the answer follows.",
            PromptSection.REJECTED_ANSWER: "an earlier answer that was refused.",
            PromptSection.REJECTION: "why that answer was refused.",
        }

    def rules(self) -> list[PromptRule]:
        """
        :return: Every rule the model answers by, in the order the system prompt
            states them.
        """
        return [
            PromptRule(
                name=RuleName.ANSWER_FORMAT,
                text=f"reply with one JSON array following <{PromptSection.OUTPUT}>; "
                "no prose, no markdown fences, no trailing commas.",
            ),
            PromptRule(
                name=RuleName.ELEMENT_KEYS,
                text=f'each element holds every "{SlotKey.PATH}" of '
                f'<{PromptSection.SLOTS}> and "{RequestAnswerKey.WHY}", and no other '
                "key.",
            ),
            PromptRule(
                name=RuleName.VALUE_SLOT,
                text=f'answer a slot without "{SlotKey.CANDIDATES}" with one value its '
                f'"{SlotKey.ACCEPTS}" lists: an enum member by its name, a '
                f"{AcceptedType.NUMBER}, {AcceptedType.STRING} or "
                f"{AcceptedType.BOOLEAN} as JSON, and {AcceptedType.NULL} only where "
                "listed; never a JSON object. When several values fit equally, give "
                f'one and say so in "{RequestAnswerKey.WHY}".',
            ),
            PromptRule(
                name=RuleName.DEFAULT,
                text=f'a slot\'s "{SlotKey.DEFAULT}" is the value its class uses when '
                "none is given.",
            ),
            PromptRule(
                name=RuleName.UNION,
                text=f'a slot whose "{SlotKey.ACCEPTS}" lists several types takes a '
                "value of any one of them; choose the one that fits the situation.",
            ),
            PromptRule(
                name=RuleName.KIND_SLOT,
                text=f'a slot whose "{SlotKey.TYPE}" is a kind takes the '
                f'"{CandidateKey.TOKEN}" of one of its "{CandidateKey.LISTED}" kinds, '
                f"as a JSON {AcceptedType.NUMBER}.",
            ),
            self.referent_naming.answer_rule,
            self.referent_naming.no_fitting_candidate_rule,
            self.referent_naming.equally_fitting_rule,
            PromptRule(
                name=RuleName.UNSATISFIABLE,
                text=f"when the conditions of <{PromptSection.REQUEST}> cannot all "
                "hold together, answer "
                f'[{{"{RequestAnswerKey.UNSATISFIABLE}": "<why they cannot all '
                'hold>"}] instead of breaking one.',
            ),
            PromptRule(
                name=RuleName.CONDITIONS,
                text=f"respect every condition of <{PromptSection.REQUEST}>; a "
                "condition forcing a slot's value decides it.",
            ),
            PromptRule(
                name=RuleName.GIVEN,
                text=f"the values in <{PromptSection.GIVEN}> are fixed; let them "
                "inform your choices and never restate them.",
            ),
            PromptRule(
                name=RuleName.CANDIDATES,
                text="give the elements best first, each a good answer on its own; "
                "never vary a slot only to make the elements differ, and when fewer "
                "good answers exist than asked for, give only those.",
            ),
            PromptRule(
                name=RuleName.WHY,
                text=f'"{RequestAnswerKey.WHY}" holds one sentence on why you chose '
                "what the request left open.",
            ),
            PromptRule(
                name=RuleName.REPAIR,
                text=f"when <{PromptSection.REJECTED_ANSWER}> and "
                f"<{PromptSection.REJECTION}> follow the request, answer again with "
                "what the rejection names corrected.",
            ),
        ]

    # %% the request
    def request_prompt(
        self,
        *,
        expression: Match,
        slots: list[Slot],
        number_of_candidates: int,
        task: Task | None = None,
        backend: QueryBackend | None = None,
    ) -> Prompt:
        """
        :param expression: The match being resolved.
        :param slots: Every reflected slot, bound and open.
        :param number_of_candidates: How many alternatives to request at most.
        :param task: What the caller is trying to achieve, when it says so.
        :param backend: Decides the verb the request is stated with.
        :return: The prompt asking for the open slots.
        """
        open_slots = [slot for slot in slots if slot.is_open]
        bound_slots = [slot for slot in slots if not slot.is_open]
        blocks = [
            *self._type_blocks(queried_type=expression._type_, slots=slots),
            PromptBlock(
                section=PromptSection.REQUEST,
                body=verbalize_expression(expression, backend=backend),
            ),
        ]
        if task is not None:
            blocks.append(task.block())
        blocks.append(
            PromptBlock(
                section=PromptSection.SLOTS,
                body=self.json_text(
                    data=[self.slot_entry(slot=slot) for slot in open_slots]
                ),
            )
        )
        if bound_slots:
            blocks.append(
                PromptBlock(
                    section=PromptSection.GIVEN,
                    body=self.json_text(
                        data=[self.given_entry(slot=slot) for slot in bound_slots]
                    ),
                )
            )
        blocks.append(
            PromptBlock(
                section=PromptSection.OUTPUT,
                body=self.json_text(
                    data=self.output_schema(
                        open_slots=open_slots,
                        number_of_candidates=number_of_candidates,
                    )
                ),
            )
        )
        return Prompt(blocks=blocks)

    def repair_prompt(
        self, *, prompt: Prompt, answer: Any, rejection: Rejection
    ) -> Prompt:
        """
        :param prompt: The prompt the refused answer was given to.
        :param answer: The refused answer.
        :param rejection: Why it was refused.
        :return: The prompt followed by the refused answer and, as data, why it was
            refused.
        """
        return prompt.followed_by(
            blocks=[
                PromptBlock(
                    section=PromptSection.REJECTED_ANSWER,
                    body=self.json_text(data=answer)[: self.rejected_answer_length],
                ),
                PromptBlock(
                    section=PromptSection.REJECTION,
                    body=self.json_text(data=rejection.details()),
                    attributes={BlockAttribute.KIND: type(rejection).__name__},
                ),
            ]
        )

    # %% the types
    def _type_blocks(
        self, *, queried_type: type, slots: list[Slot]
    ) -> list[PromptBlock]:
        """
        :param queried_type: The type being constructed.
        :param slots: Every reflected slot.
        :return: One section per type the model fills fields on, as much of each as
            :attr:`source_detail` asks for; the queried type first.
        """
        described_types = self._slot_owning_types(
            queried_type=queried_type, slots=slots
        )
        if self.source_detail is SourceDetail.NONE:
            return []
        if self.source_detail is SourceDetail.SIGNATURE:
            return [
                PromptBlock(
                    section=PromptSection.DESCRIPTION,
                    body=inspect.getdoc(described).strip(),
                    attributes={BlockAttribute.TYPE: described.__name__},
                )
                for described in described_types
                if inspect.getdoc(described)
            ]
        return [
            PromptBlock(
                section=PromptSection.SOURCE,
                body=f"```python\n{inspect.getsource(described).rstrip()}\n```",
                attributes={BlockAttribute.TYPE: described.__name__},
            )
            for described in self._types_with_their_family(types=described_types)
        ]

    @staticmethod
    def _slot_owning_types(*, queried_type: type, slots: list[Slot]) -> list[type]:
        """
        :param queried_type: The type being constructed.
        :param slots: Every reflected slot.
        :return: The queried type followed by every other class a slot is matched on,
            without repetition, in the order their slots appear.
        """
        owning_types = [queried_type]
        for slot in slots:
            if slot.owner not in owning_types:
                owning_types.append(slot.owner)
        return owning_types

    @staticmethod
    def _types_with_their_family(*, types: list[type]) -> list[type]:
        """
        :param types: The types the model fills fields on.
        :return: Each type followed by the classes it specialises that its own module
            declares, without repetition: a class declared beside a type may define what
            the type does with its values.
        """
        family: list[type] = []
        for described in types:
            for member in described.__mro__:
                if member.__module__ == described.__module__ and member not in family:
                    family.append(member)
        return family

    # %% the slots
    def slot_entry(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: An open slot.
        :return: The slot as data: its path, type, meaning, the nested description it
            is filled through, what it accepts, and its default or its candidates.
        """
        entry: dict[str, Any] = {SlotKey.PATH: slot.path, SlotKey.TYPE: slot.type_name}
        if slot.docstring:
            entry[SlotKey.MEANING] = slot.docstring
        if slot.group is not None:
            entry[SlotKey.WITHIN] = self._group_entry(slot=slot)
        entry[SlotKey.ACCEPTS] = self.accepted_answers(slot=slot)
        if slot.selects_a_candidate:
            entry[SlotKey.CANDIDATES] = self.referent_naming.listed_candidates(
                slot=slot
            )
        elif slot.declared_default is not None:
            entry[SlotKey.DEFAULT] = self.answer_form(value=slot.declared_default.value)
        return entry

    @staticmethod
    def _group_entry(*, slot: Slot) -> dict[str, Any]:
        """
        :param slot: A slot sitting inside a nested description.
        :return: The nested description it is filled through: its path, type and
            meaning.
        """
        group: dict[str, Any] = {
            SlotKey.PATH: slot.group.path,
            SlotKey.TYPE: slot.group.described_type.__name__,
        }
        if slot.group.docstring:
            group[SlotKey.MEANING] = slot.group.docstring
        return group

    def accepted_answers(self, *, slot: Slot) -> list[dict[str, Any]]:
        """
        :param slot: An open slot.
        :return: What the slot may be answered with: a candidate's token, or one entry
            per type a generated value may take; and nothing where the slot may be left
            empty.
        """
        emptiness = [{AcceptKey.TYPE: AcceptedType.NULL}] if slot.may_be_empty else []
        if slot.kind is SlotKind.SORTAL:
            return [self.referent_naming.accepted]
        if slot.selects_a_candidate:
            return [self.referent_naming.accepted, *emptiness]
        return [
            self._accepted_values(value_type=value_type)
            for value_type in slot.decodable_types
        ] + emptiness

    @staticmethod
    def _accepted_values(*, value_type: type) -> dict[str, Any]:
        """
        :param value_type: One type a generated value may take.
        :return: What a value of that type is answered with.
        """
        if issubclass(value_type, enum.Enum):
            return {AcceptKey.ENUM: [member.name for member in value_type]}
        if value_type is bool:
            return {AcceptKey.TYPE: AcceptedType.BOOLEAN}
        if value_type in (int, float):
            return {AcceptKey.TYPE: AcceptedType.NUMBER}
        return {AcceptKey.TYPE: AcceptedType.STRING}

    def given_entry(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: A slot the query fixes.
        :return: The slot's path and value as data: a plain value as an answer writes
            it, anything else described line by line.
        """
        value = slot.bound_value
        if value is None or isinstance(value, (enum.Enum, bool, int, float, str)):
            return {
                SlotKey.PATH: slot.path,
                SlotKey.VALUE: self.answer_form(value=value),
            }
        description = self.referent_naming.renderer.render(candidate=value)
        return {SlotKey.PATH: slot.path, SlotKey.VALUE: description.splitlines()}

    @staticmethod
    def answer_form(*, value: Any) -> Any:
        """
        :param value: A value a slot may take, such as its default.
        :return: The value as an answer gives it: an enum member by its name, a value
            JSON cannot hold by its representation, any other value as it is.
        """
        named = value.name if isinstance(value, enum.Enum) else value
        return json.loads(json.dumps(named, default=repr))

    # %% the output
    @staticmethod
    def output_schema(
        *, open_slots: list[Slot], number_of_candidates: int
    ) -> dict[str, Any]:
        """
        :param open_slots: The slots the model answers for.
        :param number_of_candidates: How many alternatives to request at most.
        :return: The JSON schema of the answer: an array of at most that many objects,
            each holding every slot path and the explanation.
        """
        return {
            SchemaKey.TYPE: SchemaType.ARRAY,
            SchemaKey.MIN_ITEMS: 1,
            SchemaKey.MAX_ITEMS: number_of_candidates,
            SchemaKey.ITEMS: {
                SchemaKey.TYPE: SchemaType.OBJECT,
                SchemaKey.PROPERTIES: {
                    **{slot.path: {} for slot in open_slots},
                    RequestAnswerKey.WHY: {SchemaKey.TYPE: SchemaType.STRING},
                },
                SchemaKey.REQUIRED: [
                    *(slot.path for slot in open_slots),
                    RequestAnswerKey.WHY,
                ],
                SchemaKey.ADDITIONAL_PROPERTIES: False,
            },
        }

    def json_text(self, *, data: Any) -> str:
        """
        :param data: Data a prompt holds.
        :return: The data as the JSON text of a section.
        """
        return json.dumps(data, indent=self.json_indent)
