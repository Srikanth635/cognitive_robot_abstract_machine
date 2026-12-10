"""
The orchestrator: the one agent a resolution asks. Its model asks the sub-agents below
it in words and gives every open slot of a query a value one of them found.
"""

from __future__ import annotations

import enum
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any

from llm_reasoner.agent import (
    Agent,
    AgentAnswer,
    AnswerKey,
    CitedResult,
    Finding,
    FindingKey,
    GiveAnswer,
    ToolResultKey,
)
from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.prompt_format import (
    AcceptedType,
    AcceptKey,
    CandidateReference,
    PromptSection,
    SlotKey,
)
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.prompts import PromptBuilder
from llm_reasoner.resolver.reflection import Slot, SlotKind
from llm_reasoner.resolver.rejections import (
    MissingSlotInResponse,
    SlotValueRejected,
    UnknownSlotInResponse,
)
from llm_reasoner.resolver.slot_values import (
    OfferedSlotValue,
    SlotValueProblem,
    StatedSlotValue,
)
from llm_reasoner.subagents import StatementForm, SubAgent, TriedValues
from llm_reasoner.tools import Tool, ToolCall
from llm_reasoner.trial_policy import KeepsTrialPolicy


# %% names
class OrchestratorFile(PathEnumeration):
    """
    The files holding what the orchestrator's model is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "orchestrator_role.md"
    """
    What the orchestrator is, what it is given and how it goes about resolving.
    """

    GIVE_SLOT_VALUES = (
        Path(__file__).parent / "tool_definitions" / "give_slot_values.json"
    )
    """
    The tool the model gives the values of the open slots by.
    """


class SlotFindingKey(StrEnum):
    """
    The key a finding of the orchestrator has beyond those of every finding.
    """

    SLOT = "slot"
    """
    The path of the slot the finding fills.
    """


class OrchestratorAnswerKey(StrEnum):
    """
    The key the orchestrator's answer has in place of the findings of every answer.
    """

    PROPOSALS = "proposals"
    """
    The sets of values of the open slots, best first, each holding its findings.
    """


class OrchestratorRuleName(StrEnum):
    """
    The rules the orchestrator's model answers by beyond those of every agent.
    """

    PROPOSALS = "proposals"
    """
    How many sets of values an answer proposes, and in what order.
    """

    SLOTS = "slots"
    """
    How every open slot is accounted for.
    """

    VALUES = "values"
    """
    Where the value of a slot comes from.
    """

    CANDIDATES = "candidates"
    """
    What to do when nothing decides between several individuals.
    """

    DEFAULTS = "defaults"
    """
    When a field left to its default is given a value, and when it keeps its default.
    """

    NAMED_IN_CONDITIONS = "named_in_conditions"
    """
    What the handles of the individuals the request's conditions name are for.
    """


# %% answers
@dataclass(frozen=True, kw_only=True)
class SlotFinding(Finding):
    """
    A finding that fills one open slot of a query with a value a sub-agent found.
    """

    slot_path: str
    """
    The access path of the slot filled.
    """

    slot_value: Any
    """
    The value in the slot's own type: the individual a handle names, the kind a name
    names, or a plain value.
    """


@dataclass(frozen=True, kw_only=True)
class SlotProposal:
    """
    One set of values of the open slots an answer proposes, each value a finding.
    """

    findings: list[SlotFinding]
    """
    The findings giving the slots their values, each slot at most once.
    """

    def assignment(self) -> dict[str, Any]:
        """
        :return: The values of the slots, in their own types, by access path.
        """
        return {finding.slot_path: finding.slot_value for finding in self.findings}


@dataclass(frozen=True, kw_only=True)
class ProposingAnswer(AgentAnswer):
    """
    The orchestrator's answer: its findings grouped into the sets of values it
    proposes, best first.
    """

    proposals: list[SlotProposal]
    """
    The sets of values proposed, best first, their findings together those of
    :attr:`findings`.
    """


@dataclass(frozen=True, kw_only=True)
class SlotAnsweredTwice(Rejection):
    """
    An answer accounts for one open slot more than once.
    """

    slot_path: str
    """
    The access path of the slot.
    """


@dataclass(frozen=True, kw_only=True)
class ProposalJudgedNotToWork(Rejection):
    """
    A proposal gives the open slots values a sub-agent tried, and every trial of them
    was judged not to have done what was asked.
    """

    proposal_number: int
    """
    The position of the proposal in the answer, counted from 1.
    """

    trial_numbers: list[int]
    """
    The numbers of the trials that tried the proposal's values.
    """


@dataclass(frozen=True, kw_only=True)
class TooManyProposals(Rejection):
    """
    An answer proposes more sets of values than an answer may.
    """

    proposal_limit: int
    """
    The most sets of values an answer may propose.
    """

    proposal_count: int
    """
    How many sets of values the answer proposes.
    """


@dataclass(frozen=True, kw_only=True)
class ProposalGivenTwice(Rejection):
    """
    An answer proposes the same values of the slots as an earlier proposal of it.
    """

    proposal_number: int
    """
    The place of the repeated proposal in the answer, counted from 1.
    """


@dataclass(frozen=True, kw_only=True)
class DescriptionValuesRejected(Rejection):
    """
    The values an answer gives the fields of one nested description, with those the
    query gives, do not fit together as a sub-agent's subsystem knows.
    """

    description_path: str
    """
    The access path of the nested description.
    """

    reason: str
    """
    Why the values do not fit together.
    """


@dataclass(frozen=True, kw_only=True)
class CitedAnswer(CitedResult):
    """
    The answer of a sub-agent, as a finding of the orchestrator citing it is checked
    against: it states the values of its own findings and nothing else.
    """

    def _nodes(self) -> list[Any]:
        """
        Unlike :meth:`CitedResult._nodes`, gives only the findings of the answer and
        the values they state.
        """
        findings = self.call.outcome.content[ToolResultKey.RESULT][AnswerKey.FINDINGS]
        return [*findings, *(finding[FindingKey.VALUE] for finding in findings)]


@dataclass(frozen=True, kw_only=True)
class SubAgentStatement(OfferedSlotValue):
    """
    A value a sub-agent's finding states in the sub-agent's own form, offered for a
    slot of a type it states in that form, and read back by that sub-agent.
    """

    form: StatementForm
    """
    How the sub-agent the finding came from states values.
    """

    @property
    def stated_type(self) -> type | None:
        """
        The first type the slot declares that the sub-agent states, or ``None`` when it
        states none of them.
        """
        return next(
            (
                value_type
                for value_type in self.slot.decodable_types
                if issubclass(value_type, self.form.stated_types)
            ),
            None,
        )

    def rejection(self) -> SlotValueRejected | None:
        stated_type = self.stated_type
        problem = (
            SlotValueProblem.NOT_OF_THE_SLOTS_TYPE
            if stated_type is None
            else self.form.statement_problem(
                value_type=stated_type, statement=self.offered
            )
        )
        if problem is None:
            return None
        return SlotValueRejected(
            slot_path=self.slot.path, value=self.offered, reason=problem
        )

    def decode(self) -> Any:
        return self.form.read_statement(
            value_type=self.stated_type, statement=self.offered
        )


# %% the orchestrator
@dataclass(frozen=True, kw_only=True)
class QueryResolution:
    """
    How one query was resolved: what was asked, what the open slots were given, why,
    and the knowledge the sub-agents worked out on the way.
    """

    request: str
    """
    The query, in words.
    """

    assignments: list[dict[str, Any]]
    """
    The values of the open slots by access path, one mapping per resolved designator.
    """

    explanation: str
    """
    The orchestrator's answer in words: why the slots have these values.
    """

    carried_knowledge: list[Any]
    """
    What the sub-agents worked out while the query was resolved, each sub-agent's
    after the other's, such as the comprehensive designator of the action.
    """

    slots_left_open: list[str] = field(default_factory=list)
    """
    The access paths of the open slots the orchestrator found no value for; none when
    it resolved them all.
    """


@dataclass(kw_only=True)
class Orchestrator(KeepsTrialPolicy):
    """
    Resolves what a query leaves open by asking the sub-agents below it, its tools, so
    that every value rests on a subsystem rather than on a model's guess. A value it
    gives a slot has to be a finding of a sub-agent, of a type the slot takes, and
    for an individual one of the slot's candidates.
    """

    subagents: list[SubAgent]
    """
    The sub-agents the orchestrator's model may ask.
    """

    proposal_limit: int = 5
    """
    The most sets of values of the open slots one answer may propose.
    """

    role: str = field(init=False)
    """
    What the orchestrator is, as :attr:`OrchestratorFile.ROLE` states it.
    """

    tools: list[Tool] = field(init=False)
    """
    The sub-agents, each a tool taking a question in words.
    """

    slots: list[Slot] = field(default_factory=list, init=False)
    """
    Every slot, given and open, of the query being resolved.
    """

    resolutions: list[QueryResolution] = field(default_factory=list, init=False)
    """
    How each query resolved so far was resolved, in order.
    """

    def __post_init__(self) -> None:
        """
        Takes the orchestrator's role and tools, then starts its first conversation.
        """
        self.role = OrchestratorFile.ROLE.read_text().strip()
        self.tools = list(self.subagents)
        super().__post_init__()

    @property
    def stated_types(self) -> tuple[type, ...]:
        """
        The types whose values some sub-agent states in a form of its own, in the order
        the sub-agents are given.
        """
        return tuple(
            dict.fromkeys(
                stated_type
                for subagent in self.subagents
                for stated_type in subagent.statement_form.stated_types
            )
        )

    @classproperty
    def answer_tool(cls) -> Tool:
        """
        Unlike :attr:`Agent.answer_tool`, takes the answer as values of open slots.
        """
        return GiveAnswer(definition_file=OrchestratorFile.GIVE_SLOT_VALUES)

    def rules(self) -> list[PromptRule]:
        """
        Adds to :meth:`Agent.rules` how many sets of values an answer proposes, how
        every open slot is accounted for, where a slot's value comes from, what to do
        when nothing decides between several individuals, and when a field left to its
        default is given a value.
        """
        return [
            *super().rules(),
            PromptRule(
                name=OrchestratorRuleName.PROPOSALS,
                text=f'give under "{OrchestratorAnswerKey.PROPOSALS}" the sets of '
                f"values of the open slots, best first and at most "
                f'{self.proposal_limit}, each holding its "{AnswerKey.FINDINGS}"; '
                "give several only when the sub-agents found several that work, each "
                f'a different choice, and leave "{OrchestratorAnswerKey.PROPOSALS}" '
                "empty when you fill no slot.",
            ),
            PromptRule(
                name=OrchestratorRuleName.SLOTS,
                text="in every proposal, account for every open slot exactly once: "
                f'under its "{AnswerKey.FINDINGS}" with its "{SlotFindingKey.SLOT}" '
                f'path and its value, or under "{AnswerKey.UNKNOWN}" by its path when '
                "no sub-agent gave a value for it.",
            ),
            PromptRule(
                name=OrchestratorRuleName.VALUES,
                text="the value of a slot is the value of one finding of a sub-agent, "
                "copied exactly; never compute, combine, round or assume a value "
                "yourself, and never fall back on a slot's default.",
            ),
            PromptRule(
                name=OrchestratorRuleName.CANDIDATES,
                text="when several individuals could fill a slot and neither the "
                "request nor a finding decides between them, ask a sub-agent that "
                "tries actions which of them works, giving their handles and how "
                f"many that work you need, at most {self.proposal_limit}; propose "
                "each combination a trial did what was asked with, in the order "
                "that sub-agent ranks them, and list the slot as unknown only when "
                "no trial did; never pick or rank them yourself.",
            ),
            PromptRule(
                name=OrchestratorRuleName.DEFAULTS,
                text=f'a field under "{PromptSection.DEFAULTS}" keeps its default '
                "unless a finding of a sub-agent gives it a value: then list it under "
                f'the "{AnswerKey.FINDINGS}" of a proposal with its '
                f'"{SlotFindingKey.SLOT}" path, at most once in each, and never under '
                f'"{AnswerKey.UNKNOWN}"; a field under '
                f'"{PromptSection.FIXED}" always keeps its default.',
            ),
            PromptRule(
                name=OrchestratorRuleName.NAMED_IN_CONDITIONS,
                text=f'the handles under "{PromptSection.NAMED_IN_CONDITIONS}" name '
                "the individuals the conditions of the request speak of; name those "
                "individuals by these handles in what you ask a sub-agent.",
            ),
        ]

    # %% resolving
    def slot_assignments(
        self,
        *,
        request: str,
        slots: list[Slot],
        task: Task | None = None,
        individuals_named_in_conditions: Sequence[Any] = (),
    ) -> list[dict[str, Any]]:
        """
        :param request: The query, in words.
        :param slots: Every reflected slot of the query, given and open.
        :param task: What the action of the query serves, when the caller says so.
        :param individuals_named_in_conditions: What the query's conditions compare
            with; those a sub-agent answers about are told to the model by handle.
        :return: The values of the open slots by access path, one mapping per resolved
            designator, best first, the :meth:`resolve` kept in :attr:`resolutions`.
        :raises OpenSlotsUnresolved: When the sub-agents give no value for a slot.
        """
        resolution = self.resolve(
            request=request,
            slots=slots,
            task=task,
            individuals_named_in_conditions=individuals_named_in_conditions,
        )
        if resolution.slots_left_open:
            raise OpenSlotsUnresolved(
                slot_paths=resolution.slots_left_open,
                explanation=resolution.explanation,
                subagent_names=[subagent.name for subagent in self.subagents],
            )
        self.resolutions.append(resolution)
        return resolution.assignments

    def resolve(
        self,
        *,
        request: str,
        slots: list[Slot],
        task: Task | None = None,
        individuals_named_in_conditions: Sequence[Any] = (),
    ) -> QueryResolution:
        """
        :param request: The query, in words.
        :param slots: Every reflected slot of the query, given and open.
        :param task: What the action of the query serves, when the caller says so.
        :param individuals_named_in_conditions: What the query's conditions compare
            with; those a sub-agent answers about are told to the model by handle.
        :return: How the sub-agents resolved the query, with the slots they found no
            value for, if any.
        """
        self.slots = slots
        request_fixes = self._handles_held(
            individuals=[
                *(slot.bound_value for slot in slots if slot.is_given),
                *individuals_named_in_conditions,
            ]
        )
        for subagent in self.subagents:
            subagent.handles_request_fixes = request_fixes
            subagent.trials_worth_of_request = (
                None if task is None else task.trials_worth
            )
        for agent in (self, *self.subagents):
            agent.start_conversation()
        answer = self.ask(
            question=self.resolution_question(
                request=request,
                task=task,
                individuals_named_in_conditions=individuals_named_in_conditions,
            ).render()
        )
        return QueryResolution(
            request=request,
            assignments=[proposal.assignment() for proposal in answer.proposals],
            explanation=answer.answer,
            carried_knowledge=[
                carried
                for subagent in self.subagents
                for carried in subagent.carried_knowledge()
            ],
            slots_left_open=list(answer.unknown),
        )

    def resolution_question(
        self,
        *,
        request: str,
        task: Task | None = None,
        individuals_named_in_conditions: Sequence[Any] = (),
    ) -> Prompt:
        """
        :param request: The query, in words.
        :param task: What the action of the query serves, when the caller says so.
        :param individuals_named_in_conditions: What the query's conditions compare
            with.
        :return: What the model is asked for the query being resolved: the request,
            the task, its open slots, the slots it gives, the fields it leaves to their
            defaults and the handles of the individuals its conditions name, all but
            the first two as data, each block but the request and the open slots only
            when it holds something.
        """
        blocks = [
            PromptBlock(section=PromptSection.REQUEST, body=request),
            *([] if task is None else [task.block()]),
            PromptBlock(
                section=PromptSection.SLOTS,
                body=json.dumps(
                    [self._slot_entry(slot=slot) for slot in self._open_slots()]
                ),
            ),
        ]
        for section, entries in (
            (
                PromptSection.GIVEN,
                [self._given_entry(slot=slot) for slot in self.slots if slot.is_given],
            ),
            (
                PromptSection.DEFAULTS,
                [
                    self._default_entry(slot=slot)
                    for slot in self.slots
                    if slot.kind is SlotKind.DEFAULTED
                ],
            ),
            (
                PromptSection.FIXED,
                [
                    self._default_entry(slot=slot)
                    for slot in self.slots
                    if slot.kind in (SlotKind.UNSTATABLE, SlotKind.INHERITED)
                ],
            ),
            (
                PromptSection.NAMED_IN_CONDITIONS,
                self._handles_held(individuals=individuals_named_in_conditions),
            ),
        ):
            if entries:
                blocks.append(PromptBlock(section=section, body=json.dumps(entries)))
        return Prompt(blocks=blocks)

    def _handles_held(self, *, individuals: Sequence[Any]) -> list[str]:
        """
        :return: The handle of each of the individuals a sub-agent answers about, as
            the first sub-agent holding it names it; the others are left out.
        """
        handles: list[str] = []
        for individual in individuals:
            holding = [
                subagent
                for subagent in self.subagents
                if subagent.answers_about(individual=individual)
            ]
            if holding:
                handles.append(holding[0].handles.handle_of(individual=individual))
        return handles

    def _open_slots(self) -> list[Slot]:
        """
        :return: The slots the query being resolved leaves open.
        """
        return [slot for slot in self.slots if slot.is_open]

    def _answerable_slots(self) -> list[Slot]:
        """
        :return: The slots a finding may give a value: the open slots of the query
            being resolved and the fields it leaves to defaults that may be replaced.
        """
        return [
            slot
            for slot in self.slots
            if slot.is_open or slot.kind is SlotKind.DEFAULTED
        ]

    # %% what the model is told of the slots
    def _slot_entry(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: An open slot.
        :return: The slot as data: its path, type and meaning, the nested description
            it is filled through, what it accepts and its default; never its
            candidates.
        """
        entry: dict[str, Any] = {SlotKey.PATH: slot.path, SlotKey.TYPE: slot.type_name}
        if slot.docstring:
            entry[SlotKey.MEANING] = slot.docstring
        if slot.group is not None:
            entry[SlotKey.WITHIN] = PromptBuilder.group_entry(slot=slot)
        entry[SlotKey.ACCEPTS] = self._accepted_answers(slot=slot)
        if not slot.selects_a_candidate and slot.declared_default is not None:
            entry[SlotKey.DEFAULT] = PromptBuilder.answer_form(
                value=slot.declared_default.value
            )
        return entry

    def _accepted_answers(self, *, slot: Slot) -> list[dict[str, Any]]:
        """
        :param slot: An open slot.
        :return: What the slot may be given: the handle of an individual, the name of
            one of its kinds, or one entry per type a value may take, an object in the
            form a sub-agent states it for a stated value.
        """
        if slot.kind is SlotKind.REFERENT:
            return [
                {
                    AcceptKey.TYPE: AcceptedType.STRING,
                    AcceptKey.HOLDS: CandidateReference.HANDLE,
                }
            ]
        if slot.kind is SlotKind.SORTAL:
            return [{AcceptKey.ENUM: [kind.__name__ for kind in slot.candidates]}]
        if self._takes_a_statement(slot=slot):
            return [
                {
                    AcceptKey.TYPE: AcceptedType.OBJECT,
                    AcceptKey.FORM: value_type.__name__,
                }
                for value_type in slot.decodable_types
            ]
        return [
            PromptBuilder.accepted_values(value_type=value_type)
            for value_type in slot.decodable_types
        ]

    def _takes_a_statement(self, *, slot: Slot) -> bool:
        """
        :param slot: A slot a finding may give a value, open or left to its default.
        :return: Whether the slot takes a value some sub-agent states in a form of its
            own; a slot choosing among candidates takes the handle of one instead,
            whatever its type.
        """
        return not slot.selects_a_candidate and any(
            issubclass(value_type, self.stated_types)
            for value_type in slot.decodable_types
            if isinstance(value_type, type)
        )

    def _default_entry(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: A field the query leaves to its default.
        :return: The field as data: its path, type and meaning, and its default.
        """
        entry: dict[str, Any] = {SlotKey.PATH: slot.path, SlotKey.TYPE: slot.type_name}
        if slot.docstring:
            entry[SlotKey.MEANING] = slot.docstring
        entry[SlotKey.DEFAULT] = PromptBuilder.answer_form(
            value=slot.declared_default.value
        )
        return entry

    def _given_entry(self, *, slot: Slot) -> dict[str, Any]:
        """
        :param slot: A slot the query gives.
        :return: The slot's path with its value as data: a plain value as it is, a kind
            by its name, an individual by the handle of the sub-agent holding it, any
            other value as the first sub-agent stating it states it, and otherwise by
            its kind alone.
        """
        value = slot.bound_value
        if value is None or isinstance(value, (enum.Enum, bool, int, float, str)):
            return {
                SlotKey.PATH: slot.path,
                SlotKey.VALUE: PromptBuilder.answer_form(value=value),
            }
        if isinstance(value, type):
            return {SlotKey.PATH: slot.path, SlotKey.VALUE: value.__name__}
        holding = [
            subagent
            for subagent in self.subagents
            if subagent.answers_about(individual=value)
        ]
        if holding:
            return {
                SlotKey.PATH: slot.path,
                SlotKey.VALUE: holding[0].handles.handle_of(individual=value),
            }
        statements = [
            statement
            for subagent in self.subagents
            if (statement := subagent.statement_form.state_value(value=value))
            is not None
        ]
        if not statements:
            return {SlotKey.PATH: slot.path, SlotKey.TYPE: type(value).__name__}
        return {SlotKey.PATH: slot.path, SlotKey.VALUE: statements[0]}

    # %% judging an answer
    def _judged(self, *, stated: Mapping[str, Any]) -> ProposingAnswer | Rejection:
        """
        Unlike :meth:`Agent._judged`, reads the findings from the proposals, and refuses
        more proposals than :attr:`proposal_limit`, a proposal that does not account for
        every open slot exactly once, one repeating an earlier proposal, and one whose
        values of a nested description do not fit together.
        """
        self._take_in_added_candidates()
        stated_proposals = [
            proposal[AnswerKey.FINDINGS]
            for proposal in stated[OrchestratorAnswerKey.PROPOSALS]
        ]
        if len(stated_proposals) > self.proposal_limit:
            return TooManyProposals(
                proposal_limit=self.proposal_limit,
                proposal_count=len(stated_proposals),
            )
        for stated_findings in stated_proposals or [[]]:
            rejection = self._slot_coverage_rejection(
                stated_findings=stated_findings, unknown=stated[AnswerKey.UNKNOWN]
            )
            if rejection is not None:
                return rejection
        judged = super()._judged(
            stated={
                AnswerKey.ANSWER: stated[AnswerKey.ANSWER],
                AnswerKey.FINDINGS: [
                    finding
                    for stated_findings in stated_proposals
                    for finding in stated_findings
                ],
                AnswerKey.UNKNOWN: stated[AnswerKey.UNKNOWN],
            }
        )
        if isinstance(judged, Rejection):
            return judged
        traced = iter(judged.findings)
        proposals = [
            SlotProposal(findings=[next(traced) for _ in stated_findings])
            for stated_findings in stated_proposals
        ]
        rejection = self._proposal_rejection(proposals=proposals)
        if rejection is not None:
            return rejection
        for number, proposal in enumerate(proposals, start=1):
            trials = self._trials_of_proposed_values(assignment=proposal.assignment())
            if trials and not any(tried.did_what_was_asked for tried in trials):
                return ProposalJudgedNotToWork(
                    proposal_number=number,
                    trial_numbers=[tried.trial_number for tried in trials],
                )
        return ProposingAnswer(
            answer=judged.answer,
            findings=judged.findings,
            unknown=judged.unknown,
            proposals=proposals,
        )

    def _trials_of_proposed_values(
        self, *, assignment: Mapping[str, Any]
    ) -> list[TriedValues]:
        """
        :param assignment: The values a proposal gives slots, by access path.
        :return: What the sub-agents tried that states a value for at least one of
            those slots and, for every one of them it states, the proposal's value.
        """
        matching: list[TriedValues] = []
        for subagent in self.subagents:
            for tried in subagent.tried_values():
                compared = [
                    (
                        assignment[slot.path],
                        tried.values_by_attribute[slot.attribute_name],
                    )
                    for slot in self.slots
                    if slot.path in assignment
                    and issubclass(tried.described_type, slot.owner)
                    and slot.attribute_name in tried.values_by_attribute
                ]
                if compared and all(
                    proposed is tried_value
                    or (
                        isinstance(tried_value, (enum.Enum, bool, int, float, str))
                        and proposed == tried_value
                    )
                    for proposed, tried_value in compared
                ):
                    matching.append(tried)
        return matching

    def _take_in_added_candidates(self) -> None:
        """
        Adds to the candidates of every slot choosing an individual the individuals the
        sub-agents came to hold beside them since the query was read, each once.
        """
        for slot in self.slots:
            if slot.kind is not SlotKind.REFERENT:
                continue
            for subagent in self.subagents:
                slot.candidates.extend(
                    added
                    for added in subagent.candidates_added(candidates=slot.candidates)
                    if not any(added is candidate for candidate in slot.candidates)
                )

    def _proposal_rejection(self, *, proposals: list[SlotProposal]) -> Rejection | None:
        """
        :param proposals: The proposals of an answer, best first, their findings holding.
        :return: Why the first proposal repeating an earlier one, or whose values of a
            nested description do not fit together, is refused; ``None`` when none is.
        """
        for number, proposal in enumerate(proposals, start=1):
            if proposal.assignment() in [
                earlier.assignment() for earlier in proposals[: number - 1]
            ]:
                return ProposalGivenTwice(proposal_number=number)
            description_rejection = self._description_rejection(
                found=proposal.assignment()
            )
            if description_rejection is not None:
                return description_rejection
        return None

    def _description_rejection(
        self, *, found: dict[str, Any]
    ) -> DescriptionValuesRejected | None:
        """
        :param found: The values of one proposal, by access path, its findings holding.
        :return: Why the values of the first nested description that some sub-agent
            finds wrong do not fit together, taken with the values the query gives;
            ``None`` when no sub-agent finds any wrong.
        """
        groups = {
            slot.group.path: slot.group for slot in self.slots if slot.group is not None
        }
        for group in groups.values():
            field_values = {
                slot.attribute_name: found[slot.path]
                if slot.path in found
                else slot.bound_value
                for slot in self.slots
                if slot.group is not None
                and slot.group.path == group.path
                and (slot.path in found or slot.is_given)
            }
            for subagent in self.subagents:
                problem = subagent.description_check.description_problem(
                    described_type=group.described_type, field_values=field_values
                )
                if problem is not None:
                    return DescriptionValuesRejected(
                        description_path=group.path, reason=problem
                    )
        return None

    def _slot_coverage_rejection(
        self, *, stated_findings: list[Mapping[str, Any]], unknown: list[str]
    ) -> Rejection | None:
        """
        :param stated_findings: The findings of one proposal as the model gave them.
        :param unknown: The paths the answer lists as unknown.
        :return: Why the proposal and the unknown paths together do not account for
            every open slot exactly once, or give a field left to its default a value
            more than once or list it as unknown; ``None`` when they do neither.
        """
        open_paths = [slot.path for slot in self._open_slots()]
        found_paths = [finding[SlotFindingKey.SLOT] for finding in stated_findings]
        answerable_paths = [slot.path for slot in self._answerable_slots()]
        for path in unknown:
            if path not in open_paths:
                return UnknownSlotInResponse(slot_path=path, known_paths=open_paths)
        for path in found_paths:
            if path not in answerable_paths:
                return UnknownSlotInResponse(
                    slot_path=path, known_paths=answerable_paths
                )
        accounted_for = Counter([*found_paths, *unknown])
        for path, times in accounted_for.items():
            if times > 1:
                return SlotAnsweredTwice(slot_path=path)
        for path in open_paths:
            if path not in accounted_for:
                return MissingSlotInResponse(slot_path=path)
        return None

    def _cited_result(self, *, call: ToolCall) -> CitedResult:
        """
        Unlike :meth:`Agent._cited_result`, reads the call as a sub-agent's answer.
        """
        return CitedAnswer(call=call)

    def _finding_rejection(
        self, *, finding: Mapping[str, Any], numbered: dict[int, ToolCall]
    ) -> Rejection | None:
        """
        Beyond :meth:`Agent._finding_rejection`, refuses a value its slot does not
        accept.
        """
        rejection = super()._finding_rejection(finding=finding, numbered=numbered)
        if rejection is not None:
            return rejection
        return self._stated_slot_value(
            finding=finding, call=numbered[finding[FindingKey.CALL]]
        ).rejection()

    def _traced_finding(
        self, *, finding: Mapping[str, Any], call: ToolCall
    ) -> SlotFinding:
        """
        Unlike :meth:`Agent._traced_finding`, gives the finding with the slot it fills
        and the value in the slot's own type.
        """
        traced = super()._traced_finding(finding=finding, call=call)
        return SlotFinding(
            statement=traced.statement,
            value=traced.value,
            call=traced.call,
            grade=traced.grade,
            slot_path=finding[SlotFindingKey.SLOT],
            slot_value=self._stated_slot_value(finding=finding, call=call).decode(),
        )

    def _stated_slot_value(
        self, *, finding: Mapping[str, Any], call: ToolCall
    ) -> OfferedSlotValue:
        """
        :param finding: One finding as the model stated it, naming an open slot or a
            field left to a default that may be replaced.
        :param call: The call of a sub-agent the finding cites.
        :return: The value the finding offers its slot, named as that sub-agent names
            individuals, or in that sub-agent's form for a stated value.
        """
        slot = {slot.path: slot for slot in self._answerable_slots()}[
            finding[SlotFindingKey.SLOT]
        ]
        subagent = {subagent.definition.name: subagent for subagent in self.subagents}[
            call.request.tool_name
        ]
        if self._takes_a_statement(slot=slot):
            return SubAgentStatement(
                slot=slot,
                offered=finding[FindingKey.VALUE],
                form=subagent.statement_form,
            )
        return StatedSlotValue(
            slot=slot, offered=finding[FindingKey.VALUE], handles=subagent.handles
        )
