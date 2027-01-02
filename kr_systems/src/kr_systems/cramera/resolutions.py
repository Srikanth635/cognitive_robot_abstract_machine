"""
Turns the values of the language model backend into CRAMERA's "Plan resolution": for
each action, what was left open, what was decided, and what that rests on.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import groupby

from cramera_protocol.resolutions import (
    BackendDescription,
    KnowledgeSource,
    PlanLine,
    PlanResolution,
    PlanResolutions,
    ResolvedPart,
    SceneHighlight,
)
from typing_extensions import TYPE_CHECKING, Self

from kr_systems.cram_interface.grasps import GraspCandidate
from kr_systems.cram_interface.statecharts import (
    Executor,
    StatechartExecutor,
    TickingExecutorExtension,
)
from kr_systems.cram_interface.things import IsGraspable
from kr_systems.language_model_backend import BackendMemory, Basis, ResolvedValue

if TYPE_CHECKING:
    from cramera_bridge.live.publisher import LivePublisher

# %% who answered


class Answerer(StrEnum):
    """
    Who decided a value, as the viewer names it.
    """

    LANGUAGE_MODEL = "our systems, with a language model"
    """
    A hypothesis.
    """

    KNOWLEDGE_SYSTEMS = "our systems, from what they know"
    """
    No language model had a part in it.
    """

    DIGITAL_TWIN = "digital twin"
    """
    Seen or measured.
    """

    CRAM = "CRAM's own choice"
    """
    Our systems had no reason to change it.
    """

    @classmethod
    def from_basis(cls, *, basis: Basis) -> Self:
        """
        :return: Who answers with a value that rests on this.
        """
        match basis:
            case Basis.GIVEN | Basis.MEASURED:
                return cls.DIGITAL_TWIN
            case Basis.KNOWN | Basis.PRECAUTION:
                return cls.KNOWLEDGE_SYSTEMS
            case Basis.PASSED_ON | Basis.DEFAULT:
                return cls.CRAM
            case _:
                return cls.LANGUAGE_MODEL

    @property
    def description(self) -> BackendDescription:
        """
        The answerer in the words of the viewer, which has no kind of its own for what a
        language model said.
        """
        is_seen = self is Answerer.DIGITAL_TWIN
        source = KnowledgeSource.WORKING_MEMORY if is_seen else KnowledgeSource.RULES
        return BackendDescription(name=self.value, source=source)


# %% one action


@dataclass(kw_only=True)
class OfferedAction:
    """
    One action that the backend offered, with the values that say how it is done.
    """

    values: list[ResolvedValue]
    """
    All of its values.
    """

    number: int
    """
    Which of the offered actions it is, from 1.
    """

    offered_at: float
    """
    When it was offered, in seconds since 1970.
    """

    @property
    def decided(self) -> list[ResolvedValue]:
        """
        The values that were open and that somebody decided or was asked about, without
        what CRAM fills in by itself.
        """
        return [
            each
            for each in self.values
            if each.basis is not Basis.GIVEN
            and (each.decision is not None or each.basis is not Basis.MEASURED)
        ]

    @property
    def things(self) -> list[IsGraspable]:
        """
        What is taken or put down.
        """
        values = [each.value for each in self.values]
        held = [each.graspable for each in values if isinstance(each, GraspCandidate)]
        return held + [each for each in values if isinstance(each, IsGraspable)]

    def decides_the_same(self, *, earlier: OfferedAction) -> bool:
        """
        :return: Whether it only repeats another action, as when one is tried again.
        """
        mine, others = (
            {value.field_name: each._words(value=value) for value in each.values}
            for each in (self, earlier)
        )
        is_same_kind = self.values[0].action is earlier.values[0].action
        return is_same_kind and self.things == earlier.things and mine == others

    def resolution(self, *, highlight: SceneHighlight) -> PlanResolution:
        """
        :param highlight: What the scene shows of it while it is explained.
        :return: The action as the viewer shows it.
        """
        decided = self.decided
        names = [each.root.name.name for each in self.things]
        return PlanResolution(
            identifier=str(self.number),
            title=" ".join([f"{self.number}.", self.values[0].action.__name__, *names]),
            underspecified=self._lines(decided=decided, opening="a(", closing=")("),
            resolved=self._lines(decided=decided, opening="", closing="("),
            parts=[self._part(value=each, highlight=highlight) for each in decided],
            done=True,
            executable=True,
        )

    def _lines(
        self, *, decided: list[ResolvedValue], opening: str, closing: str
    ) -> list[PlanLine]:
        """
        :param opening: What stands before the name of the action.
        :param closing: What stands after it.
        :return: The action as a statement in the entity query language, and after it
            the ways of doing it that are no field of the action.
        """
        action = self.values[0].action
        field_names = {each.name for each in dataclasses.fields(action)}
        given = [
            PlanLine(text=f"    {each.field_name}={self._words(value=each)},")
            for each in self.values
            if each.basis is Basis.GIVEN
        ]
        filled, beside = [], []
        for each in decided:
            name = each.field_name
            is_field = name in field_names
            text = f"    {name}=⟦{name}⟧," if is_field else f"with {name}: ⟦{name}⟧"
            line = PlanLine(text=text, part=name)
            (filled if is_field else beside).append(line)
        return [
            PlanLine(text=f"{opening}{action.__name__}{closing}"),
            *given,
            *filled,
            PlanLine(text=")"),
            *beside,
        ]

    def _part(self, *, value: ResolvedValue, highlight: SceneHighlight) -> ResolvedPart:
        """
        :return: One value with what it rests on.
        """
        evidence = [f"It rests on: {value.basis}"]
        if value.because:
            evidence.append(value.because)
        if not value.is_risk_known:
            evidence.append("Nobody could tell whether something may be damaged by it.")
        return ResolvedPart(
            part=value.field_name,
            identifier=value.field_name,
            statement=self._question(value=value),
            backend=Answerer.from_basis(basis=value.basis).description,
            answers=[self._words(value=value)],
            evidence=evidence,
            highlight=highlight,
            answered_at=self.offered_at,
        )

    @staticmethod
    def _question(*, value: ResolvedValue) -> str:
        """
        :return: What was open, as our systems were asked it.
        """
        if value.decision is None:
            return ""
        step = value.decision.step
        open_fields = (*step.fields, *step.numbers)
        return next(
            (each.words for each in open_fields if each.name == value.field_name), ""
        )

    @staticmethod
    def _words(*, value: ResolvedValue) -> str:
        """
        :return: The value for a reader.
        """
        decision, content = value.decision, value.value
        if decision is not None and decision.chosen is not None:
            return decision.chosen.name
        match content:
            case None:
                return "as CRAM has it"
            case bool():
                return "yes" if content else "no"
            case float() | int():
                units = [
                    each.unit
                    for each in (decision.step.numbers if decision else ())
                    if each.name == value.field_name
                ]
                return " ".join([f"{content:g}", *units])
            case IsGraspable():
                return content.root.name.name
            case _:
                return type(content).__name__


# %% while the plan runs


@dataclass(kw_only=True)
class PublishedDecisions(TickingExecutorExtension):
    """
    Shows each action in the viewer as soon as the backend has offered it.
    """

    memory: BackendMemory
    """
    What the backend remembers.
    """

    publisher: LivePublisher
    """
    What the viewer reads.
    """

    actions: list[OfferedAction] = field(default_factory=list, init=False)
    """
    The actions that are shown.
    """

    resolutions: list[PlanResolution] = field(default_factory=list, init=False)
    """
    The same actions, as the viewer shows them.
    """

    seen: int = field(default=0, init=False)
    """
    How many values of the memory are shown.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publishes what this tick offered, see
        :meth:`TickingExecutorExtension.after_tick`.
        """
        self.publish_new()

    def after_run(self, *, executor: Executor) -> None:
        """
        Publishes what the last tick offered, see :meth:`ExecutorExtension.after_run`.
        """
        self.publish_new()

    def publish_new(self) -> None:
        """
        Show what was offered since the last time.
        """
        new = self.memory.values[self.seen :]
        if not new:
            return
        self.seen += len(new)
        for _, values in groupby(new, key=lambda each: id(each.offered_in)):
            action = OfferedAction(
                values=list(values),
                number=len(self.actions) + 1,
                offered_at=time.time(),
            )
            if self.actions and action.decides_the_same(earlier=self.actions[-1]):
                continue
            highlight = self.publisher.scene_highlight(about=action.things)
            self.actions.append(action)
            self.resolutions.append(action.resolution(highlight=highlight))
        self.publisher.resolutions.publish(
            PlanResolutions(
                backends=[each.description for each in Answerer],
                resolutions=list(self.resolutions),
            )
        )
