"""
Bounds that a system works out, and that hold whatever was decided before.

A model reads what the systems say and chooses a number, and may choose another one the
next time. A bound is not read by anybody. It is held against the number in here, also
if that is known from an earlier step, and only ever makes it more careful.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from kr_systems import Evidence, KnowledgeSystem, Statement
from typing_extensions import TYPE_CHECKING, Any, Sequence

from kr_systems.coordinator.parts import Decision, Source
from kr_systems.coordinator.words import By

if TYPE_CHECKING:
    from kr_systems.coordinator.judging import Ending
    from kr_systems.coordinator.step import Step


@dataclass(eq=False, kw_only=True)
class Bound(Statement):
    """
    What a system has worked out for one number, or for one way of doing the action.

    If it could not tell, it has neither end and asks for nothing. Then it only says
    what is worth measuring.
    """

    guard: Guard
    """
    The system that worked it out.
    """

    topic: str
    """
    The sort of question that it answers.
    """

    about: str
    """
    The name of the number, or of the way.
    """

    words: str
    """
    What was worked out, in words.
    """

    original: Statement | None = None
    """
    The statement of the system itself.
    """

    most: float | None = None
    """
    The largest number that is all right.
    """

    least: float | None = None
    """
    The smallest number that is all right.
    """

    is_needed: bool = False
    """
    Whether the way has to be added.
    """

    sets: float | None = None
    """
    What to set :attr:`about` to, if it is no field of the action and nobody else
    decides about it, such as how firmly a hand presses.
    """

    forbids: bool = False
    """
    Whether the action does lasting damage whatever is chosen.
    """

    warning: str = ""
    """
    What may still go wrong although the bound is kept.
    """

    worth_measuring: tuple[str, ...] = ()
    """
    What is known least of all that it rests on.
    """

    @property
    def counts(self) -> bool:
        """
        Whether it can change a decision, and is not only written beside it.
        """
        asks_for_something = (
            self.is_needed
            or self.forbids
            or any(each is not None for each in (self.most, self.least, self.sets))
        )
        return asks_for_something and self.topic in self.guard.switched_on

    @property
    def content(self) -> tuple[Any, ...]:
        """
        What it asks for, which is the same as long as nothing has changed.
        """
        return (
            self.guard.name,
            self.topic,
            self.about,
            self.most,
            self.least,
            self.is_needed,
            self.sets,
            self.forbids,
            self.warning,
        )

    @property
    def said_by(self) -> str | None:
        """
        The language model whose word it rests on, if any.
        """
        return None if self.original is None else self.original.said_by

    @property
    def is_carried_over(self) -> bool:
        """
        Whether it rests on what was only said of something more general.
        """
        return self.original is not None and self.original.is_carried_over

    @property
    def evidence(self) -> Sequence[Evidence]:
        """
        What was seen for it and against it.
        """
        return () if self.original is None else self.original.evidence

    @property
    def is_hypothesis(self) -> bool:
        """
        Whether the system itself calls it a hypothesis.
        """
        return self.original is not None and self.original.is_hypothesis

    def __str__(self) -> str:
        """
        :return: The bound in words.
        """
        warning = f"; {self.warning}" if self.warning else ""
        return f"{self.guard.name}: {self.words}{warning}"


@dataclass(eq=False, kw_only=True)
class Guard(ABC):
    """
    One system that works out bounds.

    The model that plans whom to ask does not hear of it, so with nothing switched on
    everything is decided as if it was not there.
    """

    name: str
    """
    What the system is called.
    """

    topics: Sequence[str]
    """
    The sorts of questions that it answers in every step.
    """

    switched_on: frozenset[str] = frozenset()
    """
    Those of them that count.

    The answers to the others are only written beside the decisions.
    """

    system: KnowledgeSystem | None = None
    """
    The system itself, if a model can be lent to it.
    """

    @abstractmethod
    def bounds(self, *, topic: str, step: Step) -> list[Bound]:
        """
        :param topic: One of :attr:`topics`.
        :return: What was worked out for the numbers and ways of the step.
        """

    def concerned_by(self, *, topic: str, step: Step) -> Sequence[str]:
        """
        :return: The names of what an answer can bound, which nobody can tell if the
            system breaks. Without knowing better, that is everything.
        """
        return step.field_names

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        As :meth:`~kr_systems.coordinator.experts.Expert.learn`.
        """
        return []


def setting_of(*, bound: Bound, step: Step) -> Decision | None:
    """
    :return: The decision that a bound makes about something that nobody else decides.
        None if it makes none, or does not count.
    """
    if not bound.counts or (bound.sets is None and not bound.forbids):
        return None
    common = {
        "step": step,
        "field": bound.about,
        "because": str(bound),
        "rests_on": [bound],
        "beside": [bound],
    }
    if bound.forbids:
        return Decision(settled_by=By.CARE, **common)
    settled_by = By.NOBODY if bound.warning else By.BOUND
    return Decision(number=bound.sets, settled_by=settled_by, **common)


@dataclass(kw_only=True)
class KeepingToBounds:
    """
    Holds a decision against the bounds for it.
    """

    decision: Decision
    """
    What was decided without them.
    """

    bounds: list[Bound]
    """
    All bounds for the number or the way.
    """

    lowest: float | None = None
    """
    The smallest value that the number can have in this action.
    """

    highest: float | None = None
    """
    The largest value that it can have.
    """

    _counting: list[Bound] = field(init=False)
    """
    The bounds that can change something.
    """

    def __post_init__(self) -> None:
        """
        Leaves out what is only written beside the decision.
        """
        self._counting = [each for each in self.bounds if each.counts]

    def decide(self) -> Decision:
        """
        :return: The decision itself if it keeps to the bounds, and otherwise the one
            that replaces it. Where nothing was decided, nothing is made up.
        """
        kept = self._kept()
        kept.beside = [*self.bounds]
        return kept

    def _kept(self) -> Decision:
        """
        :return: The decision that keeps to the bounds.
        """
        before = self.decision
        if before.number is not None:
            return self._keep_number()
        needed = [each for each in self._counting if each.is_needed]
        if before.is_added is False and needed:
            return self._replace(reasons=needed, is_added=True)
        return before

    def _keep_number(self) -> Decision:
        """
        If two bounds cannot both be kept, the upper one counts.

        :return: The decision with a number that keeps to them.
        """
        number, reasons = self.decision.number, []
        for each in self._counting:
            if each.least is not None and number < self._possible(number=each.least):
                number, reasons = self._possible(number=each.least), [each]
        for each in self._counting:
            if each.most is not None and number > self._possible(number=each.most):
                number, reasons = self._possible(number=each.most), [each]
        if number == self.decision.number:
            return self.decision
        return self._replace(reasons=reasons, number=number)

    def _possible(self, *, number: float) -> float:
        """
        :return: The nearest number that the action can have.
        """
        if self.lowest is not None:
            number = max(number, self.lowest)
        return number if self.highest is None else min(number, self.highest)

    def _replace(
        self,
        *,
        reasons: list[Bound],
        number: float | None = None,
        is_added: bool | None = None,
    ) -> Decision:
        """
        If nobody could say what fits, that is still so afterwards.

        :param reasons: The bounds that it did not keep to.
        :return: The more careful decision.
        """
        before = self.decision
        is_unsettled = before.settled_by is By.NOBODY
        was = f"{before.number:g}" if is_added is None else "not added"
        words = "; ".join(map(str, reasons))
        return Decision(
            step=before.step,
            field=before.field,
            number=number,
            is_added=is_added,
            settled_by=By.NOBODY if is_unsettled else By.BOUND,
            because=f"{words} (before that: {was}, because {before.because})",
            rests_on=[*reasons],
            overruled=[*before.overruled],
            earlier=before,
        )
