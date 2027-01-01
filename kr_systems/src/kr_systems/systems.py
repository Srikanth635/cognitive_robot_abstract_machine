"""What every system is: something with a domain for queries, that asks a model only while it is told to."""

from __future__ import annotations

import abc
import contextlib
import typing
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

from kr_systems.contracts import Call, Contract, Model, Usage, settle
from kr_systems.errors import NobodyThere
from kr_systems.statements import Statement


@dataclass(kw_only=True)
class Asking:
    """What was looked for while a model could be asked, and what came of it."""

    model: Model
    most: int = 10
    """How many questions may be put, counting those that are put once more."""
    calls: list[Call] = field(default_factory=list)
    learned: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)
    """Why nothing was learned, or less than there was to learn, by what it is about."""
    _given_up: set[str] = field(default_factory=set)
    _is_over: str = ""

    def put(self, contract: Contract[typing.Any, typing.Any], about: typing.Any) -> typing.Any:
        """
        Asks, and once more if something in the answer cannot be right.  The same is not asked again if there was no usable answer.

        :return: the answer as data, which :meth:`~kr_systems.contracts.Contract.read` makes an object of, or None if there is none.
        """
        subject = contract.subject(about)
        if subject in self._given_up:
            return None
        before = len(self.calls)
        settled = settle(self.model, contract, about, may_ask=self._may_ask, note=self.calls.append)
        if isinstance(settled.failure, NobodyThere):
            self._is_over = str(settled.failure)
        if len(self.calls) == before:
            self.problems.setdefault(subject, self._is_over or f"No more than {self.most} questions may be put.")
        elif settled.problems:
            self.problems[subject] = " ".join(settled.problems)
        else:
            self.problems.pop(subject, None)
        if settled.data is None or settled.problems and not contract.keeps_what_is_right:
            self._given_up.add(subject)
            return None
        return settled.data

    def _may_ask(self) -> bool:
        return not self._is_over and len(self.calls) < self.most

    @property
    def usage(self) -> Usage:
        paid = [each.usage for each in self.calls if each.usage]
        return Usage(read=sum(each.read for each in paid), written=sum(each.written for each in paid))

    def __str__(self) -> str:
        lines = [
            f"Asked {self.model.name} {len(self.calls)} times ({self.usage.read:,} tokens read, {self.usage.written:,} written).",
            f"Learned: {', '.join(self.learned) or 'nothing'}.",
            *(f"{subject}: {problem}" for subject, problem in self.problems.items()),
        ]
        return "\n".join(lines)


class InUse[System: "KnowledgeSystem"]:
    """
    What the predicates of one system go by, so that nobody has to name the system inside of a query: ``IsFragile(thing=mug)``.  It is one
    for the whole program, like the world is one for all who act in it.
    """

    def __init__(self, make: Callable[[], System] | None = None):
        self.chosen: System | None = None
        """What somebody said to use."""
        self.otherwise: System | None = None
        """Made when it is first needed."""
        self._make = make

    def use(self, system: System | None) -> System | None:
        """From now on they go by this one.  None to go by the usual one again."""
        self.chosen = system
        return system

    def use_otherwise(self, make: Callable[[], System]) -> None:
        """What to make if nobody says what to use.  A part that can also read a world puts its own here."""
        self._make, self.otherwise = make, None

    def __call__(self) -> System:
        if self.chosen is not None:
            return self.chosen
        if self.otherwise is None:
            self.otherwise = self._make()
        return self.otherwise

    @contextlib.contextmanager
    def only(self, system: System) -> Iterator[System]:
        """They go by this one as long as it lasts."""
        before, self.chosen = self.chosen, system
        try:
            yield system
        finally:
            self.chosen = before


class KnowledgeSystem(abc.ABC):
    """
    One body of knowledge with a role of its own.  It says what it knows, and whoever acts decides.  It does not need any of the others.

    ``system.stored`` is the domain of a variable in KRROOD's entity query language (EQL), as ``world.semantic_annotations`` is in CRAM::

        thing = variable(Thing, system.stored)
        entity(thing).where(IsFragile(thing=thing))
    """

    in_use: typing.ClassVar[InUse[typing.Any] | None] = None
    """What the predicates go by.  None if they are given all they need."""
    _asking: typing.Any = None

    @property
    def _may_ask(self) -> bool:
        """Whether somebody has allowed to ask a model now."""
        return self._asking is not None

    @contextlib.contextmanager
    def _without_asking(self) -> Iterator[None]:
        """Nobody is asked anything as long as it lasts."""
        before, self._asking = self._asking, None
        try:
            yield
        finally:
            self._asking = before

    @property
    @abc.abstractmethod
    def stored(self) -> list[typing.Any]:
        """Everything that it knows, as objects that refer to each other."""

    @property
    def statements(self) -> Sequence[Statement]:
        """Every single thing that it says, with where that is from."""
        return [each for each in self.stored if isinstance(each, Statement)]

    @property
    def hypotheses(self) -> list[Statement]:
        """
        What rests on the word of a language model.  All systems can be asked together::

            said = variable(Statement, [*frames.hypotheses, *properties.hypotheses])
            entity(said).where(StandingOf(statement=said) == "disagreed")
        """
        return [each for each in self.statements if each.is_hypothesis]

    @contextlib.contextmanager
    def asking(self, model: Model, most: int = 10) -> Iterator[Asking]:
        """
        Whatever is evaluated inside of it asks a language model about what is not known yet, and nowhere else is anybody asked anything::

            with system.asking(Claude(client=anthropic.Anthropic())) as asked:
                ...
            print(asked)                            # what was asked, and what was learned

        :param most: how many questions may be put.
        """
        before, self._asking = self._asking, Asking(model=model, most=most)
        try:
            with self.in_use.only(self) if self.in_use else contextlib.nullcontext():
                yield self._asking
        finally:
            self._asking = before
