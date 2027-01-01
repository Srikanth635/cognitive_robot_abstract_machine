"""
What really happened, one time after the other.  Models only say how things may act on each other.  Runs are what confirms that, contradicts it, or shows what works, so they are kept.
"""

from __future__ import annotations

import collections
import typing
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from kr_systems import Evidence, Learned, Statement

from kr_systems.knowledge_systems.causal.equations import Equations, contradicts

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.causal.causal_model import CausalModel


@dataclass(frozen=True, kw_only=True)
class Run:
    """One time that an action was carried out, in a simulation, by a robot or by a person."""

    observed: Mapping[str, str]
    """What was seen, by the names of variables.  Nobody has to see all of them."""
    source: str
    """Who observed it."""
    noticed: str = ""
    """The same or more in words, if somebody said it so."""
    is_simulation: bool = True
    """Whether nothing real was looked at.  Whoever saw a real robot or a person do it has to say so."""
    rests_on: tuple[str, ...] = ()
    """The language models whose word went into what was seen, such as for the weight in a simulation."""

    def evidence(self, *, agrees: bool, what: str) -> Evidence:
        """What the run says to a statement."""
        return Evidence(agrees=agrees, what=what, source=self.source, is_simulation=self.is_simulation, rests_on=self.rests_on)

    def to_json(self) -> dict[str, typing.Any]:
        """Everything but the source, which is kept beside it."""
        return {"observed": dict(self.observed), "noticed": self.noticed, "is_simulation": self.is_simulation, "rests_on": [*self.rests_on]}

    @classmethod
    def from_json(cls, data: Mapping[str, typing.Any], *, source: str) -> typing.Self:
        """Runs from before it was kept whether they were simulated count as simulated."""
        return cls(
            observed=data["observed"], source=source, noticed=data.get("noticed", ""), is_simulation=data.get("is_simulation", True), rests_on=tuple(data.get("rests_on", ()))
        )  # fmt: skip


    @staticmethod
    def is_readable(*, data: Mapping[str, typing.Any]) -> bool:
        """
        :param data: what a file holds of a run.
        :return: Whether a run can be made of it.
        """
        observed, rests_on = data["observed"], data.get("rests_on", [])
        return (
            isinstance(observed, dict)
            and isinstance(rests_on, list)
            and isinstance(data.get("noticed", ""), str)
            and isinstance(data.get("is_simulation", True), bool)
            and all(isinstance(each, str) for each in (*observed.values(), *rests_on))
        )


@dataclass(eq=False)
class Runs:
    """The runs of one action.  To add one is to keep it for all models of that action, also later ones."""

    kept: list[Run] = field(default_factory=list)
    keep: Callable[[Run], None] = lambda run: None
    complete: Callable[[Run], Run] = lambda run: run
    """Adds what is known besides of the circumstances."""

    def add(self, run: Run) -> Run:
        """:return: The run as it is kept."""
        run = self.complete(run)
        self.kept.append(run)
        self.keep(run)
        return run

    def __iter__(self) -> Iterator[Run]:
        return iter(self.kept)

    def __len__(self) -> int:
        return len(self.kept)


class RunBook:
    """All runs of all actions, in a file if there is one."""

    def __init__(self, learned: Learned):
        self._file = learned
        self._runs: dict[str, Runs] = {}

    def of(self, action: str, also: Callable[[Run], None] = lambda run: None) -> Runs:
        """:param also: is told of every new run too."""
        if action not in self._runs:
            entries = [each for each in self._file["runs"].values() if each["answer"]["action"] == action and Run.is_readable(data=each["answer"])]
            kept = [Run.from_json(each["answer"], source=each["model"]) for each in entries]

            def keep(run: Run) -> None:
                self._file.note("runs", str(uuid.uuid4()), {"action": action} | run.to_json(), run.source)
                also(run)

            self._runs[action] = Runs(kept, keep)
        return self._runs[action]

    @property
    def unusable(self) -> dict[str, typing.Any]:
        """What the file holds that is no run, by its key.  It is left out, and stays in the file so that somebody can put it right."""
        unreadable = {key: each for key, each in self._file["runs"].items() if not Run.is_readable(data=each["answer"])}
        return self._file.damaged["runs"] | unreadable


def evidence_on(equations: Equations, effect: str, runs: typing.Iterable[Run]) -> list[Evidence]:
    """What each run says to one mechanism by itself.  A run that did not see enough of its causes says nothing."""
    found = []
    equation = equations.equations[effect]
    for run in runs:
        seen = readable(equations, run.observed)
        if effect not in seen:
            continue
        possible = {equation({**seen, **setting}) for setting in equations.settings(each for each in equation.causes if each not in seen)}
        if seen[effect] in possible and len(possible) > 1:
            continue  # it depends on what nobody has seen
        agrees = seen[effect] in possible
        causes = ", ".join(f"{each} was {seen[each]}" for each in equation.causes if each in seen) or "whatever its causes were"
        what = f"{causes}, and {effect} was {seen[effect]}" + ("" if agrees else f", not {' or '.join(sorted(possible))}")
        found.append(run.evidence(agrees=agrees, what=what))
    return found


def readable(equations: Equations, observed: Mapping[str, str]) -> dict[str, str]:
    """What of a run a model has words for.  An earlier model may have had other variables."""
    return {name: value for name, value in observed.items() if value in equations.values.get(name, ())}


def unexplained(equations: Equations, runs: typing.Iterable[Run]) -> list[Run]:
    """The runs that cannot have happened as the mechanisms say, whatever it is that nobody has seen."""
    checked: dict[frozenset[tuple[str, str]], bool] = {}
    found = []
    for run in runs:
        seen = readable(equations, run.observed)
        key = frozenset(seen.items())
        if key not in checked:
            checked[key] = contradicts(equations, seen)
        if checked[key]:
            found.append(run)
    return found


@dataclass(eq=False, kw_only=True)
class Strategy(Statement):
    """
    A way of doing something that was tried, and how often it worked.  It comes from the runs alone, and no model said it.  With few runs it says little.
    """

    choices: dict[str, str]
    """What was chosen."""
    circumstances: dict[str, str]
    """What was given."""
    worked: int
    """How often every outcome was seen to be as wanted."""
    failed: int
    nothing_wrong_seen: int = 0
    """How often what was seen was as wanted, and nobody saw the rest."""
    said_by: str | None = None
    evidence: Sequence[Evidence] = ()

    @property
    def times(self) -> int:
        return self.worked + self.failed + self.nothing_wrong_seen

    @property
    def reliability(self) -> float:
        """The share of the times in which nothing went wrong, as far as anybody saw."""
        return 1 - self.failed / self.times

    def __str__(self) -> str:
        def told(values: dict[str, str]) -> str:
            return ", ".join(f"{name} {value}" for name, value in values.items()) or "nothing said"

        partly = f", and {self.nothing_wrong_seen} times nothing wrong was seen" if self.nothing_wrong_seen else ""
        return f"{told(self.choices)} (with {told(self.circumstances)}): worked {self.worked} of {self.times} times{partly}"


def strategies_in(model: CausalModel) -> list[Strategy]:
    """What was chosen under which circumstances, those that worked most reliably first.  Only runs that saw an outcome count."""
    counted: dict[tuple[typing.Any, typing.Any], list[tuple[bool | None, Evidence]]] = collections.defaultdict(list)
    chosen, outcomes = {each.name for each in model.choices}, {each.name: each.wanted for each in model.outcomes}
    roots = set(model.equations.roots)
    for run in model.runs:
        seen = readable(model.equations, run.observed)
        if (evidence := how_it_went(run, seen, outcomes)) is None:
            continue
        key = tuple(tuple((name, seen[name]) for name in model.equations.order if name in seen and name in some) for some in (chosen, roots - chosen))
        counted[key].append((success_of(seen, outcomes), evidence))
    found = [
        Strategy(
            choices=dict(choices),
            circumstances=dict(circumstances),
            worked=[went_well for went_well, _ in went].count(True),
            failed=[went_well for went_well, _ in went].count(False),
            nothing_wrong_seen=[went_well for went_well, _ in went].count(None),
            evidence=[each for _, each in went],
        )
        for (choices, circumstances), went in counted.items()
    ]
    return sorted(found, key=lambda each: (-each.reliability, -each.worked, -each.times))


def how_it_went(run: Run, seen: Mapping[str, str], outcomes: Mapping[str, tuple[str, ...]]) -> Evidence | None:
    """Whether a run speaks for what was done in it.  One in which only good outcomes were seen does too, and says so.  None if no outcome was seen."""
    if not any(name in seen for name in outcomes):
        return None
    went_well = success_of(seen, outcomes)
    what = {True: "it went well", False: "it went wrong", None: "nothing went wrong, as far as anybody saw"}[went_well]
    return run.evidence(agrees=went_well is not False, what=what)


def success_of(seen: Mapping[str, str], outcomes: Mapping[str, tuple[str, ...]]) -> bool | None:
    """One bad outcome is enough for a failure, but a success is only sure if all were seen.  None if nobody can tell."""
    if any(seen[name] not in wanted for name, wanted in outcomes.items() if name in seen):
        return False
    return True if all(name in seen for name in outcomes) else None
