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


@dataclass(eq=False)
class Runs:
    """The runs of one action.  To add one is to keep it for all models of that action, also later ones."""

    kept: list[Run] = field(default_factory=list)
    keep: Callable[[Run], None] = lambda run: None

    def add(self, run: Run) -> None:
        self.kept.append(run)
        self.keep(run)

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
            entries = [each for each in self._file["runs"].values() if each["answer"]["action"] == action]
            kept = [Run(observed=each["answer"]["observed"], source=each["model"], noticed=each["answer"].get("noticed", "")) for each in entries]

            def keep(run: Run) -> None:
                self._file.note("runs", str(uuid.uuid4()), {"action": action, "observed": dict(run.observed), "noticed": run.noticed}, run.source)
                also(run)

            self._runs[action] = Runs(kept, keep)
        return self._runs[action]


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
        found.append(Evidence(agrees=agrees, what=what, source=run.source))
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
    failed: int
    said_by: str | None = None
    evidence: Sequence[Evidence] = ()

    @property
    def times(self) -> int:
        return self.worked + self.failed

    def __str__(self) -> str:
        def told(values: dict[str, str]) -> str:
            return ", ".join(f"{name} {value}" for name, value in values.items()) or "nothing said"

        return f"{told(self.choices)} (with {told(self.circumstances)}): worked {self.worked} of {self.times} times"


def strategies_in(model: CausalModel) -> list[Strategy]:
    """What was chosen under which circumstances, those that worked most reliably first.  Only runs that saw an outcome count."""
    counted: dict[tuple[typing.Any, typing.Any], list[Evidence]] = collections.defaultdict(list)
    chosen, outcomes = {each.name for each in model.choices}, {each.name: each.wanted for each in model.outcomes}
    roots = set(model.equations.roots)
    for run in model.runs:
        seen = readable(model.equations, run.observed)
        if (went_well := success_of(seen, outcomes)) is None:
            continue
        key = tuple(tuple((name, seen[name]) for name in model.equations.order if name in seen and name in some) for some in (chosen, roots - chosen))
        counted[key].append(Evidence(agrees=went_well, what="it went well" if went_well else "it went wrong", source=run.source))
    found = [
        Strategy(
            choices=dict(choices),
            circumstances=dict(circumstances),
            worked=sum(each.agrees for each in evidence),
            failed=sum(not each.agrees for each in evidence),
            evidence=evidence,
        )
        for (choices, circumstances), evidence in counted.items()
    ]
    return sorted(found, key=lambda each: (-each.worked / each.times, -each.times))


def success_of(seen: Mapping[str, str], outcomes: Mapping[str, tuple[str, ...]]) -> bool | None:
    """One bad outcome is enough for a failure, but a success is only sure if all were seen.  None if nobody can tell."""
    if any(seen[name] not in wanted for name, wanted in outcomes.items() if name in seen):
        return False
    return True if all(name in seen for name in outcomes) else None
