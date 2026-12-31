"""
How a model learns from what really happened.  It is asked twice at most: what the words of somebody who was there mean in terms of a causal model, and, if the model cannot explain
it, how the model has to be changed.  The answer is a hypothesis again, and earlier answers are kept.
"""

from __future__ import annotations

import json
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field

from kr_systems import TEXT, Contract, record

from kr_systems.knowledge_systems.causal.checks import Said, read
from kr_systems.knowledge_systems.causal.equations import least_unusual
from kr_systems.knowledge_systems.causal.questions import RULES, AskedAction, CausesOfAnAction, plain, several
from kr_systems.knowledge_systems.causal.runs import Run, readable, unexplained
from kr_systems.knowledge_systems.causal.words import Role

MOST_RUNS = 30
"""How many runs a model is shown at most, those that cannot be explained first."""


@dataclass(frozen=True, kw_only=True)
class Happened:
    """What somebody says about one time."""

    action: str
    words: str
    known: Mapping[str, str] = field(default_factory=dict)
    """What is known by the names of variables already."""
    said: Said


@dataclass(frozen=True, kw_only=True)
class Meant:
    observed: dict[str, str]
    missing: tuple[str, ...]


class WhatHappened(Contract[Happened, Meant]):
    """What the words of somebody who was there say about the variables of a causal model."""

    task = (
        "A household robot has a causal model of an everyday action: variables, and which acts on which. Somebody tells what happened one time. You say what that means in terms "
        "of these variables. Another program works out the causes from it."
    )
    rules = (
        "Only say what the words say, or what cannot be otherwise if they are true. If they leave something open, leave it out. Do not guess at causes.",
        "Do not leave out something that was unusual only because no variable fits. Name it as missing.",
        "Write short, plain English.",
    )

    def subject(self, about: Happened) -> str:
        return f"what happened: {about.words}"

    def background(self, about: Happened) -> dict[str, str]:
        return {
            "action": about.action,
            "variables": "\n".join(f"{each.name}: {', '.join(each.values)} (usually {each.usual})" for each in about.said.variables),
            "known_already": "\n".join(f"{name}: {value}" for name, value in about.known.items()),
            "what_happened": about.words,
        }

    def request(self, about: Happened) -> str:
        return (
            'Give in "this_time" each variable whose value the words tell, with that value. Give in "missing" what the words tell that may have mattered for how it turned out and that '
            "none of the variables is about, each in a few words. Leave out what has nothing to do with it. Both can be empty."
        )

    def schema(self, about: Happened) -> dict[str, typing.Any]:
        return record(this_time=several(record(variable=TEXT, value=TEXT)), missing=several(TEXT))

    def read(self, about: Happened, data: typing.Any) -> Meant:
        return Meant(observed={plain(each["variable"]): plain(each["value"]) for each in data["this_time"]}, missing=tuple(data["missing"]))

    def check(self, about: Happened, answer: Meant) -> list[str]:
        values = {each.name: each.values for each in about.said.variables}
        problems = [f"There is no variable {each}. Use the given names, or name it as missing." for each in answer.observed if each not in values]
        problems += [f"{each} cannot be {value}, only {', '.join(values[each])}." for each, value in answer.observed.items() if value not in values.get(each, (value,))]
        return problems + [f"It is known already that {each} is {about.known[each]}." for each, value in answer.observed.items() if about.known.get(each, value) != value]


@dataclass(frozen=True, kw_only=True)
class AskedRevision(AskedAction):
    """A causal model that does not fit what happened."""

    earlier: typing.Any
    """The answer so far, as it was given."""
    runs: tuple[Run, ...] = ()
    """Everything that was observed."""
    newest: Run | None = None
    """The run that has to be explained in any case."""
    missing: tuple[str, ...] = ()
    """What happened that no variable is about."""

    @property
    def said(self) -> Said:
        return read(self.earlier)

    @property
    def shown(self) -> list[Run]:
        """What does not fit comes first, since the model is about to be changed for it."""
        wrong = unexplained(self.said.equations, self.runs)
        return [*([self.newest] if self.newest else []), *wrong, *(each for each in self.runs if each not in wrong)][:MOST_RUNS]


class RevisedCauses(CausesOfAnAction):
    """The same question as for a new action, with the answer so far and what really happened."""

    rules = (
        *RULES,
        "What was observed counts more than what was said so far. Change a mechanism if it is wrong, or add a variable if something that matters is missing. Keep the rest as it is, with "
        "the same names and values. A variable that turns out to make no difference is left out.",
        "One time can have had a cause of its own. Look for the physical reason, and do not write a rule that only repeats a run.",
        "If the same causes led to different effects in two runs, something that nobody looked at made the difference. Name that as a variable.",
    )

    def background(self, about: AskedRevision) -> dict[str, str]:
        wrong = {id(each) for each in unexplained(about.said.equations, about.runs)}

        def told(run: Run) -> str:
            seen = ", ".join(f"{name} {value}" for name, value in run.observed.items())
            return f"- {seen}{f' ({run.noticed})' if run.noticed else ''}{' [the causal model so far cannot explain this]' if id(run) in wrong or run is about.newest and wrong else ''}"

        earlier = {key: about.earlier[key] for key in ("participants", "variables", "mechanisms")}
        return super().background(about) | {
            "causal_model_so_far": json.dumps(earlier, ensure_ascii=False),
            "what_was_observed": "\n".join(dict.fromkeys(map(told, about.shown))),
            "not_in_the_model_yet": "\n".join(about.missing),
        }

    def check(self, about: AskedRevision, answer: Said) -> list[str]:
        if problems := super().check(about, answer):
            return problems
        if not answer.variables:
            return ["This action was described before, so there is something to say about it."]
        equations = answer.equations
        values = {each.name: each.values for each in answer.variables}
        decided = {each.name for each in about.said.variables if each.role is Role.FOLLOWS}
        for name, value in dict.fromkeys(pair for run in about.shown for pair in run.observed.items()):
            if name not in values and name not in decided:
                continue  # it turned out to make no difference
            if value not in values.get(name, ()):
                problems.append(f"{name} was observed to be {value}, so the variable has to stay and needs this value.")
        if problems:
            return problems
        before, after = unexplained(about.said.equations, about.runs), unexplained(equations, about.runs)
        lost = [each for each in after if each not in before]
        told = [", ".join(f"{name} {value}" for name, value in each.observed.items()) for each in [*lost, *([about.newest] if about.newest in after else [])]]
        problems += [f"This was observed, and still cannot happen by the rules: {each}." for each in dict.fromkeys(told)]
        if before and not problems and len(after) >= len(before):
            problems.append("It explains no more of what was observed than before.")
        return problems


def can_explain(said: Said, observed: Mapping[str, str]) -> bool:
    return bool(least_unusual(said.equations, {each.name: each.usual for each in said.variables}, readable(said.equations, observed)))
