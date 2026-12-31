"""
What an answer consists of as plain data, and what cannot be right in it.  Whether a cause really acts as a model says is for observations to decide.  What is checked here is that it
is a causal model at all, that its parts do not contradict each other, and that it says something about how the action turns out.
"""

from __future__ import annotations

import math
import re
import typing
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from kr_systems.knowledge_systems.causal.equations import MOST_CONTEXTS, Equation, Equations, Rule
from kr_systems.knowledge_systems.causal.words import Role

FOUND = ("causes and effects", "nothing can turn out differently", "too general")
"""Whether there is anything to say.  Only the first comes with a model."""
NONE = "none"
MOST_CAUSES = 5
"""Of one variable.  More than that nobody can check by thinking it through."""
PLAIN = re.compile(r"[a-z][a-z0-9 ]*")
"""What a variable can be called, so that a query can name it."""


@dataclass(frozen=True, kw_only=True)
class SaidVariable:
    name: str
    about: str | None
    role: Role
    values: tuple[str, ...]
    usual: str
    wanted: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class SaidMechanism:
    effect: str
    how: str
    rules: tuple[Rule, ...]
    otherwise: str


@dataclass(frozen=True, kw_only=True)
class Said:
    """An answer."""

    found: str
    participants: tuple[str, ...]
    variables: tuple[SaidVariable, ...]
    mechanisms: tuple[SaidMechanism, ...]
    left_out: tuple[str, ...] = ()
    """What was asked about and makes no difference."""

    @property
    def equations(self) -> Equations:
        """:raises ValueError: if something would be a cause of itself."""
        return Equations(
            values={each.name: each.values for each in self.variables},
            equations={each.effect: Equation(effect=each.effect, rules=each.rules, otherwise=each.otherwise) for each in self.mechanisms},
        )


def read(data: typing.Any) -> Said:
    """The data has the agreed form already."""
    return Said(
        found=data["found"],
        participants=tuple(data["participants"]),
        variables=tuple(
            SaidVariable(
                name=each["name"],
                about=None if each["about"] == NONE else each["about"],
                role=Role(each["role"]),
                values=tuple(each["values"]),
                usual=each["usual"],
                wanted=tuple(each["wanted"]),
            )
            for each in data["variables"]
        ),
        mechanisms=tuple(
            SaidMechanism(
                effect=each["effect"],
                how=each["how"],
                rules=tuple(Rule(when={one["variable"]: tuple(one["is"]) for one in rule["when"]}, then=rule["then"]) for rule in each["rules"]),
                otherwise=each["otherwise"],
            )
            for each in data["mechanisms"]
        ),
        left_out=tuple(data.get("left_out", ())),
    )


def problems_of(said: Said, participants: Sequence[str] = ()) -> list[str]:
    """
    What cannot be right, as sentences that a model can act on.

    :param participants: who has to take part, because somebody asked with these names.
    """
    problems = [f"{each} is to take part under this name." for each in participants if each not in said.participants]
    problems += _names(said) or _references(said)
    if problems:  # nothing can be worked out yet
        return problems
    try:
        equations = said.equations
    except ValueError as error:
        return [f"These act on each other in a circle: {error}. An effect cannot be a cause of what brought it about."]
    return _mechanisms(said, equations) or _outcomes(said, equations)


def _twice(names: Iterable[str]) -> list[str]:
    names = list(names)
    return [each for each in dict.fromkeys(names) if names.count(each) > 1]


def _names(said: Said) -> list[str]:
    problems = [f"There are two variables called {each}." for each in _twice(each.name for each in said.variables)]
    for each in said.variables:
        if not PLAIN.fullmatch(each.name):
            problems.append(f"{each.name!r} is no name for a variable. Use small letters, digits and spaces only, and begin with a letter.")
        if len(each.values) < 2 or _twice(each.values):
            problems.append(f"{each.name} needs at least two different values.")
        problems += [f"{each.name} cannot be {value}, which is none of its values." for value in (each.usual, *each.wanted) if value not in each.values]
        if each.about is not None and each.about not in said.participants:
            problems.append(f"{each.name} is about {each.about}, which does not take part.")
        if each.wanted and each.role is not Role.FOLLOWS:
            problems.append(f"{each.name} has wanted values, but only an outcome has some, and an outcome follows from others.")
        if each.wanted and set(each.wanted) == set(each.values):
            problems.append(f"Every value of {each.name} is wanted, so nothing can go wrong with it.")
    return problems


def _references(said: Said) -> list[str]:
    problems = [f"There are two mechanisms for {each}." for each in _twice(each.effect for each in said.mechanisms)]
    values = {each.name: each.values for each in said.variables}
    roles = {each.name: each.role for each in said.variables}
    for name in (each.name for each in said.variables if each.role is Role.FOLLOWS and each.name not in {one.effect for one in said.mechanisms}):
        problems.append(f"{name} follows from others, but there is no mechanism for it.")
    for each in said.mechanisms:
        if each.effect not in values:
            problems.append(f"There is a mechanism for {each.effect}, which is no variable.")
            continue
        if roles[each.effect] is not Role.FOLLOWS:
            problems.append(f"{each.effect} is {roles[each.effect]}, so it cannot have a mechanism.")
        if not each.rules:
            problems.append(f"The mechanism for {each.effect} has no rule.")
        for rule in each.rules:
            if not rule.when:
                problems.append(f"A rule for {each.effect} has no condition. Put its value into otherwise.")
            for name, some in rule.when.items():
                if name not in values:
                    problems.append(f"A rule for {each.effect} is about {name}, which is no variable.")
                elif not some or (wrong := [one for one in some if one not in values[name]]):
                    problems.append(f"A rule for {each.effect} says that {name} is {' or '.join(wrong) if some else 'nothing'}, which is none of its values.")
        for value in (*(rule.then for rule in each.rules), each.otherwise):
            if value not in values[each.effect]:
                problems.append(f"The mechanism for {each.effect} gives {value}, which is none of its values.")
    return problems


def _mechanisms(said: Said, equations: Equations, links: bool = False) -> list[str]:
    """:param links: whether steps are tied together.  What an earlier step leaves behind can be the same as what a later one finds, and need not be everything that it can find."""
    problems = []
    for each in said.mechanisms:
        equation = equations.equations[each.effect]
        if len(equation.causes) > MOST_CAUSES:
            problems.append(f"{each.effect} has {len(equation.causes)} direct causes. Name at most {MOST_CAUSES}, or put a variable in between.")
            continue
        settings = list(equations.settings(equation.causes))
        problems += [
            f"{cause} is in the rules for {each.effect}, but to change it alone never changes {each.effect}. Leave it out or put the rules right."
            for cause in equation.causes
            if not equations.acts_directly(cause, each.effect)
        ]
        fired = {id(equation.fired(setting)) for setting in settings}
        problems += [f"For {each.effect}, the rule '{rule}' never decides, because of the rules before it." for rule in each.rules if id(rule) not in fired]
        if links:
            continue
        given = {equation(setting) for setting in settings}
        problems += [f"{each.effect} can never be {value} by its rules." for value in equations.values[each.effect] if value not in given]
        if len(equation.causes) == 1 and not (said_by_name := {one.name: one for one in said.variables})[each.effect].wanted:
            [cause] = equation.causes
            if len(settings) == len(given) and said_by_name[cause].about == said_by_name[each.effect].about and set(equations.values[cause]) == given:
                problems.append(f"{each.effect} says the same as {cause} in other words. Keep only one of them.")
    return problems


def _outcomes(said: Said, equations: Equations) -> list[str]:
    outcomes = [each for each in said.variables if each.wanted]
    if not outcomes:
        return ["No variable is an outcome, with values that are wanted."]
    usual = {each.name: each.usual for each in said.variables}
    problems = _usually(said, equations)
    problems += [
        f"{each.name} is usually {each.usual}, which is not wanted. The usual case has to be a success." for each in outcomes if each.usual not in each.wanted
    ]
    acting = {each.name for each in outcomes} | {cause for each in outcomes for cause in equations.ancestors(each.name)}
    problems += [f"{each.name} acts on no outcome, also not by way of others. Leave it out." for each in said.variables if each.name not in acting]
    for each in outcomes:
        roots = [root for root in equations.roots if root in equations.ancestors(each.name)]
        if math.prod(len(equations.values[root]) for root in roots) > MOST_CONTEXTS:
            problems.append(f"Too much acts on {each.name}. Keep to what matters most.")
        elif all(equations.solve(usual | context)[each.name] in each.wanted for context in equations.settings(roots)):
            problems.append(f"{each.name} always turns out as wanted, whatever is the case. Say when it does not, or leave it out.")
    if not any(each.role is Role.CHOSEN for each in said.variables):
        problems.append("Nothing can be chosen by whoever acts. Name at least one thing that can be done in different ways.")
    return problems


def _usually(said: Said, equations: Equations) -> list[str]:
    problems = []
    normally = equations.solve({each.name: each.usual for each in said.variables})
    for each in said.variables:
        if normally[each.name] != each.usual:
            because = ", ".join(f"{cause} {normally[cause]}" for cause in equations.causes_of(each.name))
            problems.append(f"{each.name} is said to be {each.usual} usually, but with the usual values ({because}) the rules give {normally[each.name]}.")
    return problems


def problems_of_links(whole: Said) -> list[str]:
    """What cannot be right in what ties the models of several steps together.  Each of these was checked by itself before."""
    if problems := _names(whole) or _references(whole):
        return problems
    return _mechanisms(whole, whole.equations, links=True) or _usually(whole, whole.equations)
