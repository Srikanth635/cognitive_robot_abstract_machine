"""
Structural equations over a few words, and what can be worked out with them.  Nothing here knows what the words mean, or that a model said them.

A variable without an equation is decided from outside.  For each other variable, one equation says which value it takes, given those of its direct causes.  An
intervention puts a constant in the place of an equation and leaves all others as they are (Pearl 2009).
"""

from __future__ import annotations

import itertools
import math
import typing
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property

Values = Mapping[str, str]
"""A value for each variable, by name."""


@dataclass(frozen=True, kw_only=True)
class Rule:
    """If each of these variables has one of its values, the effect has this one."""

    when: Mapping[str, tuple[str, ...]]
    then: str

    def fires(self, values: Values) -> bool:
        return all(values[name] in some for name, some in self.when.items())

    def __str__(self) -> str:
        return f"if {' and '.join(f'{name} is {" or ".join(some)}' for name, some in self.when.items())}: {self.then}"


@dataclass(frozen=True, kw_only=True)
class Equation:
    """The first rule that fires decides, and else the last word."""

    effect: str
    rules: tuple[Rule, ...]
    otherwise: str

    @cached_property
    def causes(self) -> tuple[str, ...]:
        """Its direct causes, in the order in which they are named."""
        return tuple(dict.fromkeys(name for rule in self.rules for name in rule.when))

    def fired(self, values: Values) -> Rule | None:
        """The rule that decides, or None if it is the last word."""
        return next((rule for rule in self.rules if rule.fires(values)), None)

    def __call__(self, values: Values) -> str:
        rule = self.fired(values)
        return self.otherwise if rule is None else rule.then


@dataclass(frozen=True, kw_only=True)
class Equations:
    """A structural causal model without cycles."""

    values: Mapping[str, tuple[str, ...]]
    """What each variable can be."""
    equations: Mapping[str, Equation]
    """By effect."""
    order: tuple[str, ...] = field(init=False)
    """All variables, causes before their effects."""

    def __post_init__(self) -> None:
        """:raises ValueError: if something would be a cause of itself."""
        order: list[str] = []
        while len(order) < len(self.values):
            ready = [each for each in self.values if each not in order and all(cause in order for cause in self.causes_of(each))]
            if not ready:
                raise ValueError(", ".join(each for each in self.values if each not in order))
            order += ready
        object.__setattr__(self, "order", tuple(order))

    @property
    def roots(self) -> tuple[str, ...]:
        """What is decided from outside."""
        return tuple(each for each in self.order if each not in self.equations)

    def causes_of(self, name: str) -> tuple[str, ...]:
        return self.equations[name].causes if name in self.equations else ()

    def ancestors(self, name: str) -> set[str]:
        """What acts on it, also by way of others."""
        found: set[str] = set()
        waiting = list(self.causes_of(name))
        while waiting:
            if (each := waiting.pop()) not in found:
                found.add(each)
                waiting += self.causes_of(each)
        return found

    def between(self, cause: str, effect: str) -> set[str]:
        """What is on a way from one to the other, without the two."""
        return {each for each in self.ancestors(effect) if cause in self.ancestors(each)}

    def solve(self, context: Values, do: Values = {}) -> dict[str, str]:  # noqa: B006
        """
        :param context: a value for each root.
        :param do: what is set from outside, whatever would have decided it otherwise.
        :return: a value for each variable.
        """
        values: dict[str, str] = {}
        for name in self.order:
            if name in do:
                values[name] = do[name]
            else:
                values[name] = self.equations[name](values) if name in self.equations else context[name]
        return values

    def settings(self, names: Iterable[str]) -> Iterator[dict[str, str]]:
        """Every combination of values of some variables."""
        names = list(names)
        for some in itertools.product(*(self.values[each] for each in names)):
            yield dict(zip(names, some, strict=True))

    def acts_directly(self, cause: str, effect: str) -> bool:
        """Whether changing the cause alone, with the other direct causes held as they are, ever changes the effect (Woodward 2003)."""
        equation = self.equations[effect]
        others = [each for each in equation.causes if each != cause]
        return any(len({equation(held | {cause: value}) for value in self.values[cause]}) > 1 for held in self.settings(others))

    def acts_on(self, cause: str, effect: str) -> bool:
        """Whether setting the cause ever changes the effect, by whatever way.  Two ways can cancel each other out, so that there is a way does not say so."""
        if cause not in self.ancestors(effect):
            return False
        roots = [each for each in self.roots if each in self.ancestors(effect) and each != cause]
        elsewhere = {each: self.values[each][0] for each in self.roots}
        return any(len({self.solve(elsewhere | context, {cause: value})[effect] for value in self.values[cause]}) > 1 for context in self.settings(roots))


class Witness(typing.NamedTuple):
    """Why something counts as an actual cause: with these values instead, and those others held as they were, the effect would not have been so."""

    instead: dict[str, str]
    held: tuple[str, ...]
    would_be: dict[str, str]
    """The value of every variable then."""


def actual_causes(
    equations: Equations, actual: Values, effect: str, candidates: Iterable[str], usual: Values, rather_than: Iterable[str] | None = None, most: int = 3
) -> dict[tuple[str, ...], Witness]:
    """
    The actual causes of a value, by the modified definition of Halpern (2015).  A set of variables X is one if

    1. X and the effect are as they are (AC1),
    2. there are other values for X, and a set W of variables, so that the effect would have been different with X at the other values and W held as it really was
       (AC2, the modified form), and
    3. no part of X does as well (AC3).

    W is only looked for on the way from X to the effect.  Whatever else there is does not change when X does, so to hold it makes no difference.

    :param actual: the value of every variable.
    :param candidates: which variables to consider.
    :param usual: the usual values.  Of several values that would have made a difference, the more usual ones are told.  It does not decide what is a cause.
    :param rather_than: the values of the effect that count as different.  All others if nothing is said.
    :param most: how many variables a cause consists of at most.
    """
    different = set(equations.values[effect] if rather_than is None else rather_than) - {actual[effect]}
    reach = equations.ancestors(effect)
    candidates = [each for each in equations.order if each in candidates and each in reach]
    context = {each: actual[each] for each in equations.roots}
    found: dict[tuple[str, ...], Witness] = {}
    for size in range(1, most + 1):
        for some in itertools.combinations(candidates, size):
            if any(set(smaller) <= set(some) for smaller in found):
                continue
            on_the_way = {each for one in some for each in equations.between(one, effect)} - set(some)
            if witness := _witness(equations, actual, context, effect, different, some, [each for each in equations.order if each in on_the_way], usual):
                found[some] = witness
    return found


def _witness(
    equations: Equations, actual: Values, context: Values, effect: str, different: set[str], some: tuple[str, ...], on_the_way: list[str], usual: Values
) -> Witness | None:
    """The one that holds the fewest, and has the most usual values, and changes them the least."""
    others = [
        setting for setting in equations.settings(some) if all(setting[each] != actual[each] for each in some)
    ]  # one that stays as it was could be left out of X, so it would not be minimal
    others.sort(key=lambda setting: (sum(usual[each] != value for each, value in setting.items()), distance(equations, actual, setting)))
    place = {each: number for number, each in enumerate(on_the_way)}
    waiting = {(): range(len(others))}  # by what is held, the settings for which that can matter
    while waiting:
        longer: dict[tuple[str, ...], set[int]] = {}
        for held in sorted(waiting, key=lambda some: [place[each] for each in some]):
            for number in sorted(waiting[held]):
                then = equations.solve(context, {**{each: actual[each] for each in held}, **others[number]})
                if then[effect] in different:
                    return Witness(others[number], held, then)
                for each in on_the_way:  # what is as it really was anyway need not be held
                    if then[each] != actual[each]:
                        longer.setdefault(tuple(sorted((*held, each), key=place.__getitem__)), set()).add(number)
        waiting = longer
    return None


def distance(equations: Equations, one: Values, other: Values) -> int:
    """How many steps of their values lie between them.  Values are listed from one end to the other."""
    return sum(abs(equations.values[each].index(one[each]) - equations.values[each].index(value)) for each, value in other.items())


MOST_CONTEXTS = 20_000
"""How many cases are gone through at most, one by one."""


def contradicts(equations: Equations, observed: Values) -> bool:
    """Whether what was observed cannot be, whatever the values of what nobody saw."""
    seen = [each for each in observed if each in equations.equations]
    matter = {each for effect in seen for each in equations.ancestors(effect)}
    free = [each for each in equations.roots if each in matter and each not in observed]
    if math.prod(len(equations.values[each]) for each in free) > MOST_CONTEXTS:
        return False  # nobody knows
    some = {each: values[0] for each, values in equations.values.items()} | dict(observed)
    return all(any(then[each] != observed[each] for each in seen) for then in (equations.solve(some | setting) for setting in equations.settings(free)))


def least_unusual(equations: Equations, usual: Values, observed: Values, most: int = 3) -> list[dict[str, str]]:
    """
    Which values of the roots explain what was observed.  Only what has to be unusual is: no context is given if a part of what is unusual in it would explain it too.

    :param usual: the usual value of each root.
    :param observed: the values of some variables, of any sort.
    :param most: how many unusual things nobody has seen are considered together.  There may be more only if fewer explain nothing, and there are not too many cases.
    :return: values for all roots, those with the fewest unusual ones first.  Empty if nothing explains it.
    """
    fixed = {each: value for each, value in observed.items() if each in equations.roots}
    effects = {each: value for each, value in observed.items() if each not in fixed}
    matter = {root for effect in effects for root in equations.ancestors(effect)}
    free = [each for each in equations.roots if each not in fixed and each in matter]
    base = {**{each: usual[each] for each in equations.roots}, **fixed}
    found: list[dict[str, str]] = []
    cases = math.prod(len(equations.values[each]) for each in free)
    for size in range(len(free) + 1):
        if size > most and (found or cases > MOST_CONTEXTS):
            break
        for some in itertools.combinations(free, size):
            for setting in equations.settings(some):
                if any(setting[each] == usual[each] for each in some) or any(each.items() <= setting.items() for each in found):
                    continue
                then = equations.solve(base | setting)
                if all(then[each] == value for each, value in effects.items()):
                    found.append(setting)
    return [base | each for each in found]
