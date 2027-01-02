"""A causal model of an action or an event: its variables, and the mechanisms that decide some of them from others (Pearl 2009)."""

from __future__ import annotations

import collections
import dataclasses
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.causal.equations import Equations, Rule, least_unusual
from kr_systems.knowledge_systems.causal.runs import Run, Runs, Strategy, evidence_on, strategies_in
from kr_systems.knowledge_systems.causal.scales import Limits, Quantity, Reading, Scale
from kr_systems.knowledge_systems.causal.words import CausalError, Mishap, Role

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.causal.situations import Situation


@dataclass(eq=False, kw_only=True)
class CausalVariable(Statement):
    """Something that can be one way or another and that matters for how the action turns out, such as how full the carton is."""

    name: str
    role: Role
    values: tuple[str, ...]
    """What it can be, from one end to the other, such as slow, medium, fast."""
    usual: str
    """What it is in an ordinary case."""
    wanted: tuple[str, ...] = ()
    """The values that are a success, if it is an outcome.  Empty for everything else."""
    about: typing.Any = None
    """Whose it is: the thing itself, if the caller said what it is, and else its name.  None if it is about nothing in particular."""
    scale: Scale | None = None
    """What its values mean in numbers, if anybody said so."""
    model: CausalModel = field(repr=False)
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @property
    def is_outcome(self) -> bool:
        """Whether anybody cares how it turns out."""
        return bool(self.wanted)

    @property
    def mechanism(self) -> Mechanism | None:
        """What decides it, or None if that is outside of the model."""
        return self.model.mechanism_of(self)

    @property
    def causes(self) -> list[CausalVariable]:
        """Its direct causes."""
        return self.mechanism.causes if self.mechanism else []

    @property
    def effects(self) -> list[CausalVariable]:
        """What it is a direct cause of."""
        return [each.effect for each in self.model.mechanisms if self in each.causes]

    def __str__(self) -> str:
        return self.name


@dataclass(eq=False, kw_only=True)
class Mechanism(Statement):
    """
    How one variable follows from its direct causes.  Each is a law of its own: setting one variable from outside replaces its mechanism, and leaves the others as they are.
    So each can also be right or wrong by itself, and observations are held against each by itself.
    """

    effect: CausalVariable
    causes: list[CausalVariable]
    how: str
    """What goes on, in words, such as "the liquid arrives faster than the opening lets the air out"."""
    rules: tuple[Rule, ...]
    """The first one that applies decides."""
    otherwise: str
    """The value if none applies."""
    model: CausalModel = field(repr=False)
    said_by: str | None = None

    @property
    def evidence(self) -> list[Evidence]:
        """What the runs so far say to it.  It follows from them, so a new run counts at once."""
        return evidence_on(self.model.equations, self.effect.name, self.model.runs)

    def seen(self, **values: str) -> dict[str, int]:
        """How often the effect had which value in the runs with these values of its causes.  A mechanism always gives the same, and this shows how far that is so."""
        known = self.model.values_from(values)
        found = [run.observed for run in self.model.runs if known.items() <= dict(run.observed).items() and self.effect.name in run.observed]
        return dict(collections.Counter(each[self.effect.name] for each in found).most_common())

    def gives(self, **values: str) -> str:
        """The value of the effect, given one for each direct cause."""
        known = self.model.values_from(values)
        if missing := [each.name for each in self.causes if each.name not in known]:
            raise CausalError(f"{self.effect} also depends on {', '.join(missing)}.")
        return self.model.equations.equations[self.effect.name](known)

    def __str__(self) -> str:
        return f"{self.effect}: {'; '.join(map(str, self.rules))}; otherwise {self.otherwise}. {self.how}"


@dataclass(eq=False, kw_only=True)
class CausalModel(Statement):
    """What makes one sort of action or event turn out as it does."""

    name: str
    participants: dict[str, typing.Any]
    """By the names that the model uses: the thing itself, if the caller said what it is, and else the name again."""
    variables: list[CausalVariable] = field(default_factory=list)
    """Causes come before their effects."""
    mechanisms: list[Mechanism] = field(default_factory=list)
    equations: Equations = field(repr=False)
    """The same as plain data, for working things out."""
    runs: Runs = field(default_factory=Runs, repr=False)
    """Every time that it was carried out and somebody told of it."""
    signs: Mapping[Mishap, Mapping[str, str]] = field(default_factory=dict, repr=False)
    """Which variable has which value if something happened that anybody can see."""
    readings: dict[str, Reading] = field(default_factory=dict, repr=False)
    """What is known in numbers of how it is this time, by the name of the variable.  Whoever asks something and says nothing of these goes by them."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    def variable(self, name: str) -> CausalVariable:
        """
        :param name: also with underscores in the place of spaces.
        :raises CausalError: if there is none of that name.
        """
        plain = name.replace("_", " ")
        if plain not in self._variables:
            raise CausalError(f"There is no {plain!r} in the causal model of {self.name!r}, only {', '.join(self._variables)}.")
        return self._variables[plain]

    @cached_property
    def _variables(self) -> dict[str, CausalVariable]:
        return {each.name: each for each in self.variables}

    @cached_property
    def _mechanisms(self) -> dict[str, Mechanism]:
        return {each.effect.name: each for each in self.mechanisms}

    def says_the_same(self, *, other: CausalModel) -> bool:
        """
        :return: Whether both are about the same action and have the same mechanisms.  Who takes part does not matter.
        """
        return self is other or (self.name == other.name and self.equations == other.equations)

    def mechanism_of(self, variable: CausalVariable) -> Mechanism | None:
        return self._mechanisms.get(variable.name)

    @property
    def outcomes(self) -> list[CausalVariable]:
        return [each for each in self.variables if each.is_outcome]

    @property
    def choices(self) -> list[CausalVariable]:
        """What whoever acts can set."""
        return [each for each in self.variables if each.role is Role.CHOSEN]

    @property
    def usual(self) -> dict[str, str]:
        return {each.name: each.usual for each in self.variables}

    @property
    def contradicted(self) -> list[Mechanism]:
        """The mechanisms that some run speaks against.  Once a real run was seen, simulated ones do not count."""
        return [each for each in self.mechanisms if any(not one.agrees for one in each.counting_evidence)]

    @property
    def strategies(self) -> list[Strategy]:
        """What was tried under which circumstances and how often it worked, the most reliable first.  It is learned from the runs, and no language model says any of it."""
        return strategies_in(self)

    @property
    def how_often(self) -> dict[str, dict[str, int]]:
        """How often the runs had each value of what is chosen or given.  Every value counts once more than it was seen, so that none is impossible."""
        seen = {name: collections.Counter(run.observed[name] for run in self.runs if name in run.observed) for name in self.equations.roots}
        return {name: {value: counted[value] + 1 for value in self.equations.values[name]} for name, counted in seen.items()}

    def values_from(self, values: Mapping[str, str]) -> dict[str, str]:
        """
        The same by the names that the model uses.

        :raises CausalError: if there is no such variable, or it cannot be that.
        """
        found = {}
        for name, value in values.items():
            each = self.variable(name)
            plain = str(value).replace("_", " ")
            if plain not in each.values:
                raise CausalError(f"{each.name!r} cannot be {plain!r}, only {', '.join(each.values)}.")
            found[each.name] = plain
        return found

    # What is known in numbers ---------------------------------------------------------------------------

    @property
    def told(self) -> dict[str, str]:
        """The values that follow from the numbers that are known, by the names of the variables."""
        return {name: reading.value for name, reading in self.readings.items()}

    def tell(self, *, quantity: Quantity, number: float, source: str, thing: typing.Any = None) -> list[Reading]:
        """
        Notes a number for every variable that is about this quantity, unless somebody gave one before.  Those who count most are to be asked first.

        :param source: who says the number.
        :param thing: what it is the number of, if more than one of those that take part can have one.
        :return: what it means in the words of the model.  Empty if it does not matter here.
        """
        new = [
            Reading(variable=each, number=number, source=source, scale=each.scale)
            for each in self.variables
            if each.mechanism is None and each.scale is not None and each.scale.quantity is quantity and each.name not in self.readings and (thing is None or each.about is thing)
        ]
        self.readings |= {each.variable.name: each for each in new}
        return new

    def fit_scales(self, *, quantity: Quantity, limits: Limits) -> None:
        """
        Lets the words for a quantity say what it means for the thing of this time, since 6 N are firm for an egg and not for a full carton.  It has to come before
        :meth:`tell` for that quantity.

        :param limits: how much the thing needs and bears.
        """
        for each in self.variables:
            if each.scale is None or each.scale.quantity is not quantity:
                continue
            if limits.needed is None:
                each.scale = each.scale.capped(limits=limits)
                continue
            words = [*each.scale.intervals]
            enough = (word for word in words[1:] if not self._is_lost(time=self.what_if(**{each.name: word})))
            each.scale = each.scale.fitted(enough=next(enough, words[1]), limits=limits)

    def _is_lost(self, *, time: Situation) -> bool:
        """
        :return: Whether the thing is not in the hand any more, by what this model calls it.
        """
        return any(time.value_of(name) == value for name, value in self.signs.get(Mishap.LOST, {}).items())

    def completed(self, run: Run) -> Run:
        """The same run with what the readings say of its circumstances and choices, as far as nobody said that it was otherwise."""
        scales = [each.scale.said_by for name, each in self.readings.items() if name not in run.observed]
        return dataclasses.replace(run, observed=self.told | {**run.observed}, rests_on=tuple(dict.fromkeys((*run.rests_on, *scales))))

    # The three sorts of questions ---------------------------------------------------------------------

    def what_if(self, **set_to: str) -> Situation:
        """
        How it turns out if these are set and everything else is as it is known to be, or else as usual.  Anything can be set, also what a mechanism would decide otherwise; what acts on it then does not
        matter any more, and what it acts on follows.  It is the second step of Pearl's ladder::

            pouring.what_if(tilt_speed="fast").value_of("spilled")
        """
        do = self.values_from(set_to)
        known = {name: value for name, value in self.told.items() if name not in do}
        return self._situation({each: known.get(each, self.usual[each]) for each in self.equations.roots}, observed=known, do=do)

    def explain(self, **observed: str) -> list[Situation]:
        """
        Everything that may have been the case, given what was observed.  What nobody said anything about, also not in :attr:`readings`, is as usual, unless something unusual is needed to explain what was
        observed.  If different unusual things would each explain it, there is a situation for each, those with the fewest first, and of these the ones in
        which something unusual that was seen had a part.  Before acting, it says what to expect, given what
        is known so far.

        :return: Empty if the model cannot explain it.  Then a mechanism is wrong, or something that matters is missing.  :func:`~kr_systems.knowledge_systems.causal.comparing.compare` says which
        mechanism, and :meth:`CausalSystem.revise` has a model put it right.
        """
        seen = self.told | self.values_from(observed)
        found = [self._situation(context, observed=seen) for context in least_unusual(self.equations, self.usual, seen)]
        if len(found) > 1:  # stable, so the fewest still come first among those that make as much use of what was seen
            odd = {name for name, value in seen.items() if value != self.usual[name] and name in self.equations.roots}

            def needs(time: Situation) -> tuple[int, int]:
                causes = {fact.variable.name for failure in time.failures if failure.variable.name in seen for cause in time.causes_of(failure) for fact in cause.facts}
                return sum(self.usual[name] != value for name, value in time.context.items()), -len(odd & causes)

            found.sort(key=needs)
        return found

    def _situation(self, context: Mapping[str, str], observed: Mapping[str, str] | None = None, do: Mapping[str, str] | None = None) -> Situation:
        from kr_systems.knowledge_systems.causal.situations import Situation

        return Situation.of(self, context, observed or {}, do or {})

    @property
    def everything(self) -> list[Statement]:
        return [self, *self.variables, *self.mechanisms]

    def __str__(self) -> str:
        lines = [self.name]
        for each in self.variables:
            mark = f", wanted: {' or '.join(each.wanted)}" if each.is_outcome else ""
            if each.mechanism:
                lines.append(f"  {each} [{', '.join(each.values)}{mark}] <- {', '.join(map(str, each.causes))}: {each.mechanism.how}")
            else:
                lines.append(f"  {each} [{', '.join(each.values)}], {each.role}, usually {each.usual}")
        return "\n".join(lines)
