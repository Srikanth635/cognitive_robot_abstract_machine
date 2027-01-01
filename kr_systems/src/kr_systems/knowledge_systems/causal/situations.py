"""One particular time: what was the case, what of it caused what, and what should have been done otherwise."""

from __future__ import annotations

import dataclasses
import itertools
import math
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property

from kr_systems import NOT_KNOWN, Evidence, NotKnown, Statement

from kr_systems.knowledge_systems.causal.causal_model import CausalModel, CausalVariable, Mechanism
from kr_systems.knowledge_systems.causal.equations import MOST_CONTEXTS, actual_causes, distance
from kr_systems.knowledge_systems.causal.runs import how_it_went, readable, success_of
from kr_systems.knowledge_systems.causal.words import CausalError, Known, Role


@dataclass(eq=False, kw_only=True)
class Fact(Statement):
    """That a variable has a value in a situation.  What was observed or set is no hypothesis, and everything else is one."""

    variable: CausalVariable
    value: str
    known: Known
    situation: Situation = field(repr=False)
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @property
    def is_unusual(self) -> bool:
        return self.value != self.variable.usual

    @property
    def is_wanted(self) -> bool | None:
        """Whether it would be a success, also if it only follows from the model and nobody saw it, see :attr:`known`.  None if nobody cares."""
        return self.value in self.variable.wanted if self.variable.is_outcome else None

    @property
    def causes(self) -> list[ActualCause]:
        """What caused it.  See :meth:`Situation.causes_of`."""
        return self.situation.causes_of(self)

    def __str__(self) -> str:
        return f"{self.variable} is {self.value}"


@dataclass(eq=False, kw_only=True)
class ActualCause(Statement):
    """
    Something that caused something else this time, by the modified definition of Halpern (2015): had it been otherwise, with some other facts held as they were, the effect would
    have been different.  Several facts are one cause together if none of them makes a difference without the others.
    """

    facts: list[Fact]
    effect: Fact
    instead: dict[str, str]
    """The values with which it would have come out differently."""
    held: list[Fact]
    """What was held as it really was.  Usually nothing.  It is needed if something else stood by to bring about the same."""
    would_be: str
    """How the effect would have been then."""
    by: list[Mechanism]
    """The mechanisms by which it came about, from the cause to the effect."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @property
    def is_unusual(self) -> bool:
        """Whether something about it was not as usual.  People name such causes first (Halpern and Hitchcock 2015)."""
        return any(each.is_unusual for each in self.facts)

    @property
    def why(self) -> str:
        """The mechanisms in words."""
        return "; ".join(each.how for each in self.by)

    def __str__(self) -> str:
        instead = " and ".join(self.instead.values())
        held = f" (with {', '.join(map(str, self.held))} all the same)" if self.held else ""
        return f"{' and '.join(map(str, self.facts))}, so {self.effect}. With {instead} it would be {self.would_be}{held}. {self.why}"


@dataclass(eq=False, kw_only=True)
class Change(Statement):
    """Something that whoever acts could do otherwise, and what would come of it."""

    settings: dict[str, str]
    """The new values of variables that can be chosen."""
    before: Situation = field(repr=False)
    after: Situation = field(repr=False)
    """The same situation with these values, which is a counterfactual."""
    said_by: str | None = None

    @property
    def variables(self) -> list[CausalVariable]:
        return [self.before.model.variable(each) for each in self.settings]

    @property
    def evidence(self) -> list[Evidence]:
        """The runs in which it was done like this, and what is known of the rest was not otherwise.  A run agrees if it went as well, or as badly, as is said here."""
        return self._evidence

    @cached_property
    def _evidence(self) -> list[Evidence]:
        model, then = self.before.model, self.after.values
        outcomes = {each.name: each.wanted for each in model.outcomes}
        found = []
        for run in model.runs:
            seen = readable(model.equations, run.observed)
            if any(seen.get(name) != value for name, value in self.settings.items()) or any(then[each] != seen[each] for each in model.equations.roots if each in seen):
                continue
            if (went := how_it_went(run, seen, outcomes)) is None or (not self.is_enough and success_of(seen, outcomes) is None):
                continue  # what nobody saw may have gone wrong as it is said here
            found.append(went if self.is_enough else dataclasses.replace(went, agrees=not went.agrees))
        return found

    @property
    def is_safe(self) -> bool:
        """Whether every outcome is as wanted then, also if what nobody has seen is not as usual."""
        return self.after.is_safe

    @property
    def is_enough(self) -> bool:
        """Whether every outcome is as wanted then."""
        return self.after.is_success

    @property
    def distance(self) -> int:
        """How far the new values are from the old ones, in steps."""
        return distance(self.before.model.equations, self.before.values, self.settings)

    def prevents(self, effect: Fact) -> bool:
        """Whether that would not have been so.  An outcome that is not as wanted is only prevented if it is as wanted then, and not if it is bad in another way."""
        if effect.is_wanted is False:
            return self.after.value_of(effect.variable.name) in effect.variable.wanted
        return self.after.value_of(effect.variable.name) != effect.value

    def __str__(self) -> str:
        return " and ".join(f"{name}: {value} instead of {self.before.values[name]}" for name, value in self.settings.items())


@dataclass(eq=False, kw_only=True)
class OpenQuestion(Statement):
    """Something that nobody has said, and that would make it go wrong if it were not as usual.  So it is worth finding out first."""

    fact: Fact
    """What is only assumed."""
    if_it_is: str
    """The value with which it goes wrong."""
    then: Situation = field(repr=False)
    """The same time with that."""
    together_with: dict[str, str] = field(default_factory=dict)
    """What else would have to be otherwise than assumed for it to go wrong.  Usually nothing."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    def __str__(self) -> str:
        also = "".join(f" and {name} is {value}" for name, value in self.together_with.items())
        return f"Is {self.fact.variable} really {self.fact.value}? If it is {self.if_it_is}{also}, {' and '.join(map(str, self.then.failures))}"


@dataclass(eq=False, kw_only=True)
class Situation(Statement):
    """
    One particular time that it happens, with a value for every variable::

        [spilled] = pouring.explain(fill_level="full", spilled="yes")
        spilled.causes_of("spilled")                 # why did it?
        spilled.had(tilt_speed="slow")               # what if it had been tilted slowly, and all else the same?
        spilled.remedies                             # what to do otherwise next time?
    """

    model: CausalModel
    values: dict[str, str]
    context: dict[str, str] = field(repr=False)
    """The values that were decided outside of the model."""
    do: dict[str, str] = field(default_factory=dict)
    """What was set from outside."""
    observed: dict[str, str] = field(default_factory=dict, repr=False)
    really: Situation | None = field(default=None, repr=False)
    """What really happened, if this is the same time with something done otherwise.  What was seen of it still says what can have been the case."""
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list, repr=False)

    @classmethod
    def of(
        cls, model: CausalModel, context: Mapping[str, str], observed: Mapping[str, str], do: Mapping[str, str], really: Situation | None = None
    ) -> typing.Self:
        return cls(
            model=model, values=model.equations.solve(context, do), context=dict(context), do=dict(do), observed=dict(observed), really=really, said_by=model.said_by
        )  # fmt: skip

    @cached_property
    def facts(self) -> list[Fact]:
        """In the order of the model, so causes come before their effects."""
        return [self._fact(each) for each in self.model.variables]

    def _fact(self, variable: CausalVariable) -> Fact:
        if variable.name in self.do:
            known = Known.SET
        elif variable.name in self.observed:
            known = Known.OBSERVED
        else:
            known = Known.FOLLOWS if variable.mechanism else Known.ASSUMED
        said_by = None if known in (Known.SET, Known.OBSERVED) else self.said_by
        return Fact(variable=variable, value=self.values[variable.name], known=known, situation=self, said_by=said_by)

    def fact(self, name: str) -> Fact:
        wanted = self.model.variable(name)
        return next(each for each in self.facts if each.variable is wanted)

    def value_of(self, name: str) -> str:
        return self.values[self.model.variable(name).name]

    @property
    def failures(self) -> list[Fact]:
        """The outcomes that are not as wanted."""
        return [each for each in self.facts if each.is_wanted is False]

    @property
    def is_success(self) -> bool:
        """Whether every outcome is as wanted as far as the model can tell.  It is what to expect, and not what anybody saw, see :attr:`went_well`."""
        return not self.failures

    @property
    def went_well(self) -> bool | NotKnown:
        """Whether it was seen to go well.  One bad outcome is enough for no, and yes needs all of them to be seen."""
        went_well = success_of(self.observed, {each.name: each.wanted for each in self.model.outcomes})
        return NOT_KNOWN if went_well is None else went_well

    @property
    def unseen_outcomes(self) -> list[Fact]:
        """The outcomes that nobody looked at, with what the model expects of them."""
        return [each for each in self.facts if each.variable.is_outcome and each.known is not Known.OBSERVED]

    # Why ----------------------------------------------------------------------------------------------

    def causes_of(self, effect: Fact | str) -> list[ActualCause]:
        """
        What caused a fact this time, also by way of others.  What is unusual comes first.  An effect also has ordinary causes, such as that the carton is open, and those are told too.

        If an outcome is not as wanted, this says why it is so rather than as wanted.  Why only little was spilled and not much is another question.
        """
        fact = self.fact(effect) if isinstance(effect, str) else effect
        if fact.situation is not self:
            raise CausalError(f"{fact} is not of this situation.")
        if fact.variable.name not in self._causes:
            self._causes[fact.variable.name] = self._find_causes(fact)
        return self._causes[fact.variable.name]

    @cached_property
    def _causes(self) -> dict[str, list[ActualCause]]:
        return {}

    def _find_causes(self, effect: Fact) -> list[ActualCause]:
        # what was set from outside has no causes in the model any more, so its equation is gone
        equations = self.model.equations
        kept = {name: each for name, each in equations.equations.items() if name not in self.do}
        name = effect.variable.name
        if name not in kept:
            return []
        equations = type(equations)(values=equations.values, equations=kept)
        found = []
        rather_than = effect.variable.wanted if effect.is_wanted is False else None
        for some, witness in actual_causes(equations, self.values, name, equations.ancestors(name), self.model.usual, rather_than).items():
            way = {each for one in some for each in equations.between(one, name)} | {name}
            by = [each for each in equations.order if each in way and witness.would_be[each] != self.values[each]]
            found.append(
                ActualCause(
                    facts=[self.fact(each) for each in some],
                    effect=effect,
                    instead=witness.instead,
                    held=[self.fact(each) for each in witness.held],
                    would_be=witness.would_be[name],
                    by=[self.model.variable(each).mechanism for each in by],
                    said_by=self.said_by,
                )
            )
        return sorted(found, key=lambda each: (not each.is_unusual, len(each.facts)))

    # What if ------------------------------------------------------------------------------------------

    def had(self, **set_to: str) -> Situation:
        """
        The same time again, with these set otherwise and everything else as it was.  It is the third step of Pearl's ladder: the context stays the one that explains what really
        happened, and only then something is changed.
        """
        do = {**self.do, **self.model.values_from(set_to)}
        return Situation.of(self.model, self.context, self._seen_before, do, really=self.really or self)

    @property
    def _seen_before(self) -> dict[str, str]:
        """What was observed of how it began.  That stays so, whatever is done otherwise.  What followed may not."""
        return {name: value for name, value in self.observed.items() if name in self.model.equations.roots}

    # What nobody knows --------------------------------------------------------------------------------

    @cached_property
    def _unseen(self) -> list[Fact]:
        """What is given, and only assumed to be as it is."""
        return [each for each in self.facts if each.variable.role is Role.GIVEN and each.known is Known.ASSUMED]

    def _if(self, setting: Mapping[str, str]) -> Situation:
        return Situation.of(self.model, {**self.context, **setting}, self.observed, self.do, really=self.really)

    def _can_be(self, setting: Mapping[str, str]) -> bool:
        """Whether something that nobody has seen can be so, given everything that was seen."""
        real = self.really or self
        then = self.model.equations.solve({**real.context, **setting}, real.do)
        return all(then[name] == value for name, value in real.observed.items())

    def _possible(self, names: Iterable[str]) -> Iterator[dict[str, str]]:
        """Every combination of values of what nobody has seen that fits what was seen."""
        return (each for each in self.model.equations.settings(names) if self._can_be(each))

    @cached_property
    def open_questions(self) -> list[OpenQuestion]:
        """
        What is worth finding out before acting: everything that is only assumed, and with which it would go wrong, or go wrong in another way, if it were otherwise.  If it takes
        two or three things together, each of them is asked about.  What cannot be so given what was seen is no question.
        """
        found: dict[tuple[str, str], OpenQuestion] = {}
        harmful: list[dict[str, str]] = []
        failed = {(each.variable.name, each.value) for each in self.failures}
        unseen = {each.variable.name: each for each in self._unseen}
        for size in (1, 2, 3):
            for some in itertools.combinations(unseen, size):
                for setting in self._possible(some):
                    if any(unseen[name].value == value for name, value in setting.items()) or any(each.items() <= setting.items() for each in harmful):
                        continue
                    then = self._if(setting)
                    if not {(each.variable.name, each.value) for each in then.failures} - failed:
                        continue
                    harmful.append(setting)
                    for name, value in setting.items():
                        others = {other: is_then for other, is_then in setting.items() if other != name}
                        found.setdefault(
                            (name, value), OpenQuestion(fact=unseen[name], if_it_is=value, then=then, together_with=others, said_by=self.said_by)
                        )  # fmt: skip
        return [*found.values()]

    @cached_property
    def is_safe(self) -> bool:
        """
        Whether every outcome is as wanted whatever nobody has seen, and not only if that is as usual.  What is known and chosen is a sufficient reason for the success then
        (Beckers 2022).  If there are too many cases, up to three things are otherwise than usual at once.
        """
        if not self.is_success:
            return False
        names = [each.variable.name for each in self._unseen]
        equations = self.model.equations
        if math.prod(len(equations.values[each]) for each in names) <= MOST_CONTEXTS:
            return all(self._if(setting).is_success for setting in self._possible(names))
        return all(self._if(setting).is_success for size in (1, 2, 3) for some in itertools.combinations(names, size) for setting in self._possible(some))

    # What to do -----------------------------------------------------------------------------------------

    def change(self, **settings: str) -> Change:
        """:raises CausalError: if something of it cannot be chosen by whoever acts."""
        values = self.model.values_from(settings)
        if fixed := [each for each in values if self.model.variable(each) not in self.model.choices]:
            raise CausalError(f"Whoever acts cannot choose {', '.join(fixed)}.")
        return Change(settings=values, before=self, after=self.had(**values), said_by=self.said_by)

    @cached_property
    def changes(self) -> list[Change]:
        """Every single thing that could be done otherwise, whether it helps or not, as the domain of a variable."""
        return [self.change(**{each.name: value}) for each in self.model.choices for value in each.values if value != self.values[each.name]]

    @cached_property
    def remedies(self) -> list[Change]:
        """
        What to do otherwise so that every outcome is as wanted: the fewest changes that are enough, and of these the smallest first (Diehl and Ramirez-Amaro 2022).  What has
        failed more often than not in the runs so far comes last, whatever the model says.  Empty if nothing went wrong, or no three changes that can be chosen help.
        """
        return [] if self.is_success else self._fewest(lambda change: change.is_enough)

    @cached_property
    def safe_changes(self) -> list[Change]:
        """What to do otherwise so that every outcome is as wanted whatever nobody has seen.  Empty if it is safe already, or nothing makes it so.  Then ask :attr:`open_questions`."""
        return [] if self.is_safe else self._fewest(lambda change: change.is_safe)

    def _fewest(self, does: Callable[[Change], bool]) -> list[Change]:
        found: list[Change] = []
        names = [each.name for each in self.model.choices]
        for size in range(1, min(len(names), 3) + 1):
            for some in itertools.combinations(names, size):
                for setting in self.model.equations.settings(some):
                    if all(setting[each] != self.values[each] for each in some) and does(change := self.change(**setting)):
                        found.append(change)
            if found:
                break
        return sorted(found, key=lambda each: (_failed_more_often(each), each.distance))

    @property
    def everything(self) -> list[Statement]:
        return [self, *self.facts]

    def __str__(self) -> str:
        return "\n".join([self.model.name, *(f"  {each} ({each.known})" for each in self.facts)])


def _failed_more_often(change: Change) -> bool:
    went = [each.agrees == change.is_enough for each in change.evidence]
    return went.count(False) > went.count(True)
