"""
What the coordinator works with.

Whatever is said, by a system, by the world or by the coordinator itself, is a
:class:`~kr_systems.knowledge_core.Statement`. So all of it can be asked for in one query, with who
said it and what observations say to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from kr_systems.knowledge_core import NOT_KNOWN, Evidence, Standing, Statement
from typing_extensions import TYPE_CHECKING, Any, Callable, Sequence

from kr_systems.coordinator_oo.structure import Doubted, Seen, Stated, Structure
from kr_systems.coordinator_oo.words import By, Grade, Says

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.experts import Expert
    from kr_systems.coordinator_oo.guarding import Bound
    from kr_systems.coordinator_oo.step import Step


# %% what is asked


@dataclass(eq=False, kw_only=True)
class Fact(Statement):
    """
    Something about the world, with how good it is.
    """

    words: str
    """
    A whole sentence.
    """

    holds: Any = True
    """
    Whether what the step needs is so: True, False or NOT_KNOWN.
    """

    grade: Grade = Grade.MEASURED
    """
    How good it is.
    """

    option: str | None = None
    """
    The option that it is about. None if it is about the step as a whole.
    """

    needs: str = ""
    """
    If it does not hold now, and another step can change that: what has to be done first.
    """

    what: Structure | None = None
    """
    The same as an object, without the name of the option. What was found out for one
    option is used for another one if the world says the same of both.
    """

    source: str = "the digital twin"
    """
    Who has looked.
    """

    said_by: str | None = None
    """
    The language model whose word it rests on, if any.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    @property
    def rules_out(self) -> bool:
        """
        Whether it rules out its option. Only what is measured now can, and only if
        nothing can be done about it.
        """
        return self.holds is False and self.grade is Grade.MEASURED and not self.needs

    @property
    def content(self) -> tuple[str | None, str, Any, str]:
        """
        All that can be otherwise once somebody looks again.
        """
        return self.option, self.words, self.holds, self.needs

    def to_structure(self) -> Seen | None:
        """
        :return: The fact as it is kept; none if it has no structure.
        """
        if self.what is None:
            return None
        return Seen(
            what=self.what,
            holds=self.holds if isinstance(self.holds, bool) else None,
            grade=str(self.grade),
            can_be_changed=bool(self.needs),
        )

    def __str__(self) -> str:
        """
        :return: The fact in words.
        """
        first = f"; first {self.needs}" if self.needs else ""
        return f"{self.words} ({self.grade}{first})"


@dataclass(eq=False, kw_only=True)
class Option:
    """
    One way of filling an open field.
    """

    name: str
    """
    What it is called in the step.
    """

    words: str = ""
    """
    What it is, for whoever does not know the name.
    """

    sort: str = ""
    """
    The sort of thing that it is, such as its class. What is worked out for one is used
    for another one of the same sort.
    """

    built_in: tuple[str, ...] = ()
    """
    The sorts of what is built into it.
    """

    thing: Any = None
    """
    The real thing, such as an annotation of the digital twin.
    """

    look: Callable[[], Sequence[Fact]] = tuple
    """
    Looks at the world anew, and says what the step needs to know of this option.
    """

    failed: list[str] = field(default_factory=list)
    """
    Why single tries of it failed. That says nothing about the option as such.
    """

    is_used_up: bool = False
    """
    Whether there is nothing left to try of it.
    """

    @property
    def description(self) -> str:
        """
        Its name, with what it is if that is known.
        """
        return f"{self.name}: {self.words}" if self.words else self.name

    def __str__(self) -> str:
        """
        :return: The option in words.
        """
        return self.name


@dataclass(eq=False, kw_only=True)
class Open:
    """
    Something that the action leaves open.
    """

    name: str
    """
    What the action calls it.
    """

    words: str
    """
    What it is for.
    """

    @property
    def description(self) -> str:
        """
        All that whoever decides on it has to know of it.
        """
        return f"{self.name}: {self.words}"


@dataclass(eq=False, kw_only=True)
class OpenChoice(Open):
    """
    One of several is to be chosen.
    """

    options: Sequence[Option]
    """
    What there is to choose from.
    """

    @property
    def description(self) -> str:
        """
        The name, the words, and what there is to choose from.
        """
        return f"{self.name} (one of {', '.join(map(str, self.options))}): {self.words}"


@dataclass(eq=False, kw_only=True)
class OpenNumber(Open):
    """
    A number is to be found, and the range is what the robot can do.
    """

    low: float
    """
    The lowest number that is possible.
    """

    high: float
    """
    The highest number that is possible.
    """

    usual: float
    """
    What is taken if nobody says anything.
    """

    unit: str
    """
    What it is measured in.
    """

    shown_by: str
    """
    The kind of observation that can tell whether a number was right, see
    :class:`Measure`.
    """

    careful_most: float | None = None
    """
    The largest number that is taken if a system broke that could have warned.
    """

    careful_least: float | None = None
    """
    The smallest number that is taken then.
    """

    @property
    def is_usually_careful(self) -> bool:
        """
        Whether the usual number is as careful as can be, so that nobody has to be asked
        for a more careful one.
        """
        is_known = self.careful_least is not None or self.careful_most is not None
        return is_known and self.more_careful(number=self.usual) == self.usual

    def more_careful(self, *, number: float) -> float:
        """
        :return: The nearest number that is all right if nobody can warn.
        """
        if self.careful_least is not None:
            number = max(number, self.careful_least)
        return number if self.careful_most is None else min(number, self.careful_most)

    @property
    def description(self) -> str:
        """
        The name, the words, and the range.
        """
        numbers = (
            f"from {self.low:g} to {self.high:g} {self.unit}, usually {self.usual:g}"
        )
        return f"{self.name} (a number {numbers}): {self.words}"


@dataclass(eq=False, kw_only=True)
class OpenWay(Open):
    """
    A way of doing it that can be added to the action or not, such as going slower
    towards the end. It is added if somebody asks for it, or warns of what it prevents.
    """

    numbers: Sequence[OpenNumber] = ()
    """
    What has to be known besides if it is added.
    """

    is_careful: bool = False
    """
    Whether it only ever keeps harm away, so that it is added if a system broke that
    could have warned.
    """

    @property
    def options(self) -> list[Option]:
        """
        With it and without it, as two options.
        """
        return [
            Option(name=self.name, words=self.words),
            Option(name=f"without: {self.name}", words="It is done as usual."),
        ]

    @property
    def description(self) -> str:
        """
        The name, the words, and which numbers it needs.
        """
        needed = ""
        if self.numbers:
            names = ", ".join(each.name for each in self.numbers)
            needed = f" If it is added, it needs {names}."
        return f"{self.name} (a way of doing it that is added or not): {self.words}{needed}"


@dataclass(eq=False, kw_only=True)
class WorldQuestion:
    """
    A question about the world that somebody has the answer to at once, without a
    language model.

    A model that would have to know something can pick one of these, and what it is
    about. It never writes one itself.
    """

    name: str
    """
    The question in a few words, such as ``how full it is``.
    """

    answered_by: str
    """
    What answers it, such as the name of a predicate. What is kept goes by that, so the
    words can change.
    """

    about: Sequence[str]
    """
    What it can be asked of: names of options, or roles of what takes part.
    """

    look: Callable[[str], Fact]
    """
    Answers it for one of these. The answer never rules anything out, since nobody has
    said that the step needs it to be one way or the other.
    """


@dataclass(frozen=True, kw_only=True)
class Picked:
    """
    A known question to the world, and what it is to be asked of.
    """

    question_name: str
    """
    The name of the question.
    """

    about: str
    """
    The option or role.
    """


@dataclass(eq=False, kw_only=True)
class LookedUp:
    """
    A question that a model has picked, with what the world says to it.
    """

    picked: Picked
    """
    The question, and what it was asked of.
    """

    said_by: str | None
    """
    The model that has picked it, now or in an earlier step. The answer itself is not
    its word.
    """

    fact: Fact
    """
    The answer.
    """


@dataclass(kw_only=True)
class Observation:
    """
    What was found when somebody looked at the world.
    """

    holds: Any
    """
    Whether it is so: True, False or NOT_KNOWN.
    """

    words: str
    """
    What was seen.
    """


@dataclass(eq=False, kw_only=True)
class Measure:
    """
    Something that can be looked up in the world after a step.
    """

    name: str
    """
    A sentence that is so or not, such as ``the jar stands on the place that was chosen
    for goal_pose``.
    """

    kind: str
    """
    What a source has to be able to show for it, such as ``place`` or ``force``.
    """

    look: Callable[[Step], Observation]
    """
    Looks it up.
    """

    what: Structure | None = None
    """
    The same as an object, such as that the object stands on the goal, whatever the
    object is called.
    """

    wanted: bool | None = None
    """
    Whether it has to be so after the step, if what is known of the action says that
    already. Then no model is asked about it. None if nothing says it.
    """


@dataclass(frozen=True, kw_only=True)
class Source:
    """
    Where an observation comes from.

    A run teaches only what could have gone wrong in it, so a source says what it can
    show. A physics simulation or a real robot is just another source, which shows more.
    """

    name: str
    """
    What it is called in the evidence.
    """

    shows: frozenset[str]
    """
    The kinds of measures that it can look up.
    """

    is_simulation: bool
    """
    Whether nothing can really break in it.
    """

    rests_on: tuple[str, ...] = ()
    """
    The language models whose estimates it was set up with, such as for a weight. What
    it shows says nothing about what they said.
    """

    def evidence(self, *, agrees: bool, what: str) -> Evidence:
        """
        :return: Something that it has shown.
        """
        return Evidence(
            agrees=agrees,
            what=what,
            source=self.name,
            is_simulation=self.is_simulation,
            rests_on=self.rests_on,
        )

    def __str__(self) -> str:
        """
        :return: The source in words.
        """
        return self.name


# %% what is said


@dataclass(eq=False, kw_only=True)
class Question:
    """
    What one system is asked for one step.
    """

    expert: Expert
    """
    The system that is asked.
    """

    topic: str
    """
    The name of the sort of question.
    """

    field: str
    """
    The open field that it is asked for.
    """

    words: str
    """
    The question in words.
    """

    is_added: bool = False
    """
    Whether the model had left it out, and it is asked because warnings always are.
    """

    answers: Sequence[Said] = ()
    """
    What the system said.
    """

    problem: str = ""
    """
    Why there is no answer, if there is none.
    """

    is_broken: bool = False
    """
    Whether the system broke when it was asked last, so that it may have more to say.
    """

    def __str__(self) -> str:
        """
        :return: The question in words.
        """
        return f"to {self.expert.name}, for {self.field}: {self.words}"


@dataclass(eq=False, kw_only=True)
class Value(Statement):
    """
    What somebody takes a property of a thing to be, and where that is from.

    A system often only hands on what it was told, so if it turns out wrong, this says
    who said it first.
    """

    thing: str
    """
    The name of the thing.
    """

    kind: str
    """
    The class of the thing.
    """

    property_name: str
    """
    The property, such as ``fill_level``.
    """

    value: Any
    """
    None if there is no number or word for it.
    """

    source: str
    """
    The name of the system that says so, or what else it is from, such as a note or the
    plan.
    """

    is_a_fact: bool = False
    """
    Whether it is from the world or the plan, and not from a system.
    """

    got_from: Sequence[Value] = ()
    """
    What it was taken over from, or follows from.
    """

    said_by: str | None = None
    """
    The language model whose word it rests on, if any.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    @property
    def origins(self) -> list[Value]:
        """
        Where it is from in the first place.
        """
        if not self.got_from:
            return [self]
        found = (origin for each in self.got_from for origin in each.origins)
        return [*{id(origin): origin for origin in found}.values()]

    @property
    def passed_on_by(self) -> list[str]:
        """
        The systems that it went through, the last one first.
        """
        if not self.got_from:
            return []
        before = (name for each in self.got_from for name in each.passed_on_by)
        return [*dict.fromkeys([self.source, *before])]

    @property
    def source_in_general(self) -> str:
        """
        The source without the name of the thing, so that one note says something about
        the next.
        """
        return self.source.replace(f" {self.thing}", " a thing")

    @property
    def sort_of_question(self) -> str:
        """
        The sort of question that it answers, for which trust is learned.
        """
        return f"{self.property_name} of a {self.kind}"

    def agrees_with(self, *, measured: Any, tolerance: float = 0.1) -> bool:
        """
        :param measured: The value that somebody else has for it.
        :param tolerance: The part of the value from which on a difference counts. What
            is only measured a little otherwise is no mistake.
        :return: Whether both are the same.
        """
        numbers = isinstance(self.value, int | float) and isinstance(
            measured, int | float
        )
        if numbers and not isinstance(self.value, bool):
            return math.isclose(
                self.value, measured, rel_tol=tolerance, abs_tol=tolerance / 5
            )
        return self.value == measured

    def __str__(self) -> str:
        """
        :return: The value in words.
        """
        others = (each.source for each in self.origins if each is not self)
        whose = ", which has it from ".join([self.source, *others])
        what = f"{self.property_name.replace('_', ' ')} of {self.thing}"
        if self.value is not None:
            what += (
                f" is {self.value:g}"
                if isinstance(self.value, float)
                else f" is {self.value}"
            )
        return f"{what} ({whose})"


@dataclass(eq=False, kw_only=True)
class Measured:
    """
    What was found out about a property while something was done.
    """

    thing: str
    """
    The name of the thing.
    """

    property_name: str
    """
    The property, such as ``fill_level``.
    """

    value: Any
    """
    What it was.
    """

    how: str
    """
    What it was seen by, in words.
    """


@dataclass(kw_only=True)
class CheckedValue:
    """
    A value that somebody went by, held against what was measured.
    """

    value: Value
    """
    What was said.
    """

    measured: Measured
    """
    What was found out.
    """

    agrees: bool
    """
    Whether both are the same.
    """


@dataclass(eq=False, kw_only=True)
class Said(Statement):
    """
    What a system answered.

    It hands through what the system said and changes nothing of it: who said it, and
    what is known for and against it, are looked up there.
    """

    words: str
    """
    The statement in words.
    """

    expert: Expert
    """
    The system that said it.
    """

    original: Statement | None = None
    """
    The statement of the system itself.
    """

    what: Structure | None = None
    """
    What it says, in the structure that the system has for it, with roles in the place
    of names. This is what is kept. Without it, it is read anew in every step.
    """

    option: str | None = None
    """
    The option that it is about, if the system itself names it.
    """

    says: Says | None = None
    """
    What it means for that option, if the system itself says so. Otherwise a language
    model reads it.
    """

    rank: int = 0
    """
    If the system itself puts options in an order: 0 for the first. Only it can compare
    its own.
    """

    is_makeshift: bool = False
    """
    Whether the system itself calls it a way out or a guess. Then it is heard, and does
    not settle anything by itself.
    """

    is_whatever_is_taken: bool = False
    """
    Whether the system says that it holds whatever is chosen, such as what else stands
    around. Then it is about how something is done, and never about an option.
    """

    is_unseen: bool = False
    """
    Whether it warns of something that takes a state which nobody has seen, such as
    being hot. Then it is weighed, and rules nothing out.
    """

    went_by: Value | None = None
    """
    If it turned out wrong because of a value that it rests on: that value.
    """

    @property
    def said_by(self) -> str | None:
        """
        The language model whose word it rests on, if any.
        """
        return self.original.said_by if self.original is not None else None

    @property
    def evidence(self) -> Sequence[Evidence]:
        """
        What was seen for it and against it.
        """
        return self.original.evidence if self.original is not None else ()

    @property
    def is_hypothesis(self) -> bool:
        """
        Whether the system itself calls it a hypothesis.
        """
        return self.original.is_hypothesis if self.original is not None else False

    @property
    def is_guess(self) -> bool:
        """
        Whether it is a way out, or rests on the word of a language model that no
        observation has agreed with yet.

        A guess is weighed with the rest, and settles nothing by itself.
        """
        is_only_claimed = (
            self.said_by is not None and self.standing is not Standing.AGREED
        )
        return self.is_makeshift or is_only_claimed

    @property
    def content(self) -> tuple[str, str | None, Says | None, int]:
        """
        All that can be otherwise once the system is asked again.
        """
        return self.words, self.option, self.says, self.rank

    @property
    def what_is_kept(self) -> Structure | None:
        """
        What was said, in the structure of its system. None if it has none, and then it
        cannot be kept.
        """
        if self.what is not None and self.standing in (
            Standing.DISAGREED,
            Standing.MIXED,
        ):
            return Doubted(what=self.what)
        return self.what

    @property
    def description(self) -> str:
        """
        The statement as a model sees it, with what observations say to it. So an answer
        that rested on it is not used again once that changes.
        """
        if self.is_whatever_is_taken:
            return f"{self} [so whatever is chosen: it is about no option]"
        if self.evidence:
            return f"{self} [{self.standing} by observations]"
        if self.option and self.is_guess and self.said_by:
            return f"{self} [only {self.said_by} says so, and nobody has looked]"
        return str(self)

    def to_structure(self) -> Stated | None:
        """
        :return: The statement with how good it is now; none if it has no structure.
        """
        if self.what is None:
            return None
        return Stated(
            system=self.expert.name,
            what=self.what,
            standing=str(self.standing),
            is_guess=self.is_guess,
        )

    def __str__(self) -> str:
        """
        :return: The said in words.
        """
        return f"{self.expert.name}: {self.words}"


@dataclass(eq=False, kw_only=True)
class Reading(Statement):
    """
    What something that was said means for this step.
    """

    said: Said
    """
    What was said.
    """

    about: str
    """
    The name of an option, or of a number that is open.
    """

    says: Says
    """
    What it means for that.
    """

    cannot_be_undone: bool = False
    """
    Whether the damage that it warns of cannot be undone.
    """

    is_certain: bool = True
    """
    Whether that comes from taking this option. A danger that is there with every
    option, or that can be kept away by doing it with care, is not.
    """

    would_show: str | None = None
    """
    The measure that would tell whether it was right.
    """

    because: str = ""
    """
    The reason, in a sentence.
    """

    said_by: str | None = None
    """
    The model that read it. None if the system itself said it so.
    """

    is_known: bool = False
    """
    Whether it was read in an earlier step, and nobody was asked now.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    @property
    def expert(self) -> Expert:
        """
        The system that said what was read.
        """
        return self.said.expert

    def __str__(self) -> str:
        """
        :return: The reading in words.
        """
        return f"{self.says} {self.about}: {self.said}"


@dataclass(kw_only=True)
class ShownReading:
    """
    A reading for or against what was done, once it can be told whether it was right.
    """

    reading: Reading
    """
    What spoke for it or against it.
    """

    is_met: bool
    """
    Whether the thing that would show it came out as wanted.
    """

    @property
    def was_right(self) -> bool:
        """
        Whether it came out as the reading said.
        """
        return self.is_met is (self.reading.says is Says.FOR)


@dataclass(eq=False, kw_only=True)
class Expected(Statement):
    """
    What was written down before the step, as what it has to lead to.
    """

    measure: Measure
    """
    What will be looked up.
    """

    wanted: bool
    """
    Whether it has to be so, or must not be so.
    """

    because: str
    """
    The reason, in a sentence.
    """

    said_by: str | None = None
    """
    The language model that said so.
    """

    found: Any = NOT_KNOWN
    """
    Whether it was so afterwards.
    """

    seen: str = "nobody has looked"
    """
    What was seen, in words.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    @property
    def is_hypothesis(self) -> bool:
        """
        Always, since it is about something that has not happened yet.
        """
        return True

    @property
    def is_met(self) -> Any:
        """
        Whether it came out as wanted: True, False or NOT_KNOWN.
        """
        return self.found if self.found is NOT_KNOWN else self.found is self.wanted

    def __str__(self) -> str:
        """
        :return: The expected in words.
        """
        return f"{'' if self.wanted else 'not: '}{self.measure.name}"


@dataclass(eq=False, kw_only=True)
class Decision(Statement):
    """
    What was decided for one open field, by what, and what it rests on.
    """

    step: Step
    """
    The step that it belongs to.
    """

    field: str
    """
    The open field that it is about.
    """

    chosen: Option | None = None
    """
    For a choice, the option.
    """

    number: float | None = None
    """
    For a number, the number.
    """

    is_added: bool | None = None
    """
    For a way of doing it, whether it is added.
    """

    settled_by: By
    """
    What settled it.
    """

    because: str
    """
    The reason, in words.
    """

    rests_on: list[Statement] = field(default_factory=list)
    """
    The readings and facts that it follows from.
    """

    left_out: dict[str, list[Statement]] = field(default_factory=dict)
    """
    The options that were ruled out, and by what.
    """

    overruled: list[Reading] = field(default_factory=list)
    """
    What spoke against it, and did not count more.
    """

    earlier: Decision | None = None
    """
    What was decided before, if this replaces it.
    """

    beside: list[Bound] = field(default_factory=list)
    """
    What was worked out about it, whether it changed anything or not.
    """

    unsure_because: str = ""
    """
    Which system broke that could have warned of it, if one did.
    """

    is_first_choice: bool = True
    """
    Whether it is what the expert would have liked most, whatever the world allows.
    """

    reached_the_action: bool | None = None
    """
    Whether it stood in the action that ran. None as long as nobody has looked.
    """

    said_by: str | None = None
    """
    The model whose word it rests on, if it was settled by reasoning.
    """

    is_known: bool = False
    """
    Whether it was worked out in an earlier step that was similar, and nobody was asked
    now.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    @property
    def value(self) -> Any:
        """
        What was decided: whether a way is added, a number, or the name of an option.
        """
        if self.is_added is not None:
            return self.is_added
        return self.number if self.chosen is None else self.chosen.name

    @property
    def is_made(self) -> bool:
        """
        Whether anything was decided.
        """
        return self.value is not None

    @property
    def is_risk_known(self) -> bool:
        """
        Whether anybody could tell if it may do harm.
        """
        return self.settled_by is not By.NOBODY and not self.unsure_because

    @property
    def readings(self) -> list[Reading]:
        """
        Everything that was read for this field.
        """
        names = self.step.readable_names(field_name=self.field)
        return [each for each in self.step.readings if each.about in names]

    def has_only_become_possible(self, *, changed: Sequence[Fact]) -> bool:
        """
        Whoever wanted something once does not have to say so again only because it is
        possible now, such as once its door is open.

        :param changed: The facts that are not as they were when this was decided.
        :return: Whether all of them speak for the option that was chosen.
        """
        return self.chosen is not None and all(
            fact.option == self.chosen.name and fact.holds is True for fact in changed
        )

    def __str__(self) -> str:
        """
        :return: The decision in words.
        """
        value = "nothing" if self.value is None else self.value
        if self.is_added is not None:
            value = "added" if self.is_added else "not added"
        return f"{self.field}: {value}, settled by {self.settled_by}, because {self.because}"
