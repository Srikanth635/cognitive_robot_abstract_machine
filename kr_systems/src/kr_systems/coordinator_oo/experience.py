"""
What the coordinator has worked out and seen in earlier steps, for later ones that are
similar and not only for the very same.

It is kept as objects that are linked to each other, see
:mod:`~kr_systems.coordinator_oo.structure`. A :class:`KnownMeaning` is linked to the situation that
it was found out in, to what was said, in the structure of the system that said it, and
to the option, number or way that it means something for. It is found again by going along
these links and comparing what is there, part by part. No sentence is compared with
another one. Where a language model gave a reason, that is kept as a note for people.

It is used again piece by piece. If one of twenty statements is new, only that one is
read, and if one more vessel stands there, the statements are only held against that.

Three things stay apart, and can be asked for in EQL:

* what a language model said, which has ``said_by`` and stays a hypothesis,
* how often it was used, and what runs say to it, which is its ``evidence``,
* what no run could show. A simulation without forces says nothing about whether a speed
  was right, however often it went well.

Something that turned out wrong is not used again.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import json
import math
import re
from abc import ABC
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_core import Evidence, Learned, Standing, Statement
from krrood.patterns.classproperty import classproperty
from krrood.utils import recursive_subclasses
from typing_extensions import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)

from kr_systems.coordinator_oo.exceptions import CoordinatorError, LinkedStructureMissing
from kr_systems.coordinator_oo.structure import (
    AskedOfWorld,
    CanBeAsked,
    Decided,
    HasToBe,
    NumberTarget,
    ReliedOn,
    Responsible,
    Nature,
    Situation,
    Structure,
    Target,
    ToAsk,
    WentWrong,
    in_order,
    is_near,
    nature_told_by,
    linked_structures,
    note,
    rounded,
)
from kr_systems.coordinator_oo.words import Ended, Mistake, Rather, Requirement, Says

if TYPE_CHECKING:
    from kr_systems.knowledge_core import Claim, Surprise

    from kr_systems.coordinator_oo.failing import Cause
    from kr_systems.coordinator_oo.parts import (
        CheckedValue,
        Decision,
        Reading,
        Said,
        Source,
        Value,
    )
    from kr_systems.coordinator_oo.step import Step


def generalized(text: str, names: Mapping[str, str]) -> str:
    """
    A name can be said with blanks too, such as "oat drink" for ``oat_drink``.

    :param names: By name, what it stands for in general.
    :return: For notes, and for the task: the same with roles in the place of names.
    """
    if not names:
        return text
    roles = {name.replace("_", " "): role for name, role in names.items()} | dict(names)
    pattern = "|".join(re.escape(each) for each in sorted(roles, key=len, reverse=True))
    text = re.sub(
        rf"(?<![\w-])(?:{pattern})(?![\w-])", lambda found: roles[found[0]], text
    )
    for role in {*roles.values()}:
        listed = rf"{re.escape(role)}(?:, {re.escape(role)})+"
        text = re.sub(listed, lambda _, role=role: role, text)
    return text


def _whatever_went_wrong(situation: Situation) -> Situation:
    """
    :return: The same sort of step without how earlier ones failed, so that one more
        failure does not make it another.
    """
    return dataclasses.replace(situation, went_wrong_before=())


# %% what is kept, as objects to ask for


class SortOfKnowledge(enum.StrEnum):
    """
    The parts of the file that experience is kept in.
    """

    OBJECTS = "objects"
    """
    Every structure once, whoever is linked to it.
    """

    PLANS = "plans"
    MEANINGS = "meanings"
    NOTHING_TO_MIND = "nothing to mind"
    NUMBERS = "numbers"
    CHOICES = "choices"
    ANSWERS = "answers"
    ENDINGS = "endings"
    CHECKS = "checks"
    GAPS = "what nobody has thought of"
    SIZES = "what was measured"
    FAILURES = "what did not work"
    """
    Files from before it was kept do not have it, nor the two before it.
    """


@dataclass(eq=False, kw_only=True)
class Known(Statement, ABC):
    """
    Something that was found out in an earlier step.
    """

    said_by: str | None = None
    """
    The language model that said it.

    None if nobody had to be asked.
    """

    also_said_by: tuple[str, ...] = ()
    """
    Other language models that said the same when they were asked anew.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    used: int = 0
    """
    In how many steps it has been used since.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge | None:
        """
        The part of the file that such things are kept in.
        """
        return None

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The names of the fields that it is found by.

        There is one of it for each.
        """
        return ()

    @classproperty
    def kept_by(cls) -> tuple[str, ...]:
        """
        The names of the fields that tell it from others in the file.
        """
        return cls.found_by

    @classproperty
    def fixed_words(cls) -> dict[str, type[enum.StrEnum]]:
        """
        By name, the fields that hold a word from a fixed list.
        """
        return {}

    @property
    def links(self) -> list[tuple[str, Structure]]:
        """
        What it is linked to, with the name of the link.
        """
        names = (each.name for each in dataclasses.fields(self))
        return linked_structures({name: vars(self)[name] for name in names})

    @property
    def found_with(self) -> tuple[Any, ...]:
        """
        What stands in the fields that it is found by.
        """
        return tuple(vars(self)[name] for name in self.found_by)

    def says_the_same(self, *, other: Self) -> bool:
        """
        :param other: Something of the same sort that was found by the same links.
        :return: Whether both say the same. Unless a sort can tell, they do not.
        """
        return False

    def note_who_agreed(self, *, earlier: Self) -> None:
        """
        Remembers which other models had said the same. The same one saying it again
        makes nothing surer.

        :param earlier: What this one takes the place of.
        """
        if self.says_the_same(other=earlier):
            others = (*self.also_said_by, *earlier.also_said_by, earlier.said_by)
            named = dict.fromkeys(each for each in others if each and each != self.said_by)
            self.also_said_by = tuple(named)

    @property
    def turned_out_wrong(self) -> bool:
        """
        Whether everything that counts among what was seen speaks against it.
        """
        return self.standing is Standing.DISAGREED

    @property
    def storage_key(self) -> str:
        """
        The key in the file: the same for whatever is found by the same links.
        """

        def write(value: Any) -> Any:
            """
            :return: What a field holds, with keys in the place of structures.
            """
            if isinstance(value, tuple):
                return [each.key for each in value]
            return value.key if isinstance(value, Structure) else value

        links = [write(vars(self)[name]) for name in self.kept_by]
        written = json.dumps(links, ensure_ascii=False)
        return hashlib.sha256(written.encode()).hexdigest()[:16]

    def to_data(self) -> dict[str, Any]:
        """
        :return: All fields as data for a file, with links in the place of structures.
        """

        def write(value: Any) -> Any:
            """
            :return: What a field holds, as data.
            """
            if isinstance(value, Structure):
                return {"link": value.key}
            if isinstance(value, Evidence):
                return vars(value)
            if isinstance(value, tuple | list):
                return [write(each) for each in value]
            return str(value) if isinstance(value, enum.StrEnum) else value

        names = (each.name for each in dataclasses.fields(self))
        return {name: write(vars(self)[name]) for name in names}

    @classmethod
    def from_data(
        cls, *, data: Mapping[str, Any], find_node: Callable[[str], Structure]
    ) -> Known:
        """
        :param data: What :meth:`to_data` has made.
        :param find_node: Gives the structure with a key.
        :return: The same as an object.
        """

        def read(value: Any) -> Any:
            """
            :return: What a field held.
            """
            if isinstance(value, Mapping):
                return find_node(value["link"])
            return tuple(map(read, value)) if isinstance(value, list) else value

        found = {
            name: read(value) for name, value in data.items() if name != "evidence"
        }
        for name, words in cls.fixed_words.items():
            if found.get(name) is not None:
                found[name] = words(found[name])
        evidence = [
            Evidence(**each | {"rests_on": tuple(each.get("rests_on", ()))})
            for each in data.get("evidence", ())
        ]
        return cls(**found, evidence=evidence)


@dataclass(eq=False, kw_only=True)
class KnownPlan(Known):
    """
    How a sort of step is planned: whose word counts for what, who is asked what, and
    what has to come of it.
    """

    situation: Situation
    """
    The sort of step.
    """

    open_fields: tuple[Target, ...]
    """
    What the action leaves open.
    """

    can_be_asked: tuple[CanBeAsked, ...]
    """
    Everything that some system can be asked.
    """

    can_be_looked_up: tuple[Structure, ...]
    """
    Everything that somebody can look up afterwards.
    """

    experts: tuple[Responsible, ...]
    """
    Whose word counts for which field.
    """

    to_ask: tuple[ToAsk, ...]
    """
    Who is asked what.
    """

    afterwards: tuple[HasToBe, ...]
    """
    What has to be so afterwards.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.PLANS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "open_fields", "can_be_asked", "can_be_looked_up"

    def __str__(self) -> str:
        """
        :return: The known plan in words.
        """
        experts = (f"{each.field} is up to {each.system}" for each in self.experts)
        return f"for {self.situation.action}: {', '.join(experts)}"


@dataclass(eq=False, kw_only=True)
class KnownMeaning(Known):
    """
    What something that a system says means for an option, a number or a way of doing
    it.
    """

    situation: Situation
    """
    The sort of step.
    """

    what: Structure
    """
    What was said, in the structure of the system that said it.
    """

    system: str
    """
    The name of the system.
    """

    target: Target
    """
    The option, number or way.
    """

    says: Says | None
    """
    What it means for that.

    None if it means nothing.
    """

    cannot_be_undone: bool = False
    """
    Whether it warns of damage that cannot be undone.
    """

    counted_as_damage: str = note()
    """
    What else counted as such damage when it was read.
    """

    is_certain: bool = True
    """
    Whether that comes from taking this very option.
    """

    would_show: Structure | None = None
    """
    What one can look up to tell whether it was right.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """

    in_light_of: Nature | None = None
    """
    What the things were like when it was read. None if nobody could tell.
    """

    is_nature_worked_out: bool = False
    """
    Whether that was only worked out afterwards, for a file from before it was kept.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.MEANINGS

    @property
    def storage_key(self) -> str:
        """
        One for each nature of the things, so that what was read for something empty stands
        beside what was read for a full one.
        """
        key = super().storage_key
        if self.in_light_of is None or self.is_nature_worked_out:
            return key
        return f"{key} {self.in_light_of.key.rpartition(' ')[2]}"

    @property
    def is_careful(self) -> bool:
        """
        Whether it makes the robot mind something.
        """
        return self.says in (Says.AGAINST, Says.TAKE_CARE)

    def says_the_same(self, *, other: Self) -> bool:
        return (self.says, self.cannot_be_undone) == (
            other.says,
            other.cannot_be_undone,
        )

    def holds_for(self, *, situation: Situation, nature: Nature | None) -> bool:
        """
        What was minded for something still counts for whatever is like it and has more
        that could go wrong. What was of no matter for something is of no matter for
        whatever has less that could go wrong. While nobody can tell what the things are
        like, all that was read for the very same things counts.

        :param situation: Another sort of step.
        :param nature: What the things are like there.
        :return: Whether it can be taken over from the step that it was read in.
        """
        if not self.situation.is_same_but_for_parts(other=situation):
            return False
        if self.what.is_about_a_thing:
            return True
        if nature is None:
            return self.situation.things == situation.things
        if self.in_light_of is None:
            return False
        if self.says is None:
            return nature.is_covered_by(other=self.in_light_of)
        return self.in_light_of.is_covered_by(other=nature)

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "what", "target"

    @classproperty
    def fixed_words(cls) -> dict[str, type[enum.StrEnum]]:
        """
        The fields that hold one of a few words, with these words.
        """
        return {"says": Says}

    def __str__(self) -> str:
        """
        :return: The known meaning in words.
        """
        return (
            f"{self.says or 'nothing'} {self.target.field}: {self.system}: {self.what} "
            f"(used {self.used} times, {self.standing} by observations)"
        )


@dataclass(eq=False, kw_only=True)
class NothingToMind(Known):
    """
    That nothing of what a system says concerns a number or a way.
    """

    situation: Situation
    """
    The sort of step.
    """

    target: Target
    """
    The number or way.
    """

    system: str
    """
    The name of the system.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.NOTHING_TO_MIND

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "target", "system"

    def __str__(self) -> str:
        """
        :return: The nothing to mind in words.
        """
        return f"{self.system} says nothing that concerns {self.target.field}"


@dataclass(eq=False, kw_only=True)
class KnownNumber(Known):
    """
    A number that keeps to certain statements.
    """

    situation: Situation
    """
    The sort of step.
    """

    target: NumberTarget
    """
    The number that was open.
    """

    number: float
    """
    What was taken for it.
    """

    keeps_to: tuple[Structure, ...]
    """
    The statements that it keeps to.
    """

    cannot_keep: tuple[Structure, ...] = ()
    """
    What pulls into another direction, and was found to count less.
    """

    not_shown_by: tuple[str, ...] = ()
    """
    The sources that have seen it and cannot tell whether it was right.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.NUMBERS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "target"

    @classproperty
    def kept_by(cls) -> tuple[str, ...]:
        """
        The fields that tell two of them apart.
        """
        return *cls.found_by, "keeps_to", "cannot_keep"

    @property
    def name(self) -> str:
        """
        What the number is called.
        """
        return self.target.field

    @property
    def minds(self) -> tuple[Structure, ...]:
        """
        Everything that was thought of when it was found.
        """
        return *self.keeps_to, *self.cannot_keep

    def is_about_same(self, *, other: KnownNumber) -> bool:
        """
        :return: Whether both were found for the same statements.
        """
        return _are_all_among(self.minds, other.minds) and _are_all_among(
            other.minds, self.minds
        )

    def __str__(self) -> str:
        """
        :return: The known number in words.
        """
        unseen = ""
        if self.not_shown_by:
            sources = " and ".join(self.not_shown_by)
            unseen = f", {sources} cannot show whether it is right"
        return (
            f"{self.name}: {self.number:g} {self.target.unit} (used {self.used} times, "
            f"{self.standing} by observations{unseen})"
        )


@dataclass(eq=False, kw_only=True)
class KnownChoice(Known):
    """
    What was taken of several that neither the world, nor a warning, nor the expert
    could decide between.
    """

    situation: Situation
    """
    The sort of step.
    """

    left: tuple[Target, ...]
    """
    What there was to choose from.
    """

    minded: tuple[Structure, ...]
    """
    What had been said and seen of them.
    """

    chosen: Target | None
    """
    None if it was none of them.
    """

    is_any_as_good: bool = False
    """
    Whether nothing told them apart, and any would have done.
    """

    rests_on: tuple[Structure, ...] = ()
    """
    What the reason follows from.
    """

    to_look_up: tuple[AskedOfWorld, ...] = ()
    """
    What was to be asked of the world before anything was taken.

    What was taken then is another known choice, with the answers among what had been
    said and seen.
    """

    because: str = note()
    """
    The reason, in a sentence.
    """

    missing: str = note()
    """
    What one would have had to know besides.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.CHOICES

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "left", "minded"

    def __str__(self) -> str:
        """
        :return: The known choice in words.
        """
        if self.to_look_up:
            questions = ", ".join(map(str, self.to_look_up))
            return f"of {', '.join(map(str, self.left))}: first look up {questions}"
        chosen = "any" if self.is_any_as_good else self.chosen or "none of them"
        return f"of {', '.join(map(str, self.left))}: {chosen}"


@dataclass(eq=False, kw_only=True)
class KnownAnswer(Known):
    """
    What a system wanted to know so that it can learn from a step.
    """

    system: str
    """
    The name of the system.
    """

    asked: Structure
    """
    What it asked about.
    """

    answer: tuple[Structure, ...]
    """
    What a model said.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.ANSWERS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "system", "asked"

    def __str__(self) -> str:
        """
        :return: The known answer in words.
        """
        answer = ", ".join(map(str, self.answer))
        return f"{self.system} asked about {self.asked}: {answer}"


@dataclass(eq=False, kw_only=True)
class FailedValue(Known):
    """
    That something which was decided did not work in a try, and why.

    Its evidence is about just that: what agrees is one more try that failed in the same
    way, and what disagrees is a try in which the same value worked.
    """

    situation: Situation
    """
    The sort of step. In another sort of step the value may be right.
    """

    target: Target
    """
    The option, number or way that was decided.
    """

    value: Decided
    """
    What was taken for it.
    """

    went_wrong: WentWrong
    """
    What happened.
    """

    rather: Rather
    """
    Where to look for another number.
    """

    source: str
    """
    Who has tried it.
    """

    is_simulation: bool
    """
    Whether it was only tried in a simulation.
    """

    because: str = note()
    """
    What was seen, in words.
    """

    weight_of_a_robot: ClassVar[int] = 3
    """
    How many tries in a simulation count as much as one of a real robot.
    """

    nearest_share: ClassVar[float] = 0.1
    """
    How far another number has to be from this one at least, as a share of the range.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.FAILURES

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "target"

    @classproperty
    def kept_by(cls) -> tuple[str, ...]:
        """
        The fields that tell two of them apart.
        """
        return *cls.found_by, "value", "went_wrong", "source"

    @classproperty
    def fixed_words(cls) -> dict[str, type[enum.StrEnum]]:
        """
        The fields that hold one of a few words, with these words.
        """
        return {"rather": Rather}

    @property
    def number(self) -> float | None:
        """
        The number that did not work, if it was one.
        """
        return None if self.value.amount is None else self.value.amount.value

    @property
    def times_failed(self) -> int:
        """
        In how many tries it did not work.
        """
        return sum(each.agrees for each in self.evidence)

    @property
    def times_worked(self) -> int:
        """
        In how many tries it worked although it had failed before.
        """
        return len(self.evidence) - self.times_failed

    @property
    def weight(self) -> int:
        """
        How much speaks against the value; nothing if it worked as often as not.
        """
        each = 1 if self.is_simulation else self.weight_of_a_robot
        return max(0, self.times_failed - self.times_worked) * each

    def is_about(self, *, decided: Decided) -> bool:
        """
        Amounts are often as good as the same if they are close, but here one can work
        where the other has failed.

        :return: Whether just this was taken.
        """
        if self.number is None or decided.amount is None:
            return self.value == decided
        return math.isclose(self.number, decided.amount.value, rel_tol=1e-6)

    def counts_for(self, *, is_simulation: bool) -> bool:
        """
        One failure in a simulation is no reason for a real robot to stay away from a
        value. It is for the next try in a simulation, which costs less.

        :param is_simulation: Whether the step is carried out in one.
        :return: Whether the value is not to be taken again in such a step.
        """
        return self.weight >= (1 if is_simulation else self.weight_of_a_robot)

    def rules_out(self, *, number: float) -> bool:
        """
        :return: Whether another number is so close to this one, or so far on the wrong
            side of it, that the same has to be expected.
        """
        if self.number is None or not isinstance(self.target, NumberTarget):
            return False
        apart = self.nearest_share * (self.target.high - self.target.low)
        further = number - self.number
        if self.rather is Rather.HIGHER:
            return further < apart * (1 - 1e-6)
        if self.rather is Rather.LOWER:
            return further > -apart * (1 - 1e-6)
        return abs(further) < apart * (1 - 1e-6)

    def __str__(self) -> str:
        """
        :return: The failed value in words.
        """
        what = self.value.took
        if self.number is not None:
            unit = getattr(self.target, "unit", "")
            what = f"{self.number:g} {unit}".strip()
        times = "once" if self.times_failed == 1 else f"{self.times_failed} times"
        worked = f", and worked {self.times_worked} times" if self.times_worked else ""
        return (
            f"{self.target.field} {what} failed {times} in {self.source}{worked}: "
            f"{self.went_wrong}"
        )


@dataclass(frozen=True, kw_only=True)
class Otherwise(Structure):
    """
    That something did not turn out as it was said, with where it came from in the first
    place.
    """

    kind: str
    """
    The sort of thing that it was about.
    """

    property: str
    """
    The property, such as ``fill_level``.
    """

    said: str | float | None
    """
    What it was said to be.
    """

    measured: str | float | None
    """
    What it was.

    None if nobody measured it, and it is only the most likely reason.
    """

    origin: str
    """
    Who said it first, without the name of the thing.
    """

    is_a_fact: bool
    """
    Whether it is from the world or the plan, and not from a system.
    """

    passed_on_by: tuple[str, ...] = ()
    """
    The names of the systems that handed it on.
    """

    def __str__(self) -> str:
        """
        :return: The otherwise in words.
        """
        through = was = ""
        if self.passed_on_by:
            through = f", handed on by {' and '.join(self.passed_on_by)}"
        was = "was most likely not as said"
        if self.measured is not None:
            was = (
                f"was said to be {rounded(self.said)}, and was {rounded(self.measured)}"
            )
        subject = self.property.replace("_", " ")
        return f"{subject} of a {self.kind} {was}, from {self.origin}{through}"


@dataclass(eq=False, kw_only=True)
class KnownEnding(Known):
    """
    How an earlier step ended.
    """

    number: int
    """
    The number of the step, counted from the first one that was kept.
    """

    situation: Situation
    """
    The sort of step.
    """

    ended: Ended
    """
    How it ended.
    """

    source: str
    """
    Who has looked.
    """

    decided: tuple[Decided, ...]
    """
    What was taken for each field.
    """

    missed: tuple[Structure, ...] = ()
    """
    What had to be so, and was not.
    """

    was_otherwise: tuple[Otherwise, ...] = ()
    """
    What turned out otherwise than said.
    """

    mistake: Mistake | None = None
    """
    Whose mistake it was.

    None if nothing went wrong.
    """

    whose: str | None = None
    """
    The system, fact, field or motion that it was.
    """

    rested_on: tuple[ReliedOn, ...] = ()
    """
    What the decisions rested on.

    Empty in files from before it was kept.
    """

    came_out: tuple[Structure, ...] = ()
    """
    What had to be so, and was so.
    """

    because: str = note()
    """
    What was seen, in words.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.ENDINGS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return ("number",)

    @classproperty
    def fixed_words(cls) -> dict[str, type[enum.StrEnum]]:
        """
        The fields that hold one of a few words, with these words.
        """
        return {"ended": Ended, "mistake": Mistake}

    def __str__(self) -> str:
        """
        :return: The known ending in words.
        """
        mistake = f", {self.mistake}" if self.mistake else ""
        return f"{self.situation.action} ended {self.ended}{mistake}"


@dataclass(eq=False, kw_only=True)
class KnownGap(Known):
    """
    Something that did not come out although everything that was relied on held, or that
    has never come out at all. So something is missing, or it was never needed.
    """

    situation: Situation
    """
    The sort of step, whatever went wrong in it before.
    """

    result: Structure
    """
    What did not come out.
    """

    because: str = note()
    """
    What was seen, in words.
    """

    times: int = 1
    """
    How often it happened.
    """

    has_to_be: Requirement | None = None
    """
    What a model says of the result, now that it knows what was seen.

    None as long as nobody was asked.
    """

    to_ask: tuple[ToAsk, ...] = ()
    """
    What has to be asked from now on, since nobody had thought of it.
    """

    @property
    def is_open(self) -> bool:
        """
        Whether no model was asked about it yet.
        """
        return self.has_to_be is None

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.GAPS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "situation", "result"

    @classproperty
    def fixed_words(cls) -> dict[str, type[enum.StrEnum]]:
        """
        The fields that hold one of a few words, with these words.
        """
        return {"has_to_be": Requirement}

    def __str__(self) -> str:
        """
        :return: The gap in words.
        """
        answer = "nobody was asked yet" if self.is_open else str(self.has_to_be)
        return f"{self.situation.action}, {self.result} did not come out: {answer}"


@dataclass(eq=False, kw_only=True)
class KnownSize(Known):
    """
    What was measured on one thing, for what is said of others of its type.
    """

    kind: str
    """
    The type of thing.
    """

    which: str
    """
    Tells the thing from others, without its name.
    """

    fact: str
    """
    One of :class:`~kr_systems.knowledge_core.BasicFact`.
    """

    low: float
    """
    The lower end, in metres or kilograms.
    """

    high: float
    """
    The upper end.
    """

    was_surprising: bool = False
    """
    Whether it was far from what was expected. Then it takes others that are like it.
    """

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.SIZES

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "kind", "which", "fact"

    def __str__(self) -> str:
        """
        :return: The size in words.
        """
        return f"{self.fact} of a {self.kind}: {self.low:.3g} to {self.high:.3g}"


@dataclass(eq=False, kw_only=True)
class Check(Known):
    """
    One time that a value which somebody went by was measured.

    It says how far such a source can be relied on.
    """

    source: str
    """
    Where the value was from in the first place.
    """

    property: str
    """
    The property, such as ``fill_level``.
    """

    kind: str
    """
    The kind of thing, since a note of one says something about others of its kind.
    """

    said: Any
    """
    What it was said to be.
    """

    measured: Any
    """
    What it was.
    """

    agrees: bool
    """
    Whether both are the same.
    """

    passed_on_by: tuple[str, ...]
    """
    The names of the systems that handed it on.
    """

    shown_by: str
    """
    Who has measured it.
    """

    seen_in: str = ""
    """
    A key for what the world was like.

    The same in the same world is no new observation, so it counts once.
    """

    def __post_init__(self) -> None:
        """
        Makes the measurement the evidence for or against what was said.
        """
        what = f"{self.property} was {self.measured}"
        self.evidence = [Evidence(agrees=self.agrees, what=what, source=self.shown_by)]

    @classproperty
    def sort(cls) -> SortOfKnowledge:
        """
        The sort of knowledge that it is.
        """
        return SortOfKnowledge.CHECKS

    @classproperty
    def found_by(cls) -> tuple[str, ...]:
        """
        The fields that it is found again by.
        """
        return "source", "property", "kind", "shown_by", "seen_in"

    def __str__(self) -> str:
        """
        :return: The check in words.
        """
        return (
            f"{self.source} said {self.property} {self.said} of a {self.kind}, and "
            f"{self.measured} was measured"
        )


# %% the store


class Graph(Learned):
    """
    A file with nodes and links: each structure is in there once, under ``objects``, and
    whatever is linked to it names its key.
    """

    def __init__(self, path: Path | str | None) -> None:
        """
        :param path: The file. Without one it is forgotten with this object.
        """
        super().__init__(
            path,
            sorts=tuple(SortOfKnowledge),
            error=CoordinatorError,
            added_later=(
                SortOfKnowledge.FAILURES,
                SortOfKnowledge.GAPS,
                SortOfKnowledge.SIZES,
            ),
        )
        self._nodes: dict[str, Structure] = {}
        """
        What was read already, by its key.
        """

    def node(self, *, key: str) -> Structure:
        """
        :return: The structure with a key. Whoever is linked to the same one gets the
            same object.
        :raises LinkedStructureMissing: If it is not in the file.
        """
        if key not in self._nodes:
            entry = self[SortOfKnowledge.OBJECTS].get(key)
            if entry is None:
                raise LinkedStructureMissing(key=key, path=self.path)
            self._nodes[key] = Structure.from_data(
                data=entry["answer"], find_node=lambda key: self.node(key=key)
            )
        return self._nodes[key]

    @property
    def nodes(self) -> list[Structure]:
        """
        Every structure that anything is linked to.
        """
        return [self.node(key=key) for key in self[SortOfKnowledge.OBJECTS]]

    @property
    def known(self) -> list[Known]:
        """
        Everything that is in the file, as objects.
        """
        return [
            known_class.from_data(
                data=entry["answer"], find_node=lambda key: self.node(key=key)
            )
            for known_class in recursive_subclasses(Known)
            for entry in self[known_class.sort].values()
        ]

    def add(
        self, *, new: Sequence[Known], by: str, replaced: Sequence[Known] = ()
    ) -> None:
        """
        Writes several at once, with everything that they are linked to.

        :param by: Who said them, if they do not say so themselves.
        :param replaced: What they take the place of.
        """
        self._read()  # somebody else may have learned something meanwhile
        for each in replaced:
            self._entries[each.sort].pop(each.storage_key, None)
        when = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        objects = self._entries[SortOfKnowledge.OBJECTS]
        for each in new:
            for _, linked in each.links:
                for node in linked.everything:
                    entry = {"model": by, "when": when, "answer": node.to_data()}
                    objects.setdefault(node.key, entry)
            self._entries[each.sort][each.storage_key] = {
                "model": each.said_by or by,
                "when": when,
                "answer": each.to_data(),
            }
        self._write()


@dataclass(kw_only=True)
class Experience:
    """
    What was found out in earlier steps, and how it is found again.
    """

    path: Path | str | None = None
    """
    A file to keep it in.

    Without one it is forgotten with this object.
    """

    _kept: Graph = field(init=False, repr=False)
    """
    The file.
    """

    _known: defaultdict[SortOfKnowledge, dict[tuple[Hashable, ...], list[Known]]] = (
        field(default_factory=lambda: defaultdict(dict), init=False, repr=False)
    )
    """
    By sort, and by what it is found with, everything that is known.
    """

    _sorted_meanings: (
        defaultdict[tuple[str, Structure, Target], list[KnownMeaning]] | None
    ) = field(default=None, init=False, repr=False)
    """
    What :attr:`_meanings_of` has sorted, until something new is kept.
    """

    def __post_init__(self) -> None:
        """
        Reads what was kept in earlier runs.
        """
        self._kept = Graph(self.path)
        for each in self._kept.known:
            self._known[each.sort].setdefault(each.found_with, []).append(each)
        self._work_out_natures()

    def _work_out_natures(self) -> None:
        """
        Files from before do not say what the things were like. It follows from what else
        was read in the same sort of step, so nobody has to be asked again.
        """
        by_situation: defaultdict[Situation, list[KnownMeaning]] = defaultdict(list)
        for each in self.meanings_with_nothing:
            by_situation[each.situation].append(each)
        for situation, meanings in by_situation.items():
            if any(each.in_light_of is not None for each in meanings):
                continue
            nature = nature_told_by(
                said=(each.what for each in meanings), things=situation.things
            )
            for each in meanings:
                each.in_light_of = nature
                each.is_nature_worked_out = nature is not None

    # %% finding and keeping

    def _found(
        self, *, sort: SortOfKnowledge, found_with: tuple[Any, ...]
    ) -> list[Any]:
        """
        :param found_with: What stands in the fields that it is found by.
        :return: All of a sort with the same links, amounts in them being close.
        """
        return [
            each
            for each in self._known[sort].get(found_with, ())
            if _are_near(each.found_with, found_with)
        ]

    def _first_right(
        self, *, sort: SortOfKnowledge, found_with: tuple[Any, ...]
    ) -> Any | None:
        """
        :return: The first of :meth:`_found` that has not turned out wrong.
        """
        found = self._found(sort=sort, found_with=found_with)
        return next((each for each in found if not each.turned_out_wrong), None)

    def _keep(
        self,
        *,
        new: Iterable[Known],
        by: str,
        replaces: Callable[[Known, Known], bool] = lambda new, old: True,
    ) -> None:
        """
        Keeps some in the place of what was known by the same links.

        :param by: Who said them, if they do not say so themselves.
        :param replaces: Whether a new one takes the place of an old one.
        """
        new, replaced = [*new], []
        if not new:
            return
        self._sorted_meanings = None
        for each in new:
            similar = self._found(sort=each.sort, found_with=each.found_with)
            old = [one for one in similar if one is not each and replaces(each, one)]
            for one in old:
                each.note_who_agreed(earlier=one)
            same = self._known[each.sort].setdefault(each.found_with, [])
            same[:] = [
                *(one for one in same if one not in old and one is not each),
                each,
            ]
            replaced += old
        lasting = [each for each in new if each not in replaced]
        self._kept.add(new=lasting, by=by, replaced=replaced)

    # %% what to ask, and what has to come of it

    def plan(self, *, step: Step) -> KnownPlan | None:
        """
        :return: How such a step was planned before.
        """
        found_with = tuple(self._plan_links(step=step).values())
        found = self._found(sort=SortOfKnowledge.PLANS, found_with=found_with)
        return next(iter(found), None)

    def keep_plan(
        self, *, step: Step, plan: Mapping[str, Any], model: str
    ) -> KnownPlan:
        """
        :param plan: The answer to :class:`~kr_systems.coordinator_oo.questions.WhatToAsk`.
        :param model: Who gave it.
        :return: The same as an object.
        """
        known = KnownPlan(
            **self._plan_links(step=step),
            said_by=model,
            experts=tuple(
                Responsible(
                    field=each["field"],
                    system=each["system"],
                    because=step.generalize(text=each["because"]),
                )
                for each in plan["experts"]
            ),
            to_ask=tuple(
                ToAsk(
                    field=each["field"],
                    system=each["ask"].partition(" / ")[0],
                    topic=each["ask"].partition(" / ")[2],
                    question=step.generalize(text=each["question"]),
                )
                for each in plan["questions"]
            ),
            afterwards=tuple(
                HasToBe(
                    result=step.measured_result(measure_name=each["what"]),
                    has_to_be=each["has_to_be"],
                    because=step.generalize(text=each["because"]),
                )
                for each in plan["afterwards"]
            ),
        )
        self._keep(new=[known], by=model)
        return known

    @staticmethod
    def _plan_links(*, step: Step) -> dict[str, Any]:
        """
        :return: What the plan for a step is found by, in the order of
            :attr:`KnownPlan.found_by`.
        """
        return {
            "situation": step.sort_of_step,
            "open_fields": tuple(Target(field=each.name) for each in step.fields),
            "can_be_asked": tuple(
                CanBeAsked(system=each.name, topic=topic.name)
                for each in step.experts
                for topic in each.topics
            ),
            "can_be_looked_up": tuple(
                step.measured_result(measure_name=each.name) for each in step.measures
            ),
        }

    # %% what a statement means

    def meaning(self, *, step: Step, said: Said, about: str) -> KnownMeaning | None:
        """
        :param about: The name of the option, number or way.
        :return: What was read before; none if nobody has read it, or it turned out
            wrong. What nobody has given a structure cannot be found.
        """
        what, target = said.what_is_kept, step.target_named(name=about)
        if what is None or target is None:
            return None
        return self.meaning_for(
            situation=step.sort_of_step, nature=step.nature, what=what, target=target
        )

    def meaning_for(
        self,
        *,
        situation: Situation,
        nature: Nature | None,
        what: Structure,
        target: Target,
    ) -> KnownMeaning | None:
        """
        :param nature: What the things are like.
        :return: What was read in this sort of step, or else in one with things that are
            alike. If that differs, the careful one counts.
        """
        same = self._found(
            sort=SortOfKnowledge.MEANINGS, found_with=(situation, what, target)
        )
        alike = (
            each
            for each in self._meanings_of[situation.action, what, target]
            if _are_near((each.what, each.target), (what, target))
        )
        for found in (same, alike):
            fitting = [
                each
                for each in found
                if not each.turned_out_wrong
                and each.holds_for(situation=situation, nature=nature)
            ]
            if fitting:
                return max(
                    fitting,
                    key=lambda each: (
                        each.is_careful and each.cannot_be_undone,
                        each.is_careful,
                        each.trust,
                        each.says is not None,
                    ),
                )
        return None

    @property
    def _meanings_of(
        self,
    ) -> defaultdict[tuple[str, Structure, Target], list[KnownMeaning]]:
        """
        By action, statement and target, what was read in any sort of step.
        """
        if self._sorted_meanings is None:
            self._sorted_meanings = defaultdict(list)
            for each in self.meanings_with_nothing:
                key = each.situation.action, each.what, each.target
                self._sorted_meanings[key].append(each)
        return self._sorted_meanings

    def nothing_to_mind(self, *, step: Step, about: str) -> list[NothingToMind]:
        """
        :param about: The name of the number or way.
        :return: That nothing is to be minded for it, once for each system that was read
            so.
        """
        situation, target = step.sort_of_step, step.target_named(name=about)
        return [
            found
            for system in step.experts
            for found in self._found(
                sort=SortOfKnowledge.NOTHING_TO_MIND,
                found_with=(situation, target, system.name),
            )
        ]

    def keep_meanings(
        self,
        *,
        step: Step,
        said: Iterable[Said],
        targets: Sequence[str],
        readings: Sequence[Reading],
        free: Mapping[str, str],
        system: str,
        model: str,
    ) -> dict[tuple[int, str], KnownMeaning]:
        """
        Keeps what each of the statements means for each of the targets, also that it
        means nothing.

        :param free: By name, the numbers and ways that nothing concerns, with the
            reason.
        :param system: Who has made the statements.
        :param model: Who has read them.
        :return: The same by statement and target, also of what has no structure and
            could not be kept.
        """
        read = {(id(each.said), each.about): each for each in readings}
        made: dict[Hashable, KnownMeaning] = {}
        keys: dict[tuple[int, str], Hashable] = {}
        for each in said:
            possible = step.possible_targets(said=each)
            for name in (name for name in targets if name in possible):
                known = self._make_meaning(
                    step=step,
                    said=each,
                    about=name,
                    reading=read.get((id(each), name)),
                    system=system,
                    model=model,
                )
                key = pair = id(each), name
                if each.what is not None and step.target_named(name=name) is not None:
                    key = known.storage_key
                keys[pair] = key
                # of two options that are just alike, what is said of one holds for both
                if key not in made or made[key].says is None:
                    made[key] = known
        lasting = [each for key, each in made.items() if isinstance(key, str)]
        self._keep(
            new=lasting,
            by=model,
            replaces=lambda new, old: new.in_light_of == old.in_light_of,
        )
        nothing = [
            NothingToMind(
                situation=step.sort_of_step,
                target=step.target_named(name=name),
                system=system,
                because=step.generalize(text=because),
                said_by=model,
            )
            for name, because in free.items()
            if name in targets
        ]
        self._keep(new=nothing, by=model)
        return {pair: made[key] for pair, key in keys.items()}

    @staticmethod
    def _make_meaning(
        *,
        step: Step,
        said: Said,
        about: str,
        reading: Reading | None,
        system: str,
        model: str,
    ) -> KnownMeaning:
        """
        :param reading: What was read; none if the statement means nothing for that.
        :return: What a statement means for one target, as it is kept.
        """
        known = KnownMeaning(
            situation=step.sort_of_step,
            what=said.what_is_kept,
            system=system,
            target=step.target_named(name=about) or Target(field=about),
            says=None,
            said_by=model,
            in_light_of=step.nature,
        )
        if reading is None:
            return known
        return dataclasses.replace(
            known,
            says=reading.says,
            cannot_be_undone=reading.cannot_be_undone,
            is_certain=reading.is_certain,
            would_show=step.measured_result(measure_name=reading.would_show)
            if reading.would_show
            else None,
            because=step.generalize(text=reading.because),
            counted_as_damage=step.coordinator.counts_as_damage,
        )

    # %% which number keeps to it

    def number(
        self, *, step: Step, name: str, minded: Iterable[Said]
    ) -> KnownNumber | None:
        """
        :param name: What the number is called.
        :param minded: The statements that it has to keep to.
        :return: One that was found for at least these statements, and has not turned out
            wrong. Of several, it is the one that was found for the least besides.
        """
        wanted = [each.what_is_kept for each in minded]
        fitting = [
            each
            for each in self._numbers_known(step=step, name=name)
            if not each.turned_out_wrong and _are_all_among(wanted, each.minds)
        ]
        return min(fitting, key=lambda each: len(each.minds), default=None)

    def _numbers_known(self, *, step: Step, name: str) -> list[KnownNumber]:
        """
        :return: All that was found for a number in such steps.
        """
        found_with = step.sort_of_step, step.target_named(name=name)
        return self._found(sort=SortOfKnowledge.NUMBERS, found_with=found_with)

    def keep_number(
        self,
        *,
        step: Step,
        name: str,
        number: float,
        keeps: Iterable[Said],
        cannot_keep: Iterable[Said],
        because: str,
        model: str,
    ) -> None:
        """
        Keeps a number, unless something that it keeps to has no structure.

        :param name: What the number is called.
        :param keeps: The statements that it keeps to.
        :param cannot_keep: The statements that it cannot keep to.
        """
        kept = [each.what_is_kept for each in keeps]
        not_kept = [each.what_is_kept for each in cannot_keep]
        if None in (*kept, *not_kept):
            return
        known = KnownNumber(
            situation=step.sort_of_step,
            target=step.target_named(name=name),
            number=float(number),
            keeps_to=in_order({each.key: each for each in kept}.values()),
            cannot_keep=in_order({each.key: each for each in not_kept}.values()),
            because=step.generalize(text=because),
            said_by=model,
        )
        self._keep(
            new=[known],
            by=model,
            replaces=lambda new, old: new.is_about_same(other=old),
        )

    # %% what was taken when nothing else decided

    def choice(
        self,
        *,
        step: Step,
        left: Sequence[Target | None],
        minded: Sequence[Structure | None],
    ) -> KnownChoice | None:
        """
        :param left: What there is to choose from.
        :param minded: What was said and seen of that.
        :return: What was taken when the same was left; none if that is not known, or has
            turned out wrong.
        """
        if None in (*left, *minded):
            return None
        found_with = step.sort_of_step, in_order(left), in_order(minded)
        return self._first_right(sort=SortOfKnowledge.CHOICES, found_with=found_with)

    def keep_choice(
        self,
        *,
        step: Step,
        left: Sequence[Target | None],
        minded: Sequence[Structure | None],
        chosen: Target | None,
        is_any_as_good: bool,
        rests_on: tuple[Structure, ...],
        because: str,
        missing: str,
        model: str,
        to_look_up: tuple[AskedOfWorld | None, ...] = (),
    ) -> None:
        """
        Keeps what was taken, unless something of it has no structure.

        :param left: What there was to choose from.
        :param minded: What was said and seen of that.
        :param to_look_up: What is to be asked of the world first.
        """
        if None in (*left, *minded, *to_look_up):
            return
        known = KnownChoice(
            situation=step.sort_of_step,
            left=in_order(left),
            minded=in_order(minded),
            chosen=chosen,
            is_any_as_good=is_any_as_good,
            rests_on=rests_on,
            to_look_up=to_look_up,
            because=step.generalize(text=because),
            missing=step.generalize(text=missing),
            said_by=model,
        )
        self._keep(new=[known], by=model)

    # %% what a system wanted to know

    def answer(self, *, system: str, asked: Structure) -> tuple[Structure, ...] | None:
        """
        :param system: Who wants to know something.
        :param asked: What it asks about.
        :return: What was answered before.
        """
        found = self._found(sort=SortOfKnowledge.ANSWERS, found_with=(system, asked))
        return next((each.answer for each in found), None)

    def keep_answer(
        self,
        *,
        system: str,
        asked: Structure,
        answer: tuple[Structure, ...],
        model: str,
    ) -> None:
        """
        Keeps what a model has answered to a system.
        """
        known = KnownAnswer(system=system, asked=asked, answer=answer, said_by=model)
        self._keep(new=[known], by=model)

    # %% what runs say to it

    def add_evidence(self, *, step: Step, source: str) -> None:
        """
        Adds what a step that is over says to the meanings and numbers that it went by.

        :param source: Who has looked.
        """
        by = step.coordinator.model_name or source
        used: dict[int, KnownMeaning] = {}
        for each in step.readings:
            if not each.said_by:
                continue
            known = self.meaning(step=step, said=each.said, about=each.about)
            if known is None or known.says is None:
                continue
            if known.situation != step.sort_of_step and each.evidence:
                # what is seen now says nothing about the things of the other step
                known = dataclasses.replace(
                    known,
                    situation=step.sort_of_step,
                    in_light_of=step.nature,
                    is_nature_worked_out=False,
                    evidence=[],
                    used=0,
                )
            known.evidence += each.evidence
            used[id(known)] = known
        for known in used.values():
            known.used += 1
        self._keep(
            new=used.values(),
            by=by,
            replaces=lambda new, old: new.in_light_of == old.in_light_of,
        )
        for decision in step.decisions.values():
            self._add_evidence_to_number(decision=decision, source=source, by=by)

    def _add_evidence_to_number(
        self, *, decision: Decision, source: str, by: str
    ) -> None:
        """
        Adds what a step says to a number that a model has found for it.
        """
        step = decision.step
        minded = [each.said for each in step.readings if each.about == decision.field]
        if decision.number is None or decision.said_by is None or not minded:
            return
        wanted = [each.what_is_kept for each in minded]
        known = next(
            (
                each
                for each in self._numbers_known(step=step, name=decision.field)
                if math.isclose(each.number, decision.number)
                and _are_all_among(wanted, each.minds)
            ),
            None,
        )
        if known is None:
            return
        known.used += 1
        known.evidence += decision.evidence
        if not decision.evidence:
            known.not_shown_by = tuple(dict.fromkeys((*known.not_shown_by, source)))
        self._keep(new=[known], by=by, replaces=lambda new, old: False)

    def keep_ending(self, **about: Any) -> KnownEnding:
        """
        :param about: The fields of :class:`KnownEnding`, besides its number.
        :return: How a step ended, as it is kept.
        """
        number = 1 + max((each.number for each in self.endings), default=0)
        known = KnownEnding(number=number, **about)
        self._keep(new=[known], by=known.source)
        return known

    # %% what nobody has thought of

    def gaps_of(self, *, step: Step) -> list[KnownGap]:
        """
        :return: What did not come out in such steps, and nobody could tell why.
        """
        situation = _whatever_went_wrong(step.sort_of_step)
        return [each for each in self.gaps if each.situation == situation]

    def keep_gaps(
        self, *, step: Step, results: Iterable[Structure], because: str, source: str
    ) -> list[KnownGap]:
        """
        Keeps what did not come out, or that it did not once more.
        """
        known = {each.result: each for each in self.gaps_of(step=step)}
        found = []
        for each in results:
            gap = known.get(each)
            if gap is not None:
                gap.times += 1
            else:
                gap = KnownGap(
                    situation=_whatever_went_wrong(step.sort_of_step),
                    result=each,
                    because=step.generalize(text=because),
                )
            found.append(gap)
        self._keep(new=found, by=source)
        return found

    def close_gaps(self, *, step: Step, came_out: Iterable[Structure]) -> None:
        """
        What did come out after all has to be so and can be, so nobody is asked about
        it.
        """
        came_out = {*came_out}
        closed = [
            each
            for each in self.gaps_of(step=step)
            if each.is_open and each.result in came_out
        ]
        for each in closed:
            each.has_to_be = Requirement.SO
        self._keep(new=closed, by=step.ending.source)

    def answer_gaps(
        self, *, step: Step, gaps: Mapping[str, KnownGap], answer: Any, model: str
    ) -> None:
        """
        :param gaps: What a model was asked about, by the names that it was given.
        :param answer: The answer to :class:`~kr_systems.coordinator_oo.questions.WhatIsMissing`.
        """
        for each in answer["results"]:
            gap = gaps[each["what"]]
            gap.has_to_be, gap.said_by = Requirement(each["has_to_be"]), model
            gap.to_ask = tuple(
                ToAsk(
                    field=asked["field"],
                    system=asked["ask"].partition(" / ")[0],
                    topic=asked["ask"].partition(" / ")[2],
                    question=step.generalize(text=asked["question"]),
                )
                for asked in answer["questions"]
                if gap.has_to_be != Requirement.EITHER_WAY
            )
        self._keep(new=gaps.values(), by=model)

    # %% what was measured on things

    def keep_measured(
        self, *, claims: Iterable[Claim], surprises: Sequence[Surprise], source: str
    ) -> None:
        """
        Keeps how large and heavy single things are. What is known already is not
        written again.
        """
        surprising = {id(each.measured) for each in surprises}
        new = [
            KnownSize(
                kind=each.kind,
                which=hashlib.sha256(str(each.thing).encode()).hexdigest()[:8],
                fact=str(each.fact),
                low=each.value.low,
                high=each.value.high,
                was_surprising=id(each) in surprising,
            )
            for each in claims
        ]
        known = {(each.found_with, each.low, each.high) for each in self.sizes}
        self._keep(
            new=[
                each
                for each in new
                if (each.found_with, each.low, each.high) not in known
            ],
            by=source,
        )

    # %% what did not work in a try

    def failures_of(self, *, step: Step, name: str) -> list[FailedValue]:
        """
        :param name: What the field is called.
        :return: What was taken for it in such steps and did not work.
        """
        found_with = step.sort_of_step, step.target_named(name=name)
        return self._found(sort=SortOfKnowledge.FAILURES, found_with=found_with)

    def failures_elsewhere(self, *, step: Step, name: str) -> list[FailedValue]:
        """
        :param name: What the field is called.
        :return: What was taken for the same field in other sorts of steps and did not
            work. It is worth knowing, and rules nothing out.
        """
        target, here = (
            step.target_named(name=name),
            self.failures_of(step=step, name=name),
        )
        return [
            each for each in self.failures if each.target == target and each not in here
        ]

    def keep_failure(
        self, *, step: Step, cause: Cause, target: Target, source: Source
    ) -> FailedValue:
        """
        Keeps that a value did not work, or that it did not work once more.

        :param target: What was decided, as an object.
        :param source: Who has tried it.
        """
        decided = step.decided_structure(decision=cause.decision)
        found = self._found(
            sort=SortOfKnowledge.FAILURES, found_with=(step.sort_of_step, target)
        )
        known = next(
            (
                each
                for each in found
                if each.is_about(decided=decided)
                and each.went_wrong == cause.went_wrong
                and each.source == source.name
            ),
            None,
        )
        if known is None:
            known = FailedValue(
                situation=step.sort_of_step,
                target=target,
                value=decided,
                went_wrong=cause.went_wrong,
                rather=cause.rather,
                source=source.name,
                is_simulation=source.is_simulation,
                because=step.generalize(text=cause.because),
            )
        what = str(cause.went_wrong)
        known.evidence.append(source.evidence(agrees=True, what=what))
        self._keep(new=[known], by=source.name, replaces=lambda new, old: False)
        return known

    def note_what_worked(self, *, step: Step, source: Source) -> list[FailedValue]:
        """
        Holds a try that went well against what had failed before with the same values.
        A simulation says nothing against what a real robot has seen.

        :param source: Who has tried it.
        :return: What it speaks against.
        """
        contradicted = [
            each
            for decision in step.decisions.values()
            if decision.is_made and decision.chosen is None
            for each in self.failures_of(step=step, name=decision.field)
            if each.is_about(decided=step.decided_structure(decision=decision))
            and (each.is_simulation or not source.is_simulation)
        ]
        for each in contradicted:
            each.used += 1
            what = "the same value worked"
            each.evidence.append(source.evidence(agrees=False, what=what))
        self._keep(new=contradicted, by=source.name, replaces=lambda new, old: False)
        return contradicted

    # %% how far a source can be relied on

    def keep_check(
        self, *, checked: CheckedValue, origin: Value, source: str, seen_in: str
    ) -> None:
        """
        Keeps whether a value was right, for whoever it is from.

        :param source: Who has measured it.
        :param seen_in: A key for what the world was like.
        """
        value = checked.value
        check = Check(
            source=origin.source_in_general,
            property=value.property_name,
            kind=value.kind,
            said=origin.value,
            measured=checked.measured.value,
            agrees=checked.agrees,
            passed_on_by=tuple(value.passed_on_by),
            shown_by=source,
            seen_in=seen_in,
        )
        self._keep(new=[check], by=source)

    # %% as the domain of a variable

    def _all(self, *, sort: SortOfKnowledge) -> list[Any]:
        """
        :return: Everything of a sort.
        """
        return [each for some in self._known[sort].values() for each in some]

    @property
    def plans(self) -> list[KnownPlan]:
        """
        How steps were planned.
        """
        return self._all(sort=SortOfKnowledge.PLANS)

    @property
    def meanings(self) -> list[KnownMeaning]:
        """
        What statements mean, without those that mean nothing.
        """
        return [each for each in self.meanings_with_nothing if each.says is not None]

    @property
    def meanings_with_nothing(self) -> list[KnownMeaning]:
        """
        What statements mean, also those that mean nothing.
        """
        return self._all(sort=SortOfKnowledge.MEANINGS)

    @property
    def numbers(self) -> list[KnownNumber]:
        """
        Which numbers were found.
        """
        return self._all(sort=SortOfKnowledge.NUMBERS)

    @property
    def choices(self) -> list[KnownChoice]:
        """
        What was taken by reasoning.
        """
        return self._all(sort=SortOfKnowledge.CHOICES)

    @property
    def answers(self) -> list[KnownAnswer]:
        """
        What the systems wanted to know.
        """
        return self._all(sort=SortOfKnowledge.ANSWERS)

    @property
    def endings(self) -> list[KnownEnding]:
        """
        How steps ended, the first one first.
        """
        found = self._all(sort=SortOfKnowledge.ENDINGS)
        return sorted(found, key=lambda each: each.number)

    @property
    def gaps(self) -> list[KnownGap]:
        """
        What did not come out, and nobody could tell why.
        """
        return self._all(sort=SortOfKnowledge.GAPS)

    @property
    def sizes(self) -> list[KnownSize]:
        """
        What was measured on single things.
        """
        return self._all(sort=SortOfKnowledge.SIZES)

    @property
    def checks(self) -> list[Check]:
        """
        Which values were measured.
        """
        return self._all(sort=SortOfKnowledge.CHECKS)

    @property
    def failures(self) -> list[FailedValue]:
        """
        What did not work in a try.
        """
        return self._all(sort=SortOfKnowledge.FAILURES)

    @property
    def everything(self) -> list[Known]:
        """
        All of these together.
        """
        return [
            *self.plans,
            *self.meanings,
            *self.numbers,
            *self.choices,
            *self.answers,
            *self.endings,
            *self.gaps,
            *self.sizes,
            *self.checks,
            *self.failures,
        ]

    def objects[Sort: Structure](
        self, *, structure_class: type[Sort] = Structure
    ) -> list[Sort]:
        """
        :param structure_class: The class of structures, such as all mechanisms.
        :return: Everything of that class that something kept is linked to. Each is there
            once, however many are linked to it.
        """
        return [each for each in self._kept.nodes if isinstance(each, structure_class)]


def _are_near(one: Any, other: Any) -> bool:
    """
    :return: Whether two are the same, amounts in them being close.
    """
    if isinstance(one, tuple):
        return len(one) == len(other) and all(map(_are_near, one, other))
    return is_near(one, other) if isinstance(one, Structure) else one == other


def _are_all_among(
    some: Iterable[Structure | None], others: Sequence[Structure]
) -> bool:
    """
    :return: Whether there is one like it among the others for each. There is none for
        what has no structure.
    """
    return all(
        each is not None and any(is_near(each, other) for other in others)
        for each in some
    )
