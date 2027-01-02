"""
How a step ended, and whose mistake it was if it did not end well.

The first rule that applies counts, and if none does, it stays open and counts against
nobody.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems import NOT_KNOWN, Evidence, Standing, Statement
from typing_extensions import TYPE_CHECKING, Any, Hashable, Iterable, Sequence

from kr_systems.coordinator.experience import Otherwise
from kr_systems.coordinator.parts import (
    CheckedValue,
    Expected,
    Fact,
    Measured,
    OpenNumber,
    Reading,
    Said,
    Source,
    Value,
)
from kr_systems.coordinator.structure import Failure, in_order, rounded
from kr_systems.coordinator.words import Ended, Mistake

if TYPE_CHECKING:
    from kr_systems.coordinator.step import Step
    from kr_systems.coordinator.tracing import Trace


# %% what comes out


@dataclass(eq=False, kw_only=True)
class WasWrong(Statement):
    """
    Something that did not turn out as it was said, followed back to where it came from.

    Systems that only handed it on are named, and it is not their mistake.
    """

    what: str
    """
    What was said, and how it was instead.
    """

    origin: str
    """
    Who said it first.
    """

    is_a_fact: bool
    """
    Whether it is from the world or the plan, such as a note, and so no system has made
    the mistake.
    """

    passed_on_by: tuple[str, ...] = ()
    """
    The names of the systems that handed it on.
    """

    what_exactly: Otherwise | None = None
    """
    The same as an object, if it is about a value of a thing.
    """

    is_measured: bool = False
    """
    Whether it was measured.

    Otherwise it is what most likely was the reason.
    """

    rests_on: list[Statement] = field(default_factory=list)
    """
    The statements and values that were wrong because of it.
    """

    evidence: list[Evidence] = field(default_factory=list)
    """
    What was seen for it and against it.
    """

    def __str__(self) -> str:
        """
        :return: The was wrong in words.
        """
        through = ""
        if self.passed_on_by:
            through = f", handed on by {' and '.join(self.passed_on_by)}"
        was = "That was" if self.is_measured else "Most likely that was"
        return f"{self.what}. {was} from {self.origin}{through}"


@dataclass(eq=False, kw_only=True)
class Ending(Statement):
    """
    What became of a step.
    """

    step_name: str
    """
    The sort of step.
    """

    ended: Ended
    """
    How it ended.
    """

    source: str
    """
    The name of who has looked.
    """

    because: str
    """
    What was seen, in words.
    """

    mistake: Mistake | None = None
    """
    Whose mistake it was.

    None if nothing went wrong.
    """

    whose: str | None = None
    """
    The system, fact, field or motion that it was, if somebody can tell.
    """

    rests_on: list[Statement] = field(default_factory=list)
    """
    What it follows from.
    """

    not_shown: list[Expected] = field(default_factory=list)
    """
    What had to be so, and this source cannot show.
    """

    missed: frozenset[str] = frozenset()
    """
    What had to be so, and was looked up and is not.
    """

    decided: dict[str, Any] = field(default_factory=dict)
    """
    What was decided, by field.
    """

    was_wrong: list[WasWrong] = field(default_factory=list)
    """
    What turned out otherwise than said, also if the step ended well all the same.
    """

    checked: list[CheckedValue] = field(default_factory=list, repr=False)
    """
    The values that somebody went by and that were measured.
    """

    measured: Sequence[Measured] = ()
    """
    What was measured of the thing while the step was carried out, whether or not
    somebody had said anything about it.
    """

    failure: Failure = field(
        default_factory=lambda: Failure(decided=(), missed=()), repr=False
    )
    """
    What was decided and what did not come out, as objects.
    """

    trace: Trace | None = field(default=None, repr=False)
    """
    If nobody could tell why it went wrong: what that says of what it rested on.
    """

    noticed_before: tuple[Otherwise, ...] = ()
    """
    For a step from an earlier time, what of :attr:`was_wrong` was kept.
    """

    def __str__(self) -> str:
        """
        :return: The ending in words.
        """
        described = f"{self.step_name} ended {self.ended}: {self.because}"
        if self.mistake:
            described += f"; {self.mistake}" + (
                f" ({self.whose})" if self.whose else ""
            )
        if self.not_shown:
            unseen = ", ".join(map(str, self.not_shown))
            described += f"; {self.source} cannot show whether: {unseen}"
        noticed = (
            f"; on the way: {each}" for each in (*self.was_wrong, *self.noticed_before)
        )
        return described + "".join(noticed)


# %% following a mistake back


@dataclass(kw_only=True)
class FollowingBack:
    """
    Finds whose mistake each thing was that turned out wrong.

    What a system worked out from a wrong value is the mistake of whoever that value is
    from. If several systems had it from the same source, it is one mistake.
    """

    contradicted: Sequence[Said]
    """
    What the systems themselves say has turned out wrong.
    """

    checked: Sequence[CheckedValue]
    """
    The values that were measured.
    """

    _found: dict[Hashable, WasWrong] = field(default_factory=dict, init=False)
    """
    The mistakes so far, by where they came from.
    """

    def find_mistakes(self) -> list[WasWrong]:
        """
        :return: Every mistake once.
        """
        for each in self.checked:
            if not each.agrees:
                self._add_wrong_value(checked=each)
        for each in self.contradicted:
            self._add_wrong_statement(said=each)
        return [*self._found.values()]

    def _add_wrong_value(self, *, checked: CheckedValue) -> None:
        """
        Adds that a value was measured, and is otherwise.
        """
        value = checked.value
        what = (
            f"{value.property_name.replace('_', ' ')} of {value.thing} was said to be "
            f"{rounded(value.value)}, and was {rounded(checked.measured.value)}"
        )
        for origin in value.origins:
            mistake = self._mistake_from(origin=origin, what=what, is_measured=True)
            self._add_to(mistake=mistake, through=value.passed_on_by, rests_on=value)
            self._specify(
                mistake=mistake, origin=origin, measured=checked.measured.value
            )

    def _add_wrong_statement(self, *, said: Said) -> None:
        """
        Adds that a statement was wrong.

        If the value that it went by was measured and is right, the reason was something
        else, and it counts as the system's own mistake.
        """
        value = said.went_by
        if value is None or (value.thing, value.property_name) in self._measured_right:
            mistake = self._found.setdefault(
                (said.expert.name, said.words),
                WasWrong(what=said.words, origin=said.expert.name, is_a_fact=False),
            )
            mistake.rests_on.append(said)
            return
        subject = value.property_name.replace("_", " ")
        for origin in value.origins:
            source = "told" if origin.is_a_fact else "said"
            mistake = self._mistake_from(
                origin=origin,
                what=f"{said.words}, so {subject} was not as {source}",
                is_measured=False,
            )
            through = [said.expert.name, *value.passed_on_by]
            self._add_to(mistake=mistake, through=through, rests_on=said)
            self._specify(mistake=mistake, origin=origin, measured=None)

    @property
    def _measured_right(self) -> set[tuple[str, str]]:
        """
        By thing and property, what was measured and is as everybody said.
        """
        by_verdict: dict[bool, set[tuple[str, str]]] = {True: set(), False: set()}
        for each in self.checked:
            by_verdict[each.agrees].add((each.value.thing, each.value.property_name))
        return by_verdict[True] - by_verdict[False]

    def _mistake_from(self, *, origin: Value, what: str, is_measured: bool) -> WasWrong:
        """
        :return: The mistake that a value is, whether it was found before or is new.
        """
        key = origin.source, origin.property_name, origin.thing
        new = WasWrong(
            what=what,
            origin=origin.source,
            is_a_fact=origin.is_a_fact,
            is_measured=is_measured,
        )
        return self._found.setdefault(key, new)

    @staticmethod
    def _add_to(
        *, mistake: WasWrong, through: Iterable[str], rests_on: Statement
    ) -> None:
        """
        Adds who else handed on a mistake, and what else was wrong because of it.
        """
        others = (name for name in through if name != mistake.origin)
        mistake.passed_on_by = tuple(dict.fromkeys([*mistake.passed_on_by, *others]))
        mistake.rests_on.append(rests_on)

    @staticmethod
    def _specify(*, mistake: WasWrong, origin: Value, measured: Any) -> None:
        """
        Writes down as an object what exactly was wrong.
        """
        if mistake.what_exactly is not None:
            measured = mistake.what_exactly.measured
        mistake.what_exactly = Otherwise(
            kind=origin.kind,
            property=origin.property_name,
            said=origin.value,
            measured=measured,
            origin=origin.source_in_general,
            is_a_fact=origin.is_a_fact,
            passed_on_by=mistake.passed_on_by,
        )


# %% judging


@dataclass(kw_only=True)
class Judging:
    """
    Holds a step that is over against what was written down before it.
    """

    step: Step
    """
    The step.
    """

    done: bool
    """
    Whether the action says that it is done.
    """

    source: Source
    """
    Who looks.
    """

    failure: str
    """
    Why the action is not done.
    """

    wrong_facts: Sequence[Fact]
    """
    What turned out not to be so in the world.
    """

    contradicted: list[Said] = field(default_factory=list, init=False)
    """
    What the systems themselves say has turned out wrong.
    """

    was_wrong: list[WasWrong] = field(default_factory=list, init=False)
    """
    Whose mistakes these are.
    """

    def judge(self) -> Ending:
        """
        Looks everything up, and adds what it shows to all that was said and decided.

        :return: How the step ended.
        """
        self._look_up()
        experts = self.step.experts
        self.contradicted = [
            said
            for expert in experts
            for said in expert.look_back(step=self.step, source=self.source)
        ]
        checked = self._check_values()
        following = FollowingBack(contradicted=self.contradicted, checked=checked)
        self.was_wrong = following.find_mistakes()
        ending = self._ending()
        ending.was_wrong, ending.checked = self.was_wrong, checked
        self._add_evidence(ending=ending)
        return ending

    def _look_up(self) -> None:
        """
        Finds out what the source can show of what the step had to lead to.
        """
        for fact in self.wrong_facts:
            fact.evidence.append(
                self._evidence(agrees=False, what=self.failure or "it was not so")
            )
        for each in self.step.expected:
            if each.measure.kind not in self.source.shows:
                continue
            observation = each.measure.look(self.step)
            each.seen, each.found = observation.words, observation.holds
            if each.found is not NOT_KNOWN:
                each.found = bool(each.found)
                each.evidence.append(self._evidence(agrees=each.is_met, what=each.seen))

    def _evidence(self, *, agrees: bool, what: str) -> Evidence:
        """
        :return: Something that the source has shown.
        """
        return self.source.evidence(agrees=agrees, what=what)

    def _check_values(self) -> list[CheckedValue]:
        """
        :return: What was measured, held against everybody who said something about it,
            and against where they have it from.
        """
        found = []
        experts = self.step.experts
        for measured in (
            each
            for expert in experts
            for each in expert.measured(step=self.step, source=self.source)
        ):
            subject = measured.thing, measured.property_name
            for value in self.step.values:
                if (value.thing, value.property_name) != subject or value.value is None:
                    continue
                agrees = value.agrees_with(measured=measured.value)
                evidence = self._evidence(
                    agrees=agrees, what=f"{measured.value} was measured, {measured.how}"
                )
                for each in {id(one): one for one in (value, *value.origins)}.values():
                    each.evidence.append(evidence)
                found.append(
                    CheckedValue(value=value, measured=measured, agrees=agrees)
                )
        return found

    @property
    def _missed(self) -> list[Expected]:
        """
        What had to be so, and is not.
        """
        return [each for each in self.step.expected if each.is_met is False]

    def _ending(self) -> Ending:
        """
        :return: How the step ended, with what was decided and what did not come out.
        """
        ending = (
            self._good_ending()
            if self.done and not self._missed
            else self._bad_ending()
        )
        step, missed = self.step, self._missed
        ending.not_shown = [each for each in step.expected if each.is_met is NOT_KNOWN]
        ending.missed = frozenset(map(str, missed))
        ending.decided = {name: each.value for name, each in step.decisions.items()}
        ending.failure = Failure(
            decided=in_order(
                step.decided_structure(decision=each)
                for each in step.decisions.values()
            ),
            missed=in_order(
                step.measured_result(measure_name=each.measure.name) for each in missed
            ),
        )
        return ending

    def _good_ending(self) -> Ending:
        """
        :return: That everything is as it had to be, or that nobody can tell.
        """
        seen = [each for each in self.step.expected if each.is_met is True]
        ending = Ending(
            step_name=self.step.name,
            ended=Ended.CANNOT_TELL,
            source=self.source.name,
            because="nothing that had to be so could be looked up",
        )
        if not seen:
            return ending
        decisions = self.step.decisions.values()
        is_first_choice = all(each.is_first_choice for each in decisions)
        ending.ended = Ended.AS_WANTED if is_first_choice else Ended.SECOND_BEST
        ending.because = "; ".join(each.seen for each in seen)
        ending.rests_on = [*seen]
        return ending

    def _bad_ending(self) -> Ending:
        """
        :return: That something is not as it had to be, with whose mistake that was.
        """
        reasons = [each.seen for each in self._missed]
        if self.failure:
            reasons.insert(0, self.failure)
        ending = Ending(
            step_name=self.step.name,
            ended=Ended.NOT_AS_WANTED if self.done else Ended.NOT_DONE,
            source=self.source.name,
            because="; ".join(reasons) or "it did not end",
        )
        self._blame(ending=ending)
        return ending

    def _blame(self, *, ending: Ending) -> None:
        """
        Finds out whose mistake it was, by the first rule that applies.
        """
        decisions = self.step.decisions.values()
        lost = [each for each in decisions if each.reached_the_action is False]
        wrong_origins = [
            each
            for each in self.was_wrong
            if each.is_a_fact and (each.is_measured or self.done)
        ]
        used = [
            reading.said
            for decision in decisions
            for reading in decision.rests_on
            if isinstance(reading, Reading)
        ]
        if self.wrong_facts:
            ending.mistake = Mistake.A_FACT
            ending.whose = "; ".join(each.words for each in self.wrong_facts)
            ending.rests_on = [*self.wrong_facts]
        elif lost:
            ending.mistake = Mistake.THE_WAY
            ending.whose = ", ".join(each.field for each in lost)
            ending.rests_on = [*lost]
        elif wrong_origins:
            ending.mistake = Mistake.A_FACT
            ending.whose = ", ".join(
                dict.fromkeys(each.origin for each in wrong_origins)
            )
            ending.rests_on = [*wrong_origins]
        elif not self.done:
            ending.mistake = Mistake.THE_MOTION
            ending.whose = self.failure or None
        elif self.was_wrong:
            ending.mistake = Mistake.A_STATEMENT
            ending.whose = ", ".join(
                dict.fromkeys(each.origin for each in self.was_wrong)
            )
            ending.rests_on = [*self.was_wrong, *self.contradicted]
        elif used and all(each.standing is Standing.AGREED for each in used):
            ending.mistake = Mistake.THE_COORDINATOR
            ending.whose = "the coordinator"
            ending.rests_on = [*used, *self._missed]
        else:
            ending.mistake = Mistake.OPEN
            ending.rests_on = [*self._missed]

    def _add_evidence(self, *, ending: Ending) -> None:
        """
        Adds what the ending says to the coordinator's own decisions and readings.

        That is nothing if it was somebody else's mistake, and nothing that the source
        could not have shown.
        """
        is_well = ending.ended.is_well
        if is_well or ending.mistake is Mistake.THE_COORDINATOR:
            for decision in self.step.decisions.values():
                found = self.step.open_field(name=decision.field)
                if (
                    isinstance(found, OpenNumber)
                    and found.shown_by not in self.source.shows
                ):
                    continue
                decision.evidence.append(
                    self._evidence(agrees=is_well, what=ending.because)
                )
        if (
            ending.mistake is not None
            and ending.mistake.says_nothing_about_who_was_right
        ):
            return
        for shown in self.step.shown_readings:
            outcome = "so" if shown.is_met else "not so"
            shown.reading.evidence.append(
                self._evidence(
                    agrees=shown.was_right,
                    what=f"{shown.reading.would_show}: {outcome}",
                )
            )
