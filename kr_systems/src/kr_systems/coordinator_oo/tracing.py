"""
Following a step that went wrong back to what it rested on.

One failure proves nothing wrong. What can be told is what the failures have in common,
and that no step that went well has rested on:

* a result that never came out, however the step was done, may never have been needed;
* a statement that every failure rested on, and no success, is doubted if it is the only
  one. Several of them stay suspected, and the next steps tell them apart;
* if none is left, everything held, and something is missing that nobody has thought of.

No model is asked here. What is missing is kept as a :class:`~kr_systems.coordinator_oo.experience.
KnownGap`, and before the next such step a model is asked about that and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_core import Statement, Surprise
from typing_extensions import TYPE_CHECKING, Iterable, Sequence

from kr_systems.coordinator_oo.parts import Reading
from kr_systems.coordinator_oo.structure import ReliedOn, Structure, in_order
from kr_systems.coordinator_oo.words import Ended, Mistake

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.experience import KnownEnding
    from kr_systems.coordinator_oo.step import Step


def relied_on(*, step: Step) -> dict[ReliedOn, list[Reading]]:
    """
    :return: What the decisions of a step rest on, also what took options away, each
        with the readings that say so.
    """
    found: dict[ReliedOn, list[Reading]] = {}
    for decision in step.decisions.values():
        behind = (each for some in decision.left_out.values() for each in some)
        for each in (*decision.rests_on, *behind):
            if not isinstance(each, Reading) or each.said.what is None:
                continue
            what = ReliedOn(system=each.said.expert.name, what=each.said.what)
            readings = found.setdefault(what, [])
            if each not in readings:
                readings.append(each)
    return found


@dataclass(eq=False, kw_only=True)
class Trace(Statement):
    """
    What a step that went wrong says of what it rested on.
    """

    step_name: str
    """
    The sort of step.
    """

    never_came_out: tuple[Structure, ...] = ()
    """
    What had to be so, and has not been so after any such step that was done.
    """

    suspected: tuple[ReliedOn, ...] = ()
    """
    What all failures that nobody can explain rested on, and no success.
    """

    doubted: ReliedOn | None = None
    """
    The one that is left of these, once there was more than one failure.
    """

    surprises: tuple[Surprise, ...] = ()
    """
    What was measured on the things before the step, and is not as expected of them.
    """

    missing: tuple[Structure, ...] = ()
    """
    What did not come out although nothing that was relied on is suspected.
    """

    @property
    def open_results(self) -> tuple[Structure, ...]:
        """
        What did not come out, and is worth a question.
        """
        return in_order({*self.never_came_out, *self.missing})

    def __str__(self) -> str:
        """
        :return: The trace in words.
        """
        parts = [
            ("never came out", self.never_came_out),
            ("doubted", (self.doubted,) if self.doubted else ()),
            ("suspected", () if self.doubted else self.suspected),
            ("not as expected", self.surprises),
            ("nobody has thought of what it takes for", self.missing),
        ]
        described = (f"{name}: {', '.join(map(str, some))}" for name, some in parts if some)
        return f"{self.step_name}: " + ("; ".join(described) or "nothing to be told yet")


@dataclass(kw_only=True)
class Tracing:
    """
    Compares how a step ended with how others of its sort did.
    """

    now: KnownEnding
    """
    How the step ended.
    """

    earlier: Sequence[KnownEnding]
    """
    How others ended.
    """

    surprises: Sequence[Surprise] = ()
    """
    What was not as expected of the things.
    """

    enough_failures: int = field(default=2)
    """
    From how many failures on something is doubted. After one, nobody can tell.
    """

    def trace(self) -> Trace | None:
        """
        :return: What can be told; None if it went well or somebody else is to blame.
        """
        if not self._is_unexplained(ending=self.now):
            return None
        never = self._never_came_out()
        left = [each for each in self.now.missed if each not in never]
        suspected = self._suspected()
        failures = 1 + len(self._same_failures)
        is_sure = len(suspected) == 1 and failures >= self.enough_failures
        return Trace(
            step_name=self.now.situation.action,
            never_came_out=never,
            suspected=suspected,
            doubted=suspected[0] if is_sure and left else None,
            surprises=tuple(self.surprises),
            missing=() if suspected or self.surprises else in_order(left),
        )

    @staticmethod
    def _is_unexplained(*, ending: KnownEnding) -> bool:
        """
        :return: Whether the action was done, something did not come out, and nobody
            could tell why. If the motion failed, what it left behind shows nothing.
        """
        return ending.ended is Ended.NOT_AS_WANTED and ending.mistake in (
            Mistake.OPEN,
            Mistake.THE_COORDINATOR,
        )

    @property
    def _alike(self) -> list[KnownEnding]:
        """
        How the same action ended before.
        """
        action = self.now.situation.action
        return [each for each in self.earlier if each.situation.action == action]

    @property
    def _same_failures(self) -> list[KnownEnding]:
        """
        Earlier ones that nobody could explain, in which some of the same was missed.
        """
        return [
            each
            for each in self._alike
            if self._is_unexplained(ending=each) and {*each.missed} & {*self.now.missed}
        ]

    def _never_came_out(self) -> tuple[Structure, ...]:
        """
        :return: What was missed now and in each earlier step that was done.
        """
        done = [
            each for each in self._alike if each.ended.is_well or each.missed
        ]
        done = [each for each in done if each.ended is not Ended.NOT_DONE]
        return in_order(
            result
            for result in self.now.missed
            if 1 + sum(result in each.missed for each in done) >= self.enough_failures
            and not any(result in each.came_out for each in done)
        )

    def _suspected(self) -> tuple[ReliedOn, ...]:
        """
        :return: What the failures have in common, and no success has rested on.
        """
        cleared = _all_of(each.rested_on for each in self._alike if each.ended.is_well)
        suspected = {*self.now.rested_on} - cleared
        for each in self._same_failures:
            if each.rested_on:  # files from before do not say
                suspected &= {*each.rested_on}
        return in_order(suspected)


def _all_of(some: Iterable[Iterable[ReliedOn]]) -> set[ReliedOn]:
    """
    :return: Everything that is in any of them.
    """
    return {each for one in some for each in one}
