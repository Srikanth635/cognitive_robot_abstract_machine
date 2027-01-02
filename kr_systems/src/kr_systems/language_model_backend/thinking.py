"""
What is decided for one statement, and in which order its options are tried.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

from kr_systems.coordinator import (
    By,
    Cause,
    Coordinator,
    Decision,
    FailedValue,
    OpenNumber,
    Says,
    Source,
)
from kr_systems.coordinator.cram import FollowingExpert, Helpers, OneAction
from kr_systems.coordinator.cram.action.one_action import AsDecided
from kr_systems.coordinator.cram.action.ways import transformations
from kr_systems.cram_interface.actions import Action
from kr_systems.cram_interface.plans import PlanTransformation
from kr_systems.cram_interface.statecharts import TickingExecutorExtension
from typing_extensions import TYPE_CHECKING, Sequence

from kr_systems.language_model_backend.filling import Filling
from kr_systems.language_model_backend.values import StopReason

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.why_it_failed import WatchedTry


@dataclass(kw_only=True, eq=False)
class Thought:
    """
    One statement with everything that the coordinator decided for it.

    The options are ranked before any of them is tried, so that no language model is
    needed once the robot moves.
    """

    filling: Filling
    """
    The statement, and how it is filled.
    """

    one: OneAction
    """
    The action, with the step of the coordinator.
    """

    helpers: Helpers
    """
    What the careful ways share.
    """

    is_at_home: bool
    """
    Whether it is about the world that the plan is really carried out in, and not about
    a copy for a trial.
    """

    most_options: int = 4
    """
    How many options are ranked beforehand.
    """

    ranked: list[Decision] = field(default_factory=list, init=False)
    """
    What to try, the best first.
    """

    _after_the_last: Decision | None = field(default=None, init=False, repr=False)
    """
    What was decided once every ranked option was used up.
    """

    replaced: dict[str, list[float]] = field(default_factory=dict, init=False)
    """
    By name, the numbers that were decided when a try failed.
    """

    watch: WatchedTry | None = field(default=None, init=False, repr=False)
    """
    Whoever looks on what touches what, if the simulation knows forces.
    """

    is_over: bool = field(default=False, init=False)
    """
    Whether the step was finished.
    """

    is_stopped: bool = field(default=False, init=False)
    """
    Whether it turned out that something else is open that nobody can fill.
    """

    def __deepcopy__(self, memo: dict) -> Thought:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    @property
    def coordinator(self) -> Coordinator:
        """
        Whoever has decided.
        """
        return self.one.coordinator

    @property
    def last(self) -> Decision | None:
        """
        The decision that holds now for the open field; none if no field is open.
        """
        return self.one.step.decisions.get(self.one.open)

    # %% while the plan runs

    @functools.cached_property
    def transformations(self) -> list[PlanTransformation]:
        """
        Everything that may be added to the action.

        Each looks itself whether it was decided.
        """
        return [AsDecided(one=self.one), *transformations(self.one, self.helpers)]

    @functools.cached_property
    def followers(self) -> list[TickingExecutorExtension]:
        """
        Whoever sees what really ran.
        """
        return [
            self.one.follower,
            *(
                each.follow(one=self.one)
                for each in self.coordinator.experts
                if isinstance(each, FollowingExpert)
            ),
        ]

    def follow_anew(self) -> None:
        """
        Forgets what was seen of an attempt that failed, before the next one begins.
        """
        vars(self.one).pop("follower", None)
        vars(self).pop("followers", None)
        self.watch = self.one.weighing = None

    def learn_from_try(
        self, *, worked: bool, source: Source, causes: Sequence[Cause] = ()
    ) -> list[FailedValue]:
        """
        Has the coordinator learn from one try, while the statement is not over yet.
        What did not work is decided anew, and holds for every candidate from now on.

        :param worked: Whether the try ended as wanted.
        :param source: Who has tried it.
        :param causes: What most likely made it fail.
        :return: What was kept of it.
        """
        step = self.one.step
        before = {**self.one.numbers_decided}
        kept = step.learn_from_try(worked=worked, source=source, causes=causes)
        if not worked:
            for name, number in before.items():
                self.replaced.setdefault(name, []).append(number)
            self.filling.drive_as_decided(one=self.one)
            self.follow_anew()
        return kept

    def write_new_numbers(self, *, action: Action) -> None:
        """
        A candidate can have been worked out before a number was decided anew.

        If it is to be as usual now, CRAM says how much that is.

        :param action: The action of the candidate that the coordinator was asked about.
        """
        now, said = self.one.numbers_decided, vars(action)
        for name, earlier in self.replaced.items():
            if name in said and said[name] in earlier:
                setattr(action, name, now.get(name))

    # %% deciding

    def prepare(self) -> None:
        """
        Has the coordinator decide everything, and rank the options.
        """
        self.one.step.prepare()
        self._rank()

    def look_again(self) -> None:
        """
        Looks at the world right before the action.

        If it is not as it was, the options are ranked anew, and how the action is done
        is decided anew.
        """
        before = self.last
        self.one.step.recheck()
        if self.last is not before:
            self._rank()

    def _rank(self) -> None:
        """
        Puts the options in their order, and leaves the best of them decided on.
        """
        step, name = self.one.step, self.one.open
        self.ranked = []
        while name is not None and self.last.chosen is not None:
            self.ranked.append(self.last)
            if len(self.ranked) == self.most_options:
                break
            step.next_best(field_name=name)
        self._after_the_last = self.last
        if self._knows_candidates and self.last.settled_by in (By.NOBODY, By.REASONING):
            self.ranked += self._undecided_options()
        for each in self.ranked:
            each.chosen.is_used_up = False
        if self.ranked:
            step.decisions[name] = self.ranked[0]

    @property
    def _knows_candidates(self) -> bool:
        """
        Whether the plan lists what comes into question, or CRAM does, as with grasps.

        Something that is put just anywhere may be in the way of somebody, so that is
        not left to chance.
        """
        one = self.one
        if one.open is None or self.last.chosen is not None:
            return False
        return one.is_a_grasp or one.listed is not None

    def _undecided_options(self) -> list[Decision]:
        """
        Nobody could say which of them is best, and nobody warned of them, so another
        backend would try them one by one.

        :return: The options that are left, in the order in which CRAM has them.
        """
        last = self.last
        used = {each.chosen.name for each in self.ranked}
        because = f"{last.because}, and nobody warned of it, so CRAM tries it"
        return [
            Decision(
                step=self.one.step,
                field=self.one.open,
                chosen=each,
                settled_by=By.NOBODY,
                because=because,
                left_out=last.left_out,
                earlier=last,
            )
            for each in self.one.step.options
            if each.name not in last.left_out and each.name not in used
        ]

    # %% why nothing is offered

    def reason_to_stop(self) -> tuple[StopReason, str] | None:
        """
        :return: Why the action must not begin, with the reason in words; none if it may.
        """
        if self.one.open is not None and not self.ranked:
            return self._why_nothing_was_chosen(decision=self.last)
        if self.one.step.holds_still_because:
            return StopReason.RISK_OF_DAMAGE, self.one.step.holds_still_because
        dangers = self.unsettled_dangers()
        if dangers:
            return StopReason.RISK_OF_DAMAGE, "; ".join(dangers)
        return None

    @property
    def is_nothing_possible(self) -> bool:
        """
        Whether the world allows none of the options as it is now.
        """
        why = self.reason_to_stop()
        return why is not None and why[0] is StopReason.NOTHING_POSSIBLE

    def reason_nothing_is_left(self) -> tuple[StopReason, str]:
        """
        :return: Why nothing more is offered after everything was tried.
        """
        decision = self._after_the_last
        is_nothing_left = decision is not None and decision.chosen is None
        if is_nothing_left and decision.settled_by is By.CARE:
            return StopReason.RISK_OF_DAMAGE, decision.because
        return StopReason.ALL_TRIED, "no candidate worked"

    @staticmethod
    def _why_nothing_was_chosen(*, decision: Decision) -> tuple[StopReason, str]:
        """
        :param decision: One that has chosen nothing.
        """
        reasons = {
            By.CARE: StopReason.RISK_OF_DAMAGE,
            By.WORLD: StopReason.NOTHING_POSSIBLE,
        }
        reason = reasons.get(decision.settled_by, StopReason.NOBODY_CAN_FILL)
        return reason, decision.because

    @property
    def undecided_numbers(self) -> list[Decision]:
        """
        The numbers that nobody could settle, so that the usual one stays.
        """
        decisions = self.one.step.decisions
        return [
            decisions[each.name]
            for each in self.one.step.to_decide
            if isinstance(each, OpenNumber)
            and each.name in decisions
            and not decisions[each.name].is_made
        ]

    def unsettled_dangers(self) -> list[str]:
        """
        :return: The certain warnings of lasting damage for whose sake a number would
            have to change, without anybody having found one, and what was worked out to
            do lasting damage in any case.
        """
        settings = self.one.step.settings.values()
        forbidden = [each.because for each in settings if not each.is_made]
        return forbidden + [
            f"nobody found a value for {decision.field}, and {reading}"
            for decision in self.undecided_numbers
            for reading in decision.readings
            if reading.about == decision.field
            and reading.cannot_be_undone
            and reading.is_certain
            and reading.says in (Says.AGAINST, Says.TAKE_CARE)
        ]

    @property
    def is_warned_of(self) -> bool:
        """
        Whether somebody said that something could happen that cannot be undone.
        """
        return any(each.cannot_be_undone for each in self.one.step.readings)

    # %% the end

    def finish(self, *, done: bool, failure: str = "") -> None:
        """
        Lets the coordinator learn from the step, once.

        :param done: Whether the action was done.
        :param failure: What went wrong, if something did.
        """
        if self.is_over:
            return
        self.is_over = True
        if self.is_at_home:
            self.one.finish(done=done, failure=failure)
