"""
Whom to trust for which sort of question, learned from the times when two systems wanted
something different and it turned out who was right.

It only changes who counts as the expert: the world and warnings come before that. Each
change can be undone, and falls back by itself if later observations speak against it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from math import comb

from kr_systems.knowledge_core import Evidence, Learned, Statement
from typing_extensions import Sequence

from kr_systems.coordinator_oo.exceptions import NotPartOfClash
from kr_systems.coordinator_oo.parts import Source


class KeptByCoordinator(StrEnum):
    """
    What the coordinator keeps in a file of its own.
    """

    CLASHES = "clashes"
    """
    Who wanted what, and who was right.
    """

    UNDONE = "undone"
    """
    Which changes of trust somebody has taken back.
    """

    OWN_DOING = "own_doing"
    """
    What the robot itself has put somewhere.
    """


def how_sure(right: int, wrong: int) -> float:
    """
    :return: How sure it is that somebody who was right so often is right more often than
        not, if nothing was known before (Bayes with a uniform prior).
    """
    tries = right + wrong + 1
    return sum(comb(tries, each) for each in range(right + 1)) / 2**tries


@dataclass(eq=False, kw_only=True)
class Clash(Statement):
    """
    One time that two systems wanted something different.
    """

    key: str
    """
    What it is found by in the file.
    """

    sort: str
    """
    The sort of question, such as ``goal_pose of PlaceAction``.
    """

    followed: str
    """
    The name of the system that was followed.
    """

    other: str
    """
    The name of the other system.
    """

    chosen: str
    """
    What was done.
    """

    instead: str | None
    """
    What the other wanted.

    None if it was only against what was done.
    """

    situation: str
    """
    What the world was like.

    The same situation in the same simulation shows the same again, and counts once.
    """

    would_show: str | None = None
    """
    What one would have to look up to tell who was right.
    """

    right: str | None = None
    """
    Who was right.

    None as long as nobody can tell.
    """

    shown_by: str = ""
    """
    Who or what has shown it.
    """

    what: str = ""
    """
    What showed it, in words.
    """

    when: int = 0
    """
    The number of the clash, in the order in which they were settled.
    """

    @property
    def evidence(self) -> Sequence[Evidence]:
        """
        What was seen for and against having followed the one that was followed.
        """
        if self.right is None:
            return ()
        is_well = self.right == self.followed
        return (Evidence(agrees=is_well, what=self.what, source=self.shown_by),)

    def __str__(self) -> str:
        """
        :return: The clash in words.
        """
        wanted = f"wanted {self.instead}" if self.instead else "was against it"
        outcome = "nobody can tell yet who was right"
        if self.right:
            outcome = f"{self.right} was right: {self.what}"
        return (
            f"{self.sort}: {self.chosen} as {self.followed} said, and {self.other} "
            f"{wanted}; {outcome}"
        )


@dataclass(eq=False, kw_only=True)
class TrustChange(Statement):
    """
    That one system counts more than another for one sort of question.
    """

    sort: str
    """
    The sort of question.
    """

    trusted: str
    """
    The name of the system that counts more.
    """

    over: str
    """
    The name of the system that counts less.
    """

    clashes: tuple[Clash, ...]
    """
    What it rests on.
    """

    is_undone: bool = False
    """
    Whether somebody has taken it back.
    """

    @property
    def times_right(self) -> int:
        """
        In how many of the clashes the trusted system was right.
        """
        return sum(each.right == self.trusted for each in self.clashes)

    @property
    def sure(self) -> float:
        """
        How sure it is that the trusted system is right more often, from 0 to 1.
        """
        return how_sure(self.times_right, len(self.clashes) - self.times_right)

    @property
    def evidence(self) -> list[Evidence]:
        """
        Each clash, as something that was seen for the change or against it.
        """
        return [
            Evidence(
                agrees=each.right == self.trusted, what=str(each), source=each.shown_by
            )
            for each in self.clashes
        ]

    def __str__(self) -> str:
        """
        :return: The trust change in words.
        """
        undone = " (undone)" if self.is_undone else ""
        return (
            f"for {self.sort}, {self.trusted} is trusted more than {self.over}: right "
            f"{self.times_right} of {len(self.clashes)} times, {self.sure:.0%} sure{undone}"
        )


@dataclass(frozen=True, kw_only=True)
class Rivalry:
    """
    Two systems that can both be asked for one sort of question.
    """

    system: str
    """
    The name of the system that might count more.
    """

    over: str
    """
    The name of the system that it might count more than.
    """

    sort: str
    """
    The sort of question.
    """

    def __str__(self) -> str:
        """
        :return: The rivalry in words.
        """
        return f"{self.system} over {self.over} for {self.sort}"


@dataclass(kw_only=True)
class Trust:
    """
    What was learned about whom to trust.

    It follows from the clashes, so nothing can get out of step with its evidence.
    """

    memory: Learned
    """
    Where the clashes are kept.
    """

    sure_enough: float = 0.95
    """
    How sure it has to be that one system is right more often than the other.

    With 0.95, it takes four clashes in a row, or more if both are right at times.
    """

    _clashes: dict[str, Clash] = field(default_factory=dict, init=False)
    """
    All clashes, by their key.
    """

    def __post_init__(self) -> None:
        """
        Reads the clashes and changes of earlier runs.
        """
        self._clashes = {
            key: Clash(key=key, **entry["answer"])
            for key, entry in self.memory[KeptByCoordinator.CLASHES].items()
        }

    @property
    def clashes(self) -> list[Clash]:
        """
        Every time that two systems wanted something different.
        """
        return [*self._clashes.values()]

    def note(self, **about: str | None) -> Clash:
        """
        Keeps that two systems wanted something different, whoever turns out to be
        right.

        :param about: The fields of the clash.
        :return: The clash.
        """
        clash = Clash(key=str(uuid.uuid4()), **about)
        self._clashes[clash.key] = clash
        self._keep(clash=clash)
        return clash

    def settle(
        self, *, clash: Clash, right: str, what: str, source: Source | str
    ) -> None:
        """
        Keeps who was right.

        :param right: The name of the one that was right.
        :param what: What showed it, in words.
        :param source: Who or what has shown it.
        :raises NotPartOfClash: If the clash was between two others.
        """
        if right not in (clash.followed, clash.other):
            raise NotPartOfClash(system_name=right, clash=clash)
        clash.right, clash.what, clash.shown_by = right, what, str(source)
        clash.when = 1 + max(each.when for each in (clash, *self.clashes))
        self._keep(clash=clash)

    def leads(self, *, system: str, over: str, sort: str) -> bool:
        """
        :param over: The system that is the expert.
        :param sort: The sort of question.
        :return: Whether a system has earned to count more than the expert.
        """
        return self._change_that_holds(system=system, over=over, sort=sort) is not None

    def order_of_systems(
        self, *, names: Sequence[str], usual: str, sort: str
    ) -> list[str]:
        """
        :param names: The systems that can be listened to.
        :param usual: The one of them that is the expert.
        :param sort: The sort of question.
        :return: Them in the order in which they are listened to. Those that have earned
            to count more than the expert come before it, and the others after it.
        """
        leading = {}
        for name in names:
            change = self._change_that_holds(system=name, over=usual, sort=sort)
            if name != usual and change is not None:
                leading[name] = change.sure
        before = sorted(leading, key=lambda each: -leading[each])
        behind = [each for each in names if each != usual and each not in leading]
        return [*before, usual, *behind]

    @property
    def changes(self) -> list[TrustChange]:
        """
        Every change that holds, and every one that somebody has undone, as it was then.
        """
        found = []
        for rivalry in self._rivalries:
            until = self._undone_until(rivalry=rivalry)
            undone = self._change_between(rivalry=rivalry, until=until)
            holding = self._change_between(rivalry=rivalry, after=until)
            for change in (undone, holding):
                if change is None or change.sure < self.sure_enough:
                    continue
                change.is_undone = change is undone
                found.append(change)
        return found

    @property
    def _rivalries(self) -> list[Rivalry]:
        """
        Who might count more than whom, by the clashes that are settled.
        """
        pairs = (
            Rivalry(system=system, over=over, sort=clash.sort)
            for clash in self.clashes
            if clash.right
            for system, over in (
                (clash.other, clash.followed),
                (clash.followed, clash.other),
            )
        )
        return [*dict.fromkeys(pairs)]

    def undo(self, *, change: TrustChange) -> None:
        """
        Takes back a change.

        What it rested on does not count any more, and is kept, so that one can still
        ask for it.
        """
        last = max(each.when for each in change.clashes)
        rivalry = Rivalry(system=change.trusted, over=change.over, sort=change.sort)
        self.memory.note(
            KeptByCoordinator.UNDONE, str(rivalry), {"until": last}, "a person"
        )

    def _change_that_holds(
        self, *, system: str, over: str, sort: str
    ) -> TrustChange | None:
        """
        :return: Why one system counts more than another; none if it does not.
        """
        rivalry = Rivalry(system=system, over=over, sort=sort)
        after = self._undone_until(rivalry=rivalry)
        change = self._change_between(rivalry=rivalry, after=after)
        return (
            change if change is not None and change.sure >= self.sure_enough else None
        )

    def _change_between(
        self, *, rivalry: Rivalry, after: int = 0, until: int | None = None
    ) -> TrustChange | None:
        """
        Finds what the clashes of two systems say.

        Those of the same situation, shown by the same source, count once, and the
        latest does.

        :param after: The number of the last clash that does not count any more.
        :param until: The number of the last clash that counts, if not all do.
        :return: The change, however sure it is; none if there was no clash.
        """
        counted: dict[tuple[str, str], Clash] = {}
        for each in sorted(self.clashes, key=lambda each: each.when):
            is_theirs = {each.followed, each.other} == {rivalry.system, rivalry.over}
            is_in_time = each.when > after and (until is None or each.when <= until)
            if each.right and each.sort == rivalry.sort and is_theirs and is_in_time:
                counted[each.situation, each.shown_by] = each
        if not counted:
            return None
        return TrustChange(
            sort=rivalry.sort,
            trusted=rivalry.system,
            over=rivalry.over,
            clashes=tuple(counted.values()),
        )

    def _undone_until(self, *, rivalry: Rivalry) -> int:
        """
        :return: The number of the last clash that somebody has taken out of account.
        """
        entry = self.memory[KeptByCoordinator.UNDONE].get(str(rivalry))
        return entry["answer"]["until"] if entry else 0

    def _keep(self, *, clash: Clash) -> None:
        """
        Writes a clash into the file.
        """
        kept = {name: value for name, value in vars(clash).items() if name != "key"}
        by = clash.shown_by or "the coordinator"
        self.memory.note(KeptByCoordinator.CLASHES, clash.key, kept, by)
