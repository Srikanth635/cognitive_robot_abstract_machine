"""
Where each value of an offered action comes from, and why a step was not offered any.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from kr_systems.coordinator import By, Decision
from kr_systems.coordinator.parts import Reading
from kr_systems.cram_interface.actions import Action
from kr_systems import Standing, Statement
from typing_extensions import Any, Self


class Basis(StrEnum):
    """
    What a value rests on.
    """

    GIVEN = "given"
    """
    The plan says so.
    """

    MEASURED = "measured"
    """
    Seen in the digital twin, or worked out from it by CRAM.
    """

    KNOWN = "known"
    """
    A knowledge system says so, and has it from no language model.
    """

    SUPPORTED_HYPOTHESIS = "supported hypothesis"
    """
    A language model said it, and earlier runs agree.
    """

    OPEN_HYPOTHESIS = "open hypothesis"
    """
    A language model said it, and nobody has checked.
    """

    DOUBTED_HYPOTHESIS = "doubted hypothesis"
    """
    A language model said it, and some runs disagree.
    """

    PASSED_ON = "passed on"
    """
    Another backend chose it.
    """

    PRECAUTION = "precaution"
    """
    A system that could have warned broke, so it is as careful as can be.
    """

    DEFAULT = "default"
    """
    Nobody had a reason to change it.
    """

    @classmethod
    def from_decision(cls, *, decision: Decision) -> Self:
        """
        One word of a language model among the reasons, or something that was only
        carried over, makes the whole a hypothesis, and the least supported of them says
        which.

        :return: What a decision of the coordinator rests on.
        """
        if decision.settled_by is By.USUAL:
            return cls.DEFAULT
        if decision.settled_by is By.PRECAUTION:
            return cls.PRECAUTION
        if decision.settled_by is By.NOBODY:
            return cls.PASSED_ON
        said = [
            each
            for reason in decision.rests_on
            for each in _statements_behind(reason=reason)
            if each.said_by is not None or each.is_carried_over
        ]
        if decision.said_by is not None:
            said.append(decision)
        if not said:
            is_seen = decision.settled_by is By.WORLD
            return cls.MEASURED if is_seen else cls.KNOWN
        standings = {each.standing for each in said}
        if standings & {Standing.MIXED, Standing.DISAGREED}:
            return cls.DOUBTED_HYPOTHESIS
        if standings == {Standing.AGREED}:
            return cls.SUPPORTED_HYPOTHESIS
        return cls.OPEN_HYPOTHESIS


def _statements_behind(*, reason: Statement) -> list[Statement]:
    """
    :return: A reason, and what was said if it is a reading of that. A system can also
        say something in words alone, with no statement behind it.
    """
    if not isinstance(reason, Reading) or reason.said.original is None:
        return [reason]
    return [reason, reason.said.original]


@dataclass(eq=False, kw_only=True)
class ResolvedValue:
    """
    One value of an action that was offered.
    """

    action: type[Action]
    """
    The class of the action that the value stands in.
    """

    offered_in: Action
    """
    The action that was offered.
    """

    field_name: str
    """
    The field, or the name of the way in which it is done.
    """

    value: Any
    """
    The value.
    """

    basis: Basis
    """
    What it rests on.
    """

    because: str = ""
    """
    The reason, in words.
    """

    decision: Decision | None = None
    """
    The decision of the coordinator behind it, if there is one.
    """

    chosen_by: str = ""
    """
    The name of the backend that chose it, if it was passed on.
    """

    is_risk_known: bool = True
    """
    Whether anybody could tell if something may break or spill because of it.
    """


class StopReason(StrEnum):
    """
    Why nothing is offered for a step, or nothing more.
    """

    RISK_OF_DAMAGE = "risk of damage"
    """
    Every option that is left was warned of.
    """

    DAMAGE_HAPPENED = "damage happened"
    """
    Something was spilled or has fallen, or that cannot be ruled out after a warning.
    """

    NOTHING_POSSIBLE = "nothing possible"
    """
    The world rules out every option.
    """

    NOBODY_CAN_FILL = "nobody can fill it"
    """
    A value is needed that no system and no other backend can find.
    """

    ALL_TRIED = "all tried"
    """
    Everything that was offered failed.
    """


@dataclass(eq=False, kw_only=True)
class Stop:
    """
    That a step was offered nothing, or nothing more.
    """

    action: type[Action]
    """
    The class of the action.
    """

    reason: StopReason
    """
    What sort of reason it is.
    """

    because: str
    """
    The reason in words.
    """

    is_in_trial: bool
    """
    Whether it was only in a copy of the world.
    """


@dataclass(eq=False, kw_only=True)
class BackendMemory:
    """
    Every value that was offered and every stop, to be asked with EQL.
    """

    values: list[ResolvedValue] = field(default_factory=list)
    """
    The values, in the order in which they were offered.
    """

    stops: list[Stop] = field(default_factory=list)
    """
    The stops, in their order.
    """

    def values_of(self, *, action: Action) -> dict[str, ResolvedValue]:
        """
        :return: By the field, the values of an action that was offered.
        """
        return {
            each.field_name: each for each in self.values if each.offered_in is action
        }
