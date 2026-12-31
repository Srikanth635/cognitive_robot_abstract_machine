"""
What the robot can do, as the frames know it: an action of a frame, with something from
the digital twin in each of its roles, and with the hand that does it.

No action is written down in here. What one needs and what it changes is what its frame
says, in the terms of the digital twin (:mod:`kr_systems.planner.goals.meanings`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from krrood.entity_query_language.factories import ConditionType, and_, literal
from krrood.planning.assertive_knowledge_action import AssertiveKnowledgeAction
from krrood.planning.effect import Assignment, Effect
from kr_systems.knowledge_systems.frames.asking.known import KnownAction, KnownCondition
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from typing_extensions import Any, Self

from kr_systems.planner.goals.needs import Need, SlotValue, SpotOn


def name_of(filler: Any) -> str:
    """
    :return: What something in the digital twin is called.
    """
    if isinstance(filler, SpotOn):
        return filler.spot.label
    return filler.root.name.name


@dataclass(kw_only=True, eq=False)
class FrameAction(AssertiveKnowledgeAction):
    """
    An action of the frames that a hand of the robot can do with things that are here.
    """

    frame: KnownAction
    """
    The frame.
    """

    hand: EndEffector
    """
    The hand that does it.
    """

    fillers: Mapping[str, Any]
    """
    What plays each role, by the name of the role.
    """

    needed: tuple[Need, ...] = ()
    """
    What has to be so before it, each once, in the order in which it is seen to.
    """

    results: tuple[SlotValue, ...] = ()
    """
    What the slots of the frame hold afterwards.
    """

    changes: tuple[ConditionType, ...] = ()
    """
    The same as facts about the digital twin.
    """

    shown: tuple[Need, ...] = ()
    """
    How one sees afterwards that it has worked.
    """

    not_checked: tuple[KnownCondition, ...] = ()
    """
    What the frame says that it needs as well, and the digital twin cannot tell.
    """

    said_by: str | None = field(default=None)
    """
    The language model that described the action.

    None if a person did.
    """

    @property
    def key(self) -> tuple[Any, ...]:
        """
        What tells it apart from other actions.
        """
        roles = tuple((name, id(self._identity(each))) for name, each in self._roles)
        return (self.frame.name, id(self.hand), *roles)

    @property
    def deed(self) -> tuple[Any, ...]:
        """
        What is done with which things, whichever hand does it and whatever frame calls it
        so: opening a door is the same deed in two frames.
        """
        done = frozenset(
            (each.slot, id(self._identity(each.owner)), id(self._identity(each.value)))
            for each in self.results
            if not isinstance(each.owner, EndEffector)
        )
        return done, frozenset(id(self._identity(each)) for _, each in self._roles)

    @property
    def _roles(self) -> list[tuple[str, Any]]:
        """
        The roles and what plays them, in the same order each time.
        """
        return sorted(self.fillers.items(), key=lambda each: each[0])

    @staticmethod
    def _identity(filler: Any) -> Any:
        """
        :return: What makes something the same as something else.
        """
        return filler.spot if isinstance(filler, SpotOn) else filler

    # %% for KRROOD

    def needs(self) -> tuple[Need, ...]:
        """
        :return: Everything that has to be so before it.
        """
        return self.needed

    def precondition(self) -> ConditionType:
        conditions = [need.condition() for need in self.needed]
        if not conditions:
            return literal(True) == True  # noqa: E712
        return and_(*conditions) if len(conditions) > 1 else conditions[0]

    def effects(self) -> list[Effect]:
        return [Assignment(fact=each) for each in self.changes]

    def to_symbolic(self) -> Self:
        """
        :return: Itself, since what it needs and changes is written in EQL already.
        """
        return self

    # %% what becomes of things

    def _filler_that_becomes(self, *, slot: str, value: bool) -> Any | None:
        """
        :return: What has a slot that holds a certain value afterwards.
        """
        found = (
            each.owner
            for each in self.results
            if each.slot == slot and each.value is value
        )
        return next(found, None)

    @property
    def taken(self) -> HasRootBody | None:
        """
        What is in the hand afterwards and was not before.
        """
        return self._filler_that_becomes(slot="held", value=True)

    @property
    def released(self) -> HasRootBody | None:
        """
        What is in the hand before and not afterwards.
        """
        return self._filler_that_becomes(slot="held", value=False)

    @property
    def destination(self) -> HasRootBody | SpotOn | None:
        """
        Where something is afterwards.
        """
        return next(
            (each.value for each in self.results if each.slot == "location"), None
        )

    @property
    def opened(self) -> HasMovableJoint | None:
        """
        The door or drawer that is open afterwards.
        """
        part = self._filler_that_becomes(slot="open", value=True)
        return part if isinstance(part, HasMovableJoint) else None

    @property
    def shut(self) -> HasMovableJoint | None:
        """
        The door or drawer that is shut afterwards.
        """
        part = self._filler_that_becomes(slot="open", value=False)
        return part if isinstance(part, HasMovableJoint) else None

    @property
    def moved_part(self) -> HasMovableJoint | None:
        """
        The door or drawer that it opens or shuts.
        """
        return self.opened or self.shut

    def __str__(self) -> str:
        """
        :return: What is done, in words. What changes where things are has plain words,
            and everything else is called what the frame is called.
        """
        if self.taken is not None:
            return f"take {name_of(self.taken)}"
        if self.released is not None and self.destination is not None:
            preposition = "at" if isinstance(self.destination, SpotOn) else "on"
            where = name_of(self.destination)
            return f"put {name_of(self.released)} {preposition} {where}"
        if self.moved_part is not None:
            verb = "open" if self.opened is not None else "close"
            return f"{verb} {name_of(self.moved_part)}"
        words = re.sub(r"(?<!^)(?=[A-Z])", " ", self.frame.name).lower()
        first, *others = [name_of(each) for each in self.fillers.values()] or [""]
        using = f" with {' and '.join(others)}" if others else ""
        return f"{words} {first}{using}".strip()
