"""
What the frames say that an action needs and changes, before anything plays its roles.

If the frames know no action that brings something about, a language model can be asked
to describe one. What that says is a hypothesis: it is never the reason why nothing is
done, and it is not used any more once the robot has seen otherwise.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import cached_property

from kr_systems import Evidence, Model, NoAnswer, Standing
from kr_systems.knowledge_systems.frames.asking.known import KnownAction, KnownCondition
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import Comparison, Fixed, Sign, SlotOf, parse
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin
from kr_systems.knowledge_systems.frames.language.contracts import ask
from kr_systems.knowledge_systems.frames.language.models import steady
from kr_systems.knowledge_systems.frames.writing.describers import ModelDescriber
from kr_systems.knowledge_systems.frames.writing.questions import ActionContract, ActionQuestion
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, Frames
from typing_extensions import Any

from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.goals.needs import Need

# %% what a frame says of one slot


@dataclass(frozen=True, kw_only=True)
class RoleState:
    """
    That a slot of whatever plays a role holds something.
    """

    role: str
    """
    The name of the role.
    """

    slot: str
    """
    The name of the slot.
    """

    value: bool | SlotOf
    """
    Yes or no, or what else fills the slot: the filler of a role, or something of it.
    """

    condition: KnownCondition | None = None
    """
    Where the frame says so, if it is something that the action needs.
    """

    @classmethod
    def from_condition(cls, *, condition: KnownCondition) -> RoleState | None:
        """
        :return: What a condition says of one slot, or None if it says something else,
            such as that one number is smaller than another.
        """
        match condition.condition:
            case Comparison(
                left=SlotOf(role=role, slot=slot),
                sign=Sign.IS,
                right=Fixed(value=bool() as value),
            ) if slot:
                return cls(role=role, slot=slot, value=value, condition=condition)
            case Comparison(
                left=SlotOf(role=role, slot=slot),
                sign=Sign.IS,
                right=SlotOf() as value,
            ) if slot:
                return cls(role=role, slot=slot, value=value, condition=condition)
        return None

    @classmethod
    def from_change(cls, *, slot: str, becomes: str) -> RoleState | None:
        """
        :param becomes: What the slot holds afterwards, as the frame has it written.
        :return: The same as an object, or None if it is a number.
        """
        role, _, name = slot.partition(".")
        match parse(becomes):
            case Fixed(value=bool() as value):
                return cls(role=role, slot=name, value=value)
            case SlotOf() as value:
                return cls(role=role, slot=name, value=value)
        return None


@dataclass(frozen=True, kw_only=True)
class WhatItDoes:
    """
    An action of the frames, with what it needs and what it changes.
    """

    frame: KnownAction
    """
    The action.
    """

    needs: tuple[RoleState, ...]
    """
    What it needs, as far as it is about single slots.
    """

    other_needs: tuple[KnownCondition, ...]
    """
    What else it needs.
    """

    changes: tuple[RoleState, ...]
    """
    What it changes.
    """

    said_by: str | None
    """
    The language model that described it, or None if a person did.
    """


DRIVEN_TO = ("robot", "location")
"""
What each action sees to by itself, since driving is a part of it.
"""


# %% asking a language model


class ActionWithItsSlots(ActionContract):
    """
    The question of the frames for a new action, with an answer that declares the slots
    in its frames before and after that are known from elsewhere.

    The model is told to leave these out, and the checks of the frames stop with an
    ``AttributeError`` at a slot of a thing that has it only since an action declared it,
    such as ``open`` of a surface.
    """

    def read(
        self, question: ActionQuestion, data: dict[str, Any]
    ) -> tuple[ActionDescription, ...]:
        return tuple(
            replace(
                each,
                new_slots=(
                    *each.new_slots,
                    *self._left_out(description=each, knowledge=question.knowledge),
                ),
            )
            for each in super().read(question, data)
        )

    @staticmethod
    def _left_out(
        *, description: ActionDescription, knowledge: KnowledgeBase
    ) -> list[NewSlot]:
        """
        :return: The slots that a description uses and does not declare, although the
            frames know them.
        """
        kinds = {role.name: role.kind for role in description.roles}
        declared = {slot.name for slot in description.new_slots}
        found = {}
        for aspect in (*description.before, *description.after):
            role, _, name = aspect.slot.partition(".")
            if (
                role not in kinds
                or name in declared
                or not knowledge.knows(kinds[role])
            ):
                continue
            slot = knowledge.described_slot(name, kinds[role])
            if slot is not None:
                found[slot.kind, slot.name] = slot
        return list(found.values())


@dataclass(kw_only=True)
class ActionDescriber(ModelDescriber):
    """
    Has a language model describe an action with one question.
    """

    def describe_action(
        self,
        knowledge: KnowledgeBase,
        name: str | None,
        goal: Goal | None,
        instruction: str | None,
    ) -> tuple[ActionDescription, ...]:
        question = ActionQuestion(
            knowledge=knowledge, name=name, goal=goal, instruction=instruction
        )
        return ask(self.model, ActionWithItsSlots(), question)


# %% asking the frames


@dataclass(kw_only=True)
class NeedsFromFrames:
    """
    Asks the frames what can be done, and what that needs.
    """

    frames: Frames
    """
    The frames that are asked.
    """

    model: Model | None = None
    """
    The language model that is asked for an action if the frames know none.

    If there is none, nobody is asked.
    """

    evidence: dict[tuple[str, str], list[Evidence]] = field(default_factory=dict)
    """
    What was observed about each condition, by the name of its frame and its words.
    """

    _asked: set[tuple[str, str, bool]] = field(
        default_factory=set, init=False, repr=False
    )
    """
    What somebody was asked a way to so far.
    """

    # %% what can be done

    @cached_property
    def by_slot(self) -> dict[str, list[WhatItDoes]]:
        """
        Every action that the frames can tell how to do, by the slots that it changes.
        """
        found = defaultdict(list)
        for each in self.frames.knowledge.actions:
            if each.is_general:
                continue
            known = self.frames.catalogue.find(each.__name__)
            if known is None:
                continue
            action = self._read(frame=known)
            for slot in dict.fromkeys(change.slot for change in action.changes):
                found[slot].append(action)
        return dict(found)

    def _read(self, *, frame: KnownAction) -> WhatItDoes:
        """
        :return: What a frame says of an action.
        """
        needs, others = [], []
        for condition in frame.needs:
            state = RoleState.from_condition(condition=condition)
            if state is None:
                others.append(condition)
            elif (state.role, state.slot) != DRIVEN_TO:
                needs.append(state)
        changes = [
            RoleState.from_change(slot=each.slot, becomes=each.becomes)
            for each in self.frames.knowledge.action(frame.name).transition().changes
        ]
        return WhatItDoes(
            frame=frame,
            needs=tuple(needs),
            other_needs=tuple(others),
            changes=tuple(each for each in changes if each is not None),
            said_by=self._said_by(name=frame.name),
        )

    def basis_of(self, *, action: WhatItDoes, state: RoleState) -> dict[str, Any]:
        """
        :return: Who says that an action needs something, and what was observed of that,
            for the need that is made of it.
        """
        name, way = action.frame.name, state.condition.brought_about_by
        words = str(state.condition.condition)
        return {
            "said_by": action.said_by,
            "found_in": name,
            "brought_about_by": None if way is None else way.name,
            "evidence": self.evidence.setdefault((name, words), []),
        }

    # %% what was observed

    @staticmethod
    def needs_of(*, action: FrameAction) -> tuple[Need, ...]:
        """
        :return: What the frame says that an action needs, as far as no observation
            speaks against it.
        """
        return tuple(
            each
            for each in action.needed
            if each.found_in == action.frame.name
            and each.standing is not Standing.DISAGREED
        )

    @staticmethod
    def went_without(*, need: Need, action: object) -> None:
        """
        Note that something worked without what it was said to need.

        :param action: What worked.
        """
        what = f"{action} worked although it was not so that {need}"
        need.evidence.append(Evidence(agrees=False, what=what, source="digital twin"))

    # %% asking for more

    def describe_way_to(self, *, goal: Goal, instruction: str) -> bool:
        """
        Let the language model describe an action that brings something about, and the
        frames check and keep that. The same is asked once.

        The checks of the frames stumble over a slot that a description uses and nothing
        declares, which is an answer that cannot be used like any other.

        :param instruction: What is to be done, as one would say it to somebody.
        :return: Whether there is a new action now.
        """
        question = (instruction, goal.slot, goal.value)
        if self.model is None or question in self._asked:
            return False
        self._asked.add(question)
        knowledge = self.frames.knowledge
        describer = ActionDescriber(model=steady(self.model))
        before = {each.__name__ for each in knowledge.actions}
        usual = knowledge.describer
        knowledge.describer = AnnotationDescriber(other=describer)
        try:
            for each in describer.describe_action(knowledge, None, goal, instruction):
                if not knowledge.knows_action(each.name):
                    knowledge.learn_action(each)
        except (FrameError, NoAnswer, AttributeError):
            return False
        finally:
            knowledge.describer = usual
        if before == {each.__name__ for each in knowledge.actions}:
            return False
        self.frames = type(self.frames)(knowledge=knowledge)
        self.__dict__.pop("by_slot", None)
        return True

    def _said_by(self, *, name: str) -> str | None:
        """
        :return: The language model that described a frame, or None if a person did.
        """
        knowledge = self.frames.knowledge
        if knowledge.origin(knowledge.action(name)) is not Origin.MODEL:
            return None
        return knowledge.authors.get(name, Origin.MODEL.value)
