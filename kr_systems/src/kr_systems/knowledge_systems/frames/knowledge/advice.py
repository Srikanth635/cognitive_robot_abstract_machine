"""
Asking for what would be good to know, though nobody waits for it: what a thing is that happens to be in view,
or what may be going on.  If there is no answer, everything goes on without it, as it does for somebody who
does not know.  Where an instruction cannot be followed without the answer, the describer is asked directly,
and the instruction fails with the reason.
"""

from __future__ import annotations

import typing

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnreachableError
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.stories import StoryDescription
from kr_systems.knowledge_systems.frames.knowledge.describer import Looks

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, KnowledgeBase
    from kr_systems.knowledge_systems.frames.knowledge.examining import Way
    from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening
    from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
    from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
    from kr_systems.knowledge_systems.frames.knowledge.uses import Attribute, Misfit, Use

T = typing.TypeVar("T")


class Adviser:
    """Asks the describer of a knowledge base, and takes no answer for an answer."""

    def __init__(self, knowledge: KnowledgeBase):
        self._knowledge = knowledge
        self._answered: dict[tuple[str, ...], tuple[typing.Any, typing.Any]] = {}
        """Who was asked, and what the answer was, for what does not show in the frames afterwards."""
        self.start_over([])

    def start_over(self, remarks: list[str]) -> None:
        """
        There is a new input, so what went unanswered may be asked again.

        :param remarks: is told what goes wrong.
        """
        self._remarks = remarks
        self._in_vain: set[tuple[str, ...]] = set()
        self._is_reachable = True

    def describe(self, name: str, parent: type[Entity], looks: Looks | None = None) -> tuple[Description, ...]:
        ask = self._knowledge.describer.describe
        return self._try(("kind", name), lambda: ask(self._knowledge, name, parent, looks), ())

    def describe_way_to(self, goal: Goal) -> tuple[ActionDescription, ...]:
        """An action that brings something about."""
        ask = self._knowledge.describer.describe_action
        return self._try(("way to", str(goal)), lambda: ask(self._knowledge, None, goal, None), ())

    def describe_action(self, name: str) -> tuple[ActionDescription, ...]:
        """An action that somebody spoke of, and that nobody is waiting for."""
        ask = self._knowledge.describer.describe_action
        return self._try(("action", name), lambda: ask(self._knowledge, name, None, None), ())

    def name_filler(self, action: type[Action], role: str, instruction: str) -> str | None:
        ask = self._knowledge.describer.name_filler
        question = ("filler", action.__name__, role, instruction)
        return self._try(question, lambda: ask(self._knowledge, action, role, instruction), None)

    def describe_situation(self, clues: tuple[str, ...]) -> tuple[SituationDescription, ...]:
        ask = self._knowledge.describer.describe_situation
        return self._try(("situation", *clues), lambda: ask(self._knowledge, clues), ())

    def describe_scene(self, name: str | None, surfaces: tuple[str, ...]) -> SceneDescription | None:
        ask = self._knowledge.describer.describe_scene
        return self._try(("room", name or "", *surfaces), lambda: ask(self._knowledge, name, surfaces), None)

    def describe_slot(self, name: str, kind: str) -> NewSlot | None:
        ask = self._knowledge.describer.describe_slot
        return self._try(("slot", name), lambda: ask(self._knowledge, name, kind), None)

    def describe_attribute(self, name: str, frame: str, seen: Value | None = None) -> Attribute | None:
        ask = self._knowledge.describer.describe_attribute
        return self._once(("attribute", name, frame), lambda: ask(self._knowledge, name, frame, seen))

    def describe_background(self, frame: str) -> tuple[Trait, ...]:
        ask = self._knowledge.describer.describe_background
        return self._try(("background", frame), lambda: ask(self._knowledge, frame), ())

    def describe_story(self, run: tuple[Happening, ...]) -> StoryDescription | None:
        ask = self._knowledge.describer.describe_story
        return self._try(("story", *map(str, run)), lambda: ask(self._knowledge, run), None)

    def are_same(self, name: str, other: str) -> bool | None:
        ask = self._knowledge.describer.are_same
        return self._try(("same", name, other), lambda: ask(self._knowledge, name, other), None)

    def ask_again(self, frame: str, claim: Claim, way: Way) -> Value | None:
        ask = self._knowledge.describer.ask_again
        return self._try(("again", frame, claim.slot, way.value), lambda: ask(self._knowledge, frame, claim, way), None)

    def object_to(self, frame: str, claims: tuple[Claim, ...]) -> dict[str, str] | None:
        ask = self._knowledge.describer.object_to
        question = ("refute", frame, *(claim.slot for claim in claims))
        return self._try(question, lambda: ask(self._knowledge, frame, claims), None)

    def tell_more(self, kind: str, topic: Topic) -> Told | None:
        ask = self._knowledge.describer.tell_more
        return self._try((topic.value, kind), lambda: ask(self._knowledge, kind, topic), None)

    def other_places(self, kind: str, usual: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
        ask = self._knowledge.describer.other_places
        return self._try(("other places", kind), lambda: ask(self._knowledge, kind, usual), ())

    def other_vessels(self, substance: str, usual: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
        ask = self._knowledge.describer.other_vessels
        return self._try(("other vessels", substance), lambda: ask(self._knowledge, substance, usual), ())

    def tell_value(self, frame: str, slot: Slot) -> Default | None:
        ask = self._knowledge.describer.tell_value
        return self._try(("value", frame, slot.name), lambda: ask(self._knowledge, frame, slot), None)

    def tell_uses(self, kind: str) -> tuple[Use, ...] | None:
        ask = self._knowledge.describer.tell_uses
        return self._try(("uses", kind), lambda: ask(self._knowledge, kind), None)

    def explain_misfit(self, kind: str, seen: dict[str, Value], how: dict[str, str]) -> Misfit | None:
        """
        :param how: for every slot, whether it is more or less than usual.  Another such thing, a little heavier, is the same question.
        """
        ask = self._knowledge.describer.explain_misfit
        return self._once(("misfit", kind, str(sorted(how.items()))), lambda: ask(self._knowledge, kind, seen))

    def suggest_kind(self, looks: Looks) -> str | None:
        ask = self._knowledge.describer.suggest_kind
        return self._try(("looks", str(looks)), lambda: ask(self._knowledge, looks), None)

    def meaning_of(self, word: str, names: tuple[str, ...]) -> str | None:
        ask = self._knowledge.describer.meaning_of
        return self._try(("meaning", word), lambda: ask(self._knowledge, word, names), None)

    def _once(self, question: tuple[str, ...], ask: typing.Callable[[], T]) -> T | None:
        """The same describer is not asked again once it answered, even if it had nothing to say.  A failure is no answer."""
        whom, answer = self._answered.get(question, (None, None))
        if whom is self._knowledge.describer:
            return answer
        failed = object()
        answer = self._try(question, ask, failed)
        if answer is failed:
            return None
        self._answered[question] = self._knowledge.describer, answer
        return answer

    def _try(self, question: tuple[str, ...], ask: typing.Callable[[], T], otherwise: T) -> T:
        if not self._is_reachable or question in self._in_vain:
            return otherwise
        try:
            return ask()
        except DescriberError as problem:
            self._in_vain.add(question)
            self._is_reachable = not isinstance(problem, UnreachableError)
            self._remarks.append(f"I went on without an answer. {problem}")
            return otherwise
