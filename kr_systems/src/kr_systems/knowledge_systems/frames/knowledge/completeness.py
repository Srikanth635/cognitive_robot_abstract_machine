"""
What a frame still lacks: slots without a default, and topics on which nobody has said anything.  Nothing has to be
complete, but whoever has time knows from this what to ask next.
"""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownFrameError
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin
from kr_systems.knowledge_systems.frames.knowledge.topics import Topic
from kr_systems.knowledge_systems.frames.knowledge.trust import Trust
from kr_systems.knowledge_systems.frames.knowledge.uses import USES

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(frozen=True, kw_only=True)
class State:
    """How far one topic is known for one kind of thing."""

    topic: Topic
    known: tuple[str, ...]
    missing: tuple[str, ...]
    is_answered: bool

    def __str__(self) -> str:
        sign = "+" if self.is_answered else "-"
        missing = f" (missing: {', '.join(self.missing)})" if self.missing else ""
        return f"{sign} {self.topic.value}: {', '.join(self.known) or 'nothing'}{missing}"


@dataclass(kw_only=True)
class Completeness:
    knowledge: KnowledgeBase

    def of(self, kind: type[Entity]) -> list[State]:
        return [self._state(kind, topic) for topic in Topic]

    def gaps(self) -> Iterator[tuple[str, Topic]]:
        """What to ask next: the topics in their order, and for each the things that were seen most often first."""
        met: dict[str, int] = {}
        for item in self.knowledge.evidence:
            met[item.kind] = met.get(item.kind, 0) + 1
        states = {kind.__name__: self.of(kind) for kind in self.things()}
        names = sorted(states, key=lambda name: -met.get(name, 0))
        for index, topic in enumerate(Topic):
            yield from ((name, topic) for name in names if not states[name][index].is_answered)

    def things(self) -> list[type[Entity]]:
        """The kinds of things that are met with, and not only what several of them have in common."""
        general = {kind.__base__ for kind in self.knowledge.kinds}
        return [kind for kind in self.knowledge.kinds if issubclass(kind, Item) and kind not in general]

    def report(self, name: str | None = None) -> str:
        """
        A few lines on one frame, or one line on each kind of thing.

        :raises KeyError: if there is no such frame.
        """
        if name is None:
            return "\n".join(self._line(kind) for kind in self.things())
        frame = self.knowledge.any_frame(name)
        if isinstance(frame, type) and issubclass(frame, Item):
            return "\n".join([self._line(frame), *(f"  {state}" for state in self.of(frame))])
        return self._line(frame)

    def _line(self, frame: type[Frame]) -> str:
        slots = {n: s for n, s in self.knowledge.slots(frame).items() if not s.transient}
        filled = [name for name, slot in slots.items() if slot.typical is not None]
        doubted = [n for n in filled if self.knowledge.trust(frame, n) in (Trust.PROPOSED, Trust.DISPUTED)]
        line = f"{frame.__name__}: {len(filled)} of {len(slots)} slots have a default"
        if doubted:
            line += f", of which {', '.join(doubted)} rest on nothing better than a parent"
        if issubclass(frame, Item):
            states = self.of(frame)
            line += f", {sum(state.is_answered for state in states)} of {len(states)} topics are answered"
        return line

    def _state(self, kind: type[Entity], topic: Topic) -> State:
        known, missing = self._contents(kind, topic)
        was_asked = topic.value in self.knowledge.told.get(kind.__name__, ())
        return State(
            topic=topic,
            known=tuple(known),
            missing=tuple(missing),
            is_answered=was_asked or bool(known) and not missing,
        )

    def _contents(self, kind: type[Entity], topic: Topic) -> tuple[list[str], list[str]]:
        knowledge, name = self.knowledge, kind.__name__
        match topic:
            case Topic.FAMILY:
                return [kind.__base__.__name__], []
            case Topic.USES:
                return list(knowledge.purposes(kind)), []
            case Topic.MIXED_UP:
                return [str(advice) for advice in knowledge.advice if advice.kind == name], []
            case Topic.BEFORE_USE:
                return [e.question for e in knowledge.enquiries_about(name) if e.kind == name], []
        slots = knowledge.slots(kind)
        known = [slot for slot in topic.slots if slot in slots and slots[slot].typical is not None]
        return known, [slot for slot in topic.slots if slot in slots and slot not in known]


@dataclass(kw_only=True)
class Filling:
    """Asks for what is missing while there is nothing else to do."""

    knowledge: KnowledgeBase

    def fill(self, kind: str | None = None, most: int | None = None) -> list[str]:
        """
        :param kind: the thing to ask about.  If left out, whatever is met most.
        :param most: how many questions there is time for.
        :return: what was answered.
        :raises UnknownFrameError: if there is no such kind of thing.
        """
        if kind is not None and not self.knowledge.knows(kind):
            raise UnknownFrameError(f"There is no frame {kind}.")
        completeness, done = Completeness(knowledge=self.knowledge), []
        gaps = [(name, topic) for name, topic in completeness.gaps() if kind in (None, name)]
        for name, topic in gaps[:most]:
            if self.knowledge.fill(name, topic):
                done.append(f"{name}: {topic.value}")
        left = None if most is None else most - len(gaps[:most])
        return done + self._link(kind, left)

    def _link(self, kind: str | None, most: int | None) -> list[str]:
        """What a model described while nobody had time is linked to the actions that there are (``procedures.py``)."""
        knowledge = self.knowledge
        new = [
            name
            for name in ([kind] if kind else knowledge.learned_kinds)
            if knowledge.origin(knowledge.kind(name)) is Origin.MODEL and USES not in knowledge.told.get(name, ())
        ]
        return [f"{name}: {USES}" for name in new[:most] if knowledge.procedures.if_added(name)]
