"""
Which frames are new since an input came in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


@dataclass(kw_only=True)
class Novelties:
    knowledge: KnowledgeBase
    _known: frozenset[str] = field(default=frozenset(), init=False)
    """Learned frames there were before the input."""

    def start_over(self) -> None:
        self._known = self._everything()

    def _everything(self) -> frozenset[str]:
        learned = self.knowledge
        return frozenset(
            {
                *learned.learned_actions,
                *learned.learned_kinds,
                *learned.learned_events,
                *learned.learned_states,
                *learned.learned_situations,
                *learned.learned_stories,
            }
        )

    def told(self) -> list[str]:
        """Actions that are new since the input, and new classes that group new things, in words."""
        author = self.knowledge.author
        actions = [a for name, a in self.knowledge.learned_actions.items() if name not in self._known]
        kinds = [k for name, k in self.knowledge.learned_kinds.items() if name not in self._known]
        parents = {kind.parent for kind in kinds}
        news = [
            f"{k.name} is a new kind of {k.parent} ({author(k.name, k.origin.value)}): {k.summary}"
            for k in kinds
            if k.name in parents
        ]
        for a in actions:
            family = f", a kind of {a.parent}" if a.parent else ""
            news.append(f"{a.name} is a new action ({author(a.name, a.origin)}){family}: {a.summary}")
        events = [e for name, e in self.knowledge.learned_events.items() if name not in self._known]
        states = [s for word, s in self.knowledge.learned_states.items() if word not in self._known]
        news += [f"{s.class_name} is a new end state ({author(s.class_name, s.origin)}): {s.summary}" for s in states]
        going_on = [s for name, s in self.knowledge.learned_situations.items() if name not in self._known]
        news += [f"{s.name} is a new situation ({author(s.name, s.origin)}): {s.summary}" for s in going_on]
        news += [f"{e.name} is a new event ({author(e.name, e.origin)}): {e.summary}" for e in events]
        return news
