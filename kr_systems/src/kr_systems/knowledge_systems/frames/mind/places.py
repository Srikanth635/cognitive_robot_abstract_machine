"""
Which surface is meant, where things are usually found, and where there is room for them.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import GaveUp
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.reading.interpreter import Interpreter
from kr_systems.knowledge_systems.frames.mind.grounding import Grounder
from kr_systems.knowledge_systems.frames.mind.memory import Memory


@dataclass(kw_only=True)
class Places:
    knowledge: KnowledgeBase
    world: BelievedWorld
    scene: Scene
    memory: Memory
    grounder: Grounder
    interpreter: Interpreter

    def meant(self, designator: Designator, holding: str | None = None) -> str:
        """The surface that a request is about.  Where several fit, one is taken, and it says so."""
        if designator.is_fixed:
            return designator.kind
        matches = self.world.meant_by(designator.kind) or [self.interpreter.on_map(designator.kind)]
        return self.grounder.place(designator, matches, holding)

    def named(self, word: str, holding: str | None = None) -> str:
        """
        The surface that something is said about.  Nothing is believed of a surface that was only guessed.

        :param holding: a kind of thing that is, or was until now, there.  That can tell which one is meant.
        :raises GaveUp: if several fit.
        """
        matches = self.world.meant_by(word)
        if holding and len(matches) > 1 and len(self.grounder.places_with(holding, matches)) == 1:
            return self.grounder.place(Designator(kind=word, is_definite=True), matches, holding)
        name = self.interpreter.on_map(word)
        self.grounder.name_place(name, word)
        return name

    def usual_place(self, name: str) -> str | None:
        """Where something is usually kept, as far as anything is known about that."""
        kind = self.knowledge.kind(self.memory.kind_of(name))
        usual = self.knowledge.slots(kind, self.world.context)["location"].typical
        return next((p for p in (usual, self.scene.storage_for(kind)) if p in self._storage()), None)

    def free_surface(self) -> str:
        """Somewhere with room: seen to have it, else believed to, nearest first."""

        def believed_clear(place: str) -> bool:
            kind = self.knowledge.kind_or_new(place, Surface)
            return self.knowledge.slots(kind, self.world.context)["clear"].typical

        options = [p for p in self._storage() if self.scene.room.get(p, True)]
        if not options:
            raise GaveUp("Every surface is full.")
        return min(options, key=lambda p: (not self.scene.has_seen(p), not believed_clear(p), p != self.world.robot_at))

    def _storage(self) -> list[str]:
        """Every surface that things may be put on."""
        return [p for p in self.world.surfaces if self.knowledge.kind_or_new(p, Surface).keeps_things]
