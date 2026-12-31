"""
The classes of all frames by name: the written ones, and those made from what was learned.
"""

from __future__ import annotations

from collections.abc import Callable

from kr_systems.knowledge_systems.frames.frame_classes.actions import ACTIONS, Action
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Entity
from kr_systems.knowledge_systems.frames.frame_classes.events import EVENTS, EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownSituationError
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.frame_classes.materials import MATERIALS
from kr_systems.knowledge_systems.frames.frame_classes.parts import PARTS
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SCENARIOS, Scenario, ScenarioDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SCENES, Scene, SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.sides import SideView
from kr_systems.knowledge_systems.frames.frame_classes.situations import SITUATIONS, Situation, SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.states import STATES, RoomState, StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.stories import STORIES, Story, StoryDescription
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.store import Store


class Classes:
    def __init__(self, store: Store):
        self._store = store
        self.make_all()

    def make_all(self) -> None:
        """Everything anew, the learned classes after those they inherit from."""
        self._kinds: dict[str, type[Entity]] = {kind.__name__: kind for kind in (*ENTITIES, *PARTS, *MATERIALS)}

        def make(name: str) -> type[Entity]:
            if name not in self._kinds:
                description = self._store.learned_kinds[name]
                self._kinds[name] = description.make_class(make(description.parent))
            return self._kinds[name]

        for name in self._store.learned_kinds:
            make(name)
        self._actions: dict[str, type[Action]] = {action.__name__: action for action in ACTIONS}
        for description in self._store.learned_actions.values():
            self._make_action(description)
        self._scenes = {scene.__name__: scene for scene in SCENES}
        for description in self._store.learned_scenes.values():
            self.add_scene(description)
        self._situations: dict[str, type[Situation]] = {}
        for description in self.situations.values():
            self.add_situation(description)
        self._stories: dict[str, type[Story]] = {}
        for description in self.stories.values():
            self.add_story(description)
        self._states: dict[str, type[RoomState]] = {}
        for description in self.states.values():
            self.add_state(description)
        self._scenarios: dict[str, type[Scenario]] = {}
        for description in self._store.learned_scenarios.values():
            self.add_scenario(description)

    def add_kind(self, description: Description) -> type[Entity]:
        self._kinds[description.name] = made = description.make_class(self._kinds[description.parent])
        return made

    def add_scene(self, description: SceneDescription) -> type[Scene]:
        self._scenes[description.name] = made = description.make_class()
        return made

    def add_scenario(self, description: ScenarioDescription) -> type[Scenario]:
        self._scenarios[description.occasion] = made = description.make_class()
        return made

    def state(self, word: str) -> type[RoomState]:
        return self._states[word]

    def add_action(self, description: ActionDescription) -> type[Action]:
        parent = self._actions[description.parent] if description.parent else None
        self._actions[description.name] = made = description.make_class(self.kind, parent)
        return made

    def _make_action(self, description: ActionDescription) -> None:
        """After its parent, which may have been learned later if it was moved there."""
        if description.name in self._actions:
            return
        if description.parent and description.parent not in self._actions:
            self._make_action(self._store.learned_actions[description.parent])
        self.add_action(description)

    @property
    def kinds(self) -> list[type[Entity]]:
        return list(self._kinds.values())

    def knows(self, name: str) -> bool:
        return self._store.canonical(name) in self._kinds

    def kind(self, name: str) -> type[Entity]:
        return self._kinds[self._store.canonical(name)]

    def origin(self, kind: type[Frame]) -> Origin:
        name = kind.__name__
        if issubclass(kind, SideView) and kind.kind_seen:
            return self.origin(self.kind(kind.kind_seen))  # nobody had to describe what follows from that
        if name in self._store.learned_actions:
            return Origin(self._store.learned_actions[name].origin)
        if name in self._store.learned_situations:
            return Origin(self._store.learned_situations[name].origin)
        if name in self._store.learned_scenes:
            return Origin(self._store.learned_scenes[name].origin)
        if name in self._store.learned_stories:
            return Origin(self._store.learned_stories[name].origin)
        if state := next((s for s in self._store.learned_states.values() if s.class_name == name), None):
            return Origin(state.origin)
        return self._store.learned_kinds[name].origin if name in self._store.learned_kinds else Origin.HANDWRITTEN

    def frame_class(self, name: str) -> type[Frame]:
        """
        An entity, a situation, a story, an end state or an action, whichever has that name.

        :raises KeyError: if there is none.
        """
        states = {state.__name__: state for state in (*self._states.values(), *self.scenarios)}
        for classes in (self._kinds, self._situations, self._stories, states):
            if name in classes:
                return classes[name]
        return self._actions[name]

    def any_frame(self, name: str) -> type[Frame]:
        """
        Like :meth:`frame_class`, and also a room or an event.

        :raises KeyError: if there is none.
        """
        if name in self._scenes:
            return self._scenes[name]
        return self.events[name].make_class(self.kind) if name in self.events else self.frame_class(name)

    def is_kind_of(self, name: str, ancestor: str) -> bool:
        if ancestor == Entity.__name__:  # that is every kind of thing, and none by itself
            return self.knows(name)
        return self.knows(name) and issubclass(self.kind(name), self.kind(ancestor))

    def is_a_on_file(self, name: str, ancestor: str, parent_of: Callable[[str], str | None]) -> bool:
        """The same, also for what was written down and is not known here so far."""
        while name and name != ancestor and not self.knows(name):
            name = parent_of(name)
        return name == ancestor or bool(name) and self.knows(ancestor) and self.is_kind_of(name, ancestor)

    @property
    def actions(self) -> list[type[Action]]:
        return list(self._actions.values())

    def knows_action(self, name: str) -> bool:
        return self._store.canonical(name) in self._actions

    def action(self, name: str) -> type[Action]:
        return self._actions[self._store.canonical(name)]

    def ways_to_do(self, action: type[Action]) -> list[type[Action]]:
        """The action itself, or its special cases if it is only a general idea."""
        if not action.is_general:
            return [action]
        return [a for a in self.actions if issubclass(a, action) and not a.is_general]

    @property
    def events(self) -> dict[str, EventDescription]:
        return {description.name: description for description in EVENTS} | self._store.learned_events

    def scene(self, name: str | None) -> type[Scene]:
        """The frame for a sort of room, or the general one if there is none for it."""
        return self._scenes.get(name, Scene)

    @property
    def scenes(self) -> dict[str, type[Scene]]:
        """The sorts of rooms, by name."""
        return dict(self._scenes)

    @property
    def scenarios(self) -> list[type[Scenario]]:
        return [*SCENARIOS, *self._scenarios.values()]

    @property
    def states(self) -> dict[str, StateDescription]:
        """How a room can be, by the word for it."""
        return {description.word: description for description in STATES} | self._store.learned_states

    def add_state(self, description: StateDescription) -> type[RoomState]:
        parent = self._states[description.parent] if description.parent else None
        self._states[description.word] = made = description.make_class(self.kind, parent)
        return made

    @property
    def situations(self) -> dict[str, SituationDescription]:
        """What can be going on, with general frames before their special cases."""
        return {description.name: description for description in SITUATIONS} | self._store.learned_situations

    def situation(self, name: str) -> type[Situation]:
        """
        :raises UnknownSituationError: if there is no frame for it.
        """
        if name not in self._situations:
            raise UnknownSituationError(f"I know no situation {name}.")
        return self._situations[name]

    def add_situation(self, description: SituationDescription) -> type[Situation]:
        parent = self._situations[description.parent] if description.parent else Situation
        self._situations[description.name] = made = description.make_class(parent)
        return made

    @property
    def stories(self) -> dict[str, StoryDescription]:
        """What usually happens one after another, with general frames before their special cases."""
        return {description.name: description for description in STORIES} | self._store.learned_stories

    def story(self, name: str) -> type[Story]:
        return self._stories[name]

    def add_story(self, description: StoryDescription) -> type[Story]:
        parent = self._stories[description.parent] if description.parent else Story
        self._stories[description.name] = made = description.make_class(parent)
        return made

    def is_case_of(self, name: str, general: str) -> bool:
        """Whether one situation, end state or action is a special case of another, or the same."""
        if name == general:
            return True
        try:
            return issubclass(self.frame_class(name), self.frame_class(general))
        except KeyError:  # events have no special cases
            return False
