"""
What the knowledge base asks for when it meets something that no frame describes.  Who answers is
up to whoever sets it up: see ``writing/describers.py``.
"""

from __future__ import annotations

import abc
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription, Goal, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import ScenarioDescription
from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.stories import StoryDescription

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import Default, Description, KnowledgeBase
    from kr_systems.knowledge_systems.frames.knowledge.examining import Way
    from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening
    from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic
    from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
    from kr_systems.knowledge_systems.frames.knowledge.uses import Attribute, Misfit, Use


@dataclass(frozen=True, kw_only=True)
class Looks:
    """What can be seen of a thing, and the kitchen it was seen in."""

    features: dict[str, Value]
    context: str


class DescribesThings(abc.ABC):
    """Knows what things are and what they are like."""

    def on_file(self, kind: str) -> Description | None:
        """What was written down of such a thing before anybody asked.  A model has nothing like that."""
        return None

    @abc.abstractmethod
    def describe(
        self, knowledge: KnowledgeBase, name: str, parent: type[Entity], looks: Looks | None = None
    ) -> tuple[Description, ...]:
        """
        Describe a kind of ``parent``.  If a class is missing between the known ones and the new
        kind, its description comes first.  Empty if nothing can be said yet, and then it is
        asked again once the thing has been seen.
        """

    def describe_slot(self, knowledge: KnowledgeBase, name: str, kind: str) -> NewSlot | None:
        """What it says about a thing that somebody reports to be, say, burning, or None."""
        return None

    def describe_attribute(
        self, knowledge: KnowledgeBase, name: str, frame: str, seen: Value | None = None
    ) -> Attribute | None:
        """
        What a property is that no frame has: whether it is true or not, a number or a word, and what has it.  None if it is none.

        :param seen: what was observed, if it was.
        """
        return None

    def describe_background(self, knowledge: KnowledgeBase, frame: str) -> tuple[Trait, ...]:
        """What else people know about something that there is a frame for.  It has passed the checks."""
        return ()

    def tell_more(self, knowledge: KnowledgeBase, kind: str, topic: Topic) -> Told | None:
        """What there is to say on one topic of a kind of thing that has a frame, or None.  It has passed the checks."""
        return None

    def tell_value(self, knowledge: KnowledgeBase, frame: str, slot: Slot) -> Default | None:
        """What is usual for one slot of a frame, or None.  The slot says what form the answer has.  It has passed the checks."""
        return None

    def tell_uses(self, knowledge: KnowledgeBase, kind: str) -> tuple[Use, ...] | None:
        """Which roles such a thing usually plays in actions that there are frames for, or None if nobody can tell."""
        return None

    def explain_misfit(self, knowledge: KnowledgeBase, kind: str, seen: dict[str, Value]) -> Misfit | None:
        """What to make of something that was taken for such a thing and does not fit, or None if nobody can tell."""
        return None

    def other_places(
        self, knowledge: KnowledgeBase, kind: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        """Where such a thing is kept if there is none of its usual places, the best first, with how often."""
        return ()

    def place_of_contents(self, knowledge: KnowledgeBase, substance: str) -> Default | None:
        """Where a thing is kept because of the substance in it, as far as that is written down.  No model is asked."""
        return None

    def other_vessels(
        self, knowledge: KnowledgeBase, substance: str, usual: tuple[str, ...]
    ) -> tuple[tuple[str, float], ...]:
        """What a substance is poured from if there is none of its usual vessels, the best first, with how often."""
        return ()

    def meaning_of(self, knowledge: KnowledgeBase, word: str, names: tuple[str, ...]) -> str | None:
        """Which of these frames a word is only another name for, or None if it means something else."""
        return None

    def suggest_kind(self, knowledge: KnowledgeBase, looks: Looks) -> str | None:
        """Which known kind something is after all, although no frame fits what it looks like, or None."""
        return None


class DescribesActions:
    """Knows what one can do, and what can happen."""

    def describe_action(
        self, knowledge: KnowledgeBase, name: str | None, goal: Goal | None, instruction: str | None
    ) -> tuple[ActionDescription, ...]:
        """
        Describe an unknown action, asked for by name, by what it has to bring about, or by
        both.  If it is a special case of a more general one that is missing as well, that comes
        first.  Whatever is returned has passed the checks.  Empty if it is unknown here too.
        """
        return ()

    def name_filler(self, knowledge: KnowledgeBase, action: type[Action], role: str, instruction: str) -> str | None:
        """The kind of thing that plays a role the instruction leaves open, or None."""
        return None

    def describe_event(self, knowledge: KnowledgeBase, name: str, clause: str) -> EventDescription | None:
        """What an event changes and what is to be done about it, or None.  It has passed the checks."""
        return None


class DescribesRooms:
    """Knows what rooms are like, what can be going on in them, and how people want them."""

    def describe_scene(
        self, knowledge: KnowledgeBase, name: str | None, surfaces: tuple[str, ...]
    ) -> SceneDescription | None:
        """
        A sort of room that no frame describes, by its name or else by the surfaces in it, or None.  It has passed
        the checks.
        """
        return None

    def describe_scenario(self, knowledge: KnowledgeBase, occasion: str) -> ScenarioDescription | None:
        """What a table set for an occasion looks like, or None.  Whatever is returned has passed the checks."""
        return None

    def describe_state(self, knowledge: KnowledgeBase, word: str) -> StateDescription | None:
        """What has to hold for a room to be as a word says, or None.  It has passed the checks."""
        return None

    def describe_situation(self, knowledge: KnowledgeBase, clues: tuple[str, ...]) -> tuple[SituationDescription, ...]:
        """
        What may be going on in a room of which no known situation explains the clues, likeliest first.
        They have passed the checks.  The first that fits what is seen is kept.
        """
        return ()

    def describe_story(self, knowledge: KnowledgeBase, run: tuple[Happening, ...]) -> StoryDescription | None:
        """What usually happens one after another when these do, which they did several times, or None."""
        return None


class Judges:
    """Can tell whether what others said is right."""

    def are_same(self, knowledge: KnowledgeBase, name: str, other: str) -> bool | None:
        """Whether two frames that say much the same are two names for one thing, or None if that is unclear."""
        return None

    def ask_again(self, knowledge: KnowledgeBase, frame: str, claim: Claim, way: Way) -> Value | None:
        """The value of a slot, asked for without saying what was answered before.  None if nobody can tell."""
        return None

    def object_to(self, knowledge: KnowledgeBase, frame: str, claims: tuple[Claim, ...]) -> dict[str, str] | None:
        """What speaks against some of the claims about a frame, by slot.  None if there is nobody to ask."""
        return None


class Describer(DescribesThings, DescribesActions, DescribesRooms, Judges):
    """Everything together, as a knowledge base needs it."""

    origin: typing.ClassVar[str] = "handwritten"
    """Who is behind it, as it is noted with what it says."""

    @property
    def kind_names(self) -> typing.Collection[str]:
        """Kinds of things that it can describe for certain, without having to ask anybody."""
        return ()

    @property
    def written_actions(self) -> dict[str, ActionDescription]:
        """The same for actions, with what it would say of them."""
        return {}

    def parent_of(self, kind: str) -> str | None:
        """Of a kind that it can describe for certain, the more general one."""
        return None

    def by_heart(self) -> Describer | None:
        """Whoever of them can answer without a language model."""
        return self if self.origin != "model" else None

    @property
    def name(self) -> str:
        """The same more exactly, such as which model it was."""
        return self.origin
