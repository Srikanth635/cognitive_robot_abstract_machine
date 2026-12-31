"""
What there is to know of a thing, in seven topics.  Each is one short question to a language model, and the answers to
the ones before are shown with it.  What nobody waits for is asked when there is time.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice, Enquiry
from kr_systems.knowledge_systems.frames.frame_classes.looks import Cue
from kr_systems.knowledge_systems.frames.frame_classes.parts import PartOf
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default


class Topic(enum.Enum):
    FAMILY = "what kind of thing it is"
    BUILD = "its size, weight and material"
    SHAPE = "its shape and parts"
    LOOKS = "what it looks like"
    USES = "what it is good for"
    MIXED_UP = "what it is mixed up with"
    BEFORE_USE = "what to find out before it is used"

    @property
    def slots(self) -> tuple[str, ...]:
        """The slots that it is about, if it is about values."""
        return SLOTS.get(self, ())


SLOTS = {
    Topic.BUILD: ("width", "height", "length", "weight", "capacity", "material", "location"),
    Topic.SHAPE: ("form", "open_at", "has_handle"),
    Topic.LOOKS: ("colour", "finish"),
}
AT_ONCE = (Topic.FAMILY, Topic.BUILD, Topic.SHAPE)
"""What has to be known before anything can be done with a thing."""


@dataclass(frozen=True, kw_only=True)
class Told:
    """What somebody says of a kind of thing on one topic, or on several.  It has passed the checks."""

    defaults: dict[str, Default] = field(default_factory=dict)
    parts: tuple[PartOf, ...] = ()
    traits: tuple[Trait, ...] = ()
    serves: tuple[str, ...] = ()
    applicable_states: tuple[str, ...] = ()
    cues: tuple[Cue, ...] = ()
    advice: tuple[Advice, ...] = ()
    enquiries: tuple[Enquiry, ...] = ()

    def __add__(self, other: Told) -> Told:
        return Told(
            defaults=self.defaults | other.defaults,
            parts=self.parts + other.parts,
            traits=self.traits + other.traits,
            serves=tuple(dict.fromkeys(self.serves + other.serves)),
            applicable_states=tuple(dict.fromkeys(self.applicable_states + other.applicable_states)),
            cues=self.cues + other.cues,
            advice=self.advice + other.advice,
            enquiries=self.enquiries + other.enquiries,
        )
