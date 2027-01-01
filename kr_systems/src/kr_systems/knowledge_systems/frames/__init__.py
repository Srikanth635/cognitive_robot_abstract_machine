"""Minsky frames as Python classes: a generator of frames, and a stereotype knowledge base that grows by use."""

from kr_systems.knowledge_systems.frames.asking import predicates
from kr_systems.knowledge_systems.frames.asking.answers import AnswerFrames, ShownAction, ShownFrame
from kr_systems.knowledge_systems.frames.asking.frames import Frames
from kr_systems.knowledge_systems.frames.asking.in_use import frames_in_use, use_frames, use_otherwise
from kr_systems.knowledge_systems.frames.asking.known import (
    NOT_KNOWN,
    Catalogue,
    KnownAction,
    KnownClaim,
    KnownEndState,
    KnownEvent,
    KnownFrame,
    KnownMovement,
    KnownRoom,
    KnownSituation,
    KnownSlot,
    KnownState,
    KnownStep,
    KnownStory,
    KnownThing,
    Named,
    NoSuchName,
    NotKnown,
)
from kr_systems.knowledge_systems.frames.asking.laying_out import lay_out
from kr_systems.knowledge_systems.frames.asking.library import known_frames, known_slots, learn_library
from kr_systems.knowledge_systems.frames.asking.predicates import *  # noqa: F403
from kr_systems.knowledge_systems.frames.asking.verbs import (
    BelongsIn,
    CallsFor,
    Causes,
    CouldBeUsedIn,
    CouldGoIn,
    Enables,
    HasSlot,
    Involves,
    IsA,
    IsAKindOf,
    IsDoubtful,
    IsFixed,
    IsUsedIn,
    Precedes,
    Requires,
)
from kr_systems.knowledge_systems.frames.boundary.beliefs import Beliefs, Component, Look, Sighting, Someone
from kr_systems.knowledge_systems.frames.boundary.inputs import (
    ActionInput,
    EventInput,
    Filler,
    Input,
    InstructionInput,
    ScenarioInput,
    TextInput,
    WorldInput,
)
from kr_systems.knowledge_systems.frames.boundary.representation import (
    Candidate,
    ExpectationState,
    FilledSlot,
    FrameNode,
    Moment,
    Representation,
    RoleChoice,
    StepShown,
)
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES
from kr_systems.knowledge_systems.frames.frame_classes.expressions import SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.parts import PartOf
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, slot
from kr_systems.knowledge_systems.frames.generator import FrameGenerator, Understanding
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, Person
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer, Looks
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
from kr_systems.knowledge_systems.frames.knowledge.specific import general_name
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.language.models import Agreeing, Claude, Journal, Prepared, Recorded
from kr_systems.knowledge_systems.frames.reading.readers import InputReader, InTurn, ModelReader, PatternReader
from kr_systems.knowledge_systems.frames.writing.describers import ExampleDescriber, Lookalike, ModelDescriber, StepByStep
from kr_systems.knowledge_systems.frames.writing.library import InOrder, Library, Supplement, household

__all__ = [
    "ENTITIES",
    "ActionInput",
    "Agreeing",
    "AnswerFrames",
    "Beliefs",
    "BelongsIn",
    "CallsFor",
    "Candidate",
    "Catalogue",
    "Causes",
    "Claude",
    "Component",
    "Conflict",
    "CouldBeUsedIn",
    "CouldGoIn",
    "IsUsedIn",
    "Default",
    "Describer",
    "Description",
    "Enables",
    "EventInput",
    "ExampleDescriber",
    "ExpectationState",
    "FilledSlot",
    "Filler",
    "FrameGenerator",
    "FrameNode",
    "Frames",
    "HasSlot",
    "InOrder",
    "InTurn",
    "Input",
    "InputReader",
    "InstructionInput",
    "Involves",
    "IsA",
    "IsAKindOf",
    "IsDoubtful",
    "IsFixed",
    "Journal",
    "KnowledgeBase",
    "KnownAction",
    "KnownClaim",
    "KnownEndState",
    "KnownEvent",
    "KnownFrame",
    "KnownMovement",
    "KnownRoom",
    "KnownSituation",
    "KnownSlot",
    "KnownState",
    "KnownStep",
    "KnownStory",
    "KnownThing",
    "LanguageModel",
    "Library",
    "Look",
    "Lookalike",
    "Looks",
    "ModelDescriber",
    "ModelReader",
    "Moment",
    "NOT_KNOWN",
    "Named",
    "NoSuchName",
    "NotKnown",
    "Origin",
    "PartOf",
    "PatternReader",
    "Person",
    "Precedes",
    "Prepared",
    "Recorded",
    "Representation",
    "Requires",
    "RoleChoice",
    "ScenarioInput",
    "Settings",
    "ShownAction",
    "ShownFrame",
    "Sighting",
    "Slot",
    "SlotOf",
    "Someone",
    "StepByStep",
    "StepShown",
    "Supplement",
    "TextInput",
    "Trait",
    "Understanding",
    "Value",
    "WorldInput",
    "frames_in_use",
    "general_name",
    "household",
    "known_frames",
    "known_slots",
    "lay_out",
    "learn_library",
    "slot",
    "use_frames",
    "use_otherwise",
    *predicates.__all__,
]
