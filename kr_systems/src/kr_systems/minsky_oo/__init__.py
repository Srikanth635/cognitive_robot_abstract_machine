"""Minsky frames as Python classes: a generator of frames, and a stereotype knowledge base that grows by use."""

from .asking import predicates
from .asking.answers import AnswerFrames, ShownAction, ShownFrame
from .asking.frames import Frames
from .asking.in_use import frames_in_use, use_frames, use_otherwise
from .asking.known import (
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
from .asking.laying_out import lay_out
from .asking.library import known_frames, known_slots, learn_library
from .asking.predicates import *  # noqa: F403
from .asking.verbs import (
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
from .boundary.beliefs import Beliefs, Component, Look, Sighting, Someone
from .boundary.inputs import (
    ActionInput,
    EventInput,
    Filler,
    Input,
    InstructionInput,
    ScenarioInput,
    TextInput,
    WorldInput,
)
from .boundary.representation import (
    Candidate,
    ExpectationState,
    FilledSlot,
    FrameNode,
    Moment,
    Representation,
    RoleChoice,
    StepShown,
)
from .frames.background import Trait
from .frames.expressions import SlotOf
from .frames.parts import PartOf
from .frames.slots import Slot, Value, slot
from .generator import FrameGenerator, Understanding
from .knowledge.base import KnowledgeBase
from .knowledge.conflicts import Conflict, Person
from .knowledge.describer import Describer, Looks
from .knowledge.descriptions import Default, Description, Origin
from .knowledge.settings import Settings
from .knowledge.specific import general_name
from .language.contracts import LanguageModel
from .language.models import Agreeing, Claude, Journal, Prepared, Recorded
from .reading.readers import InputReader, InTurn, ModelReader, PatternReader
from .writing.describers import ExampleDescriber, Lookalike, ModelDescriber, StepByStep
from .writing.library import InOrder, Library, Supplement, household

__all__ = [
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
