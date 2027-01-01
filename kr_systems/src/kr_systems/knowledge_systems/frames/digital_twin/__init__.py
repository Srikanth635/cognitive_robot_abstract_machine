"""
Where the frames meet CRAM: worlds and annotations of its semantic digital twin (SDT) go in, and beliefs and
descriptions of frames come out.  Only this package knows both.  Neither side is changed for it.
"""

from kr_systems.knowledge_systems.frames import *  # noqa: F403  (what is given on is in __all__)
from kr_systems.knowledge_systems.frames import predicates

from kr_systems.knowledge_systems.frames.digital_twin.annotations import (
    BreadBasket,
    Carafe,
    Contents,
    CutleryTray,
    DescribedSurface,
    Glass,
    HouseholdState,
    JamJar,
    Jar,
    Jug,
    NamedSpot,
    PaperCup,
    Trolley,
)
from kr_systems.knowledge_systems.frames.digital_twin.asking import Frames, SeenThing
from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Correspondence
from kr_systems.knowledge_systems.frames.digital_twin.describing import AnnotationDescriber
from kr_systems.knowledge_systems.frames.digital_twin.querying import Match, household_knowledge, learn_library, matches, typical_of
from kr_systems.knowledge_systems.frames.digital_twin.reading import WorldReader

__all__ = [
    "AnnotationDescriber",
    "AnswerFrames",
    "BreadBasket",
    "Carafe",
    "Contents",
    "Correspondence",
    "CutleryTray",
    "DescribedSurface",
    "Frames",
    "Glass",
    "HouseholdState",
    "JamJar",
    "Jar",
    "Jug",
    "KnownFrame",
    "KnownSlot",
    "Match",
    "NamedSpot",
    "PaperCup",
    "SeenThing",
    "ShownAction",
    "ShownFrame",
    "Trolley",
    "WorldReader",
    "known_frames",
    "known_slots",
    "household_knowledge",
    "learn_library",
    "matches",
    "BelongsIn",
    "CallsFor",
    "Causes",
    "CouldBeUsedIn",
    "CouldGoIn",
    "Enables",
    "HasSlot",
    "Involves",
    "IsAKindOf",
    "IsDoubtful",
    "IsFixed",
    "IsUsedIn",
    "Precedes",
    "Requires",
    "frames_in_use",
    "use_frames",
    *predicates.__all__,
    "typical_of",
]
