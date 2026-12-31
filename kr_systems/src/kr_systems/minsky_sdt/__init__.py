"""
Where the frames meet CRAM: worlds and annotations of its semantic digital twin (SDT) go in, and beliefs and
descriptions of frames come out.  Only this package knows both.  Neither side is changed for it.
"""

from kr_systems.minsky_oo import *  # noqa: F403  (what is given on is in __all__)
from kr_systems.minsky_oo import predicates

from .annotations import (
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
from .asking import Frames, SeenThing
from .correspondence import Correspondence
from .describing import AnnotationDescriber
from .querying import Match, learn_library, matches, typical_of
from .reading import WorldReader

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
