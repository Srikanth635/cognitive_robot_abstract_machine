"""
What the same thing looks like from different sides, and what can be concluded from what it looks like.  These are most
probable values, like every default: what is seen of a thing takes their place.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.sides import ABOVE, SIDE
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

OUTLINES: dict[str, dict[str, str]] = {
    "cylinder": {ABOVE: "circle", SIDE: "rectangle"},
    "cone": {ABOVE: "circle", SIDE: "trapezoid"},
    "box": {ABOVE: "rectangle", SIDE: "rectangle"},
    "bowl": {ABOVE: "circle", SIDE: "half circle"},
    "disc": {ABOVE: "circle", SIDE: "line"},
    "ball": {ABOVE: "circle", SIDE: "circle"},
    "oval": {ABOVE: "oval", SIDE: "oval"},
    "bar": {ABOVE: "line", SIDE: "line"},
}
"""For every form, its outline from each side.  A new form needs an entry here."""

AS_WIDE_AS_LONG = ("width", "length", 0.0, 1.1)
ROUND = ("width", "length", 0.09, 1.1)
OPEN_DISH = ("width", "length", 0.4, 1.1)
PROPORTIONS: dict[str, tuple[tuple[str, str, float, float], ...]] = {
    "cylinder": (ROUND,),
    "cone": (ROUND,),
    "box": (AS_WIDE_AS_LONG,),
    "bowl": (OPEN_DISH, ("height", "length", 0.1, 1.2)),
    "disc": (OPEN_DISH, ("height", "length", 0.0, 0.35)),
    "ball": (("width", "length", 0.7, 1.1), ("height", "length", 0.7, 1.4)),
    "oval": (("width", "length", 0.45, 1.0), ("height", "length", 0.4, 1.0)),
    "bar": (("width", "length", 0.0, 0.5), ("height", "length", 0.0, 0.5)),
}
"""For every form, between what limits one size lies, divided by another.  A handle counts for the length only."""


def outline(form: Value | None, seen_from: str | None) -> str | None:
    """What something of a form looks like from a side, or None if that is not known."""
    return OUTLINES.get(str(form), {}).get(seen_from or "")


@dataclass(frozen=True, kw_only=True)
class Cue:
    """Something that can be seen and that tells about something that cannot."""

    sign: str = documented("snake_case, what is seen, a truth value, e.g. steaming.")
    kind: str = documented("The class of things that it tells something about, e.g. Item or Surface.")
    slot: str = documented("What it tells about, a truth value, e.g. hot.")
    value: bool = documented("What that most likely is.")
    how_likely: float = documented("0 to 1.")
    because: str = documented("Why, in a few words.", default="")
    origin: str = "handwritten"


CUES: tuple[Cue, ...] = (
    Cue(sign="steaming", kind="Item", slot="hot", value=True, how_likely=0.95, because="hot liquid gives off steam"),
    Cue(sign="glowing", kind="Surface", slot="hot", value=True, how_likely=0.95, because="hot metal glows"),
    Cue(sign="misted", kind="Item", slot="cold", value=True, how_likely=0.8, because="water settles on cold things"),
    Cue(sign="cracked", kind="Item", slot="broken", value=True, how_likely=0.7, because="it will not hold much longer"),
    Cue(sign="puddle", kind="Surface", slot="clean", value=False, how_likely=0.95, because="something was spilt"),
    Cue(sign="crumbs", kind="Surface", slot="clean", value=False, how_likely=0.95, because="somebody has eaten there"),
    Cue(sign="stained", kind="Item", slot="used", value=True, how_likely=0.8, because="somebody has eaten from it"),
)
