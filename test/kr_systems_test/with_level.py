"""
CRAM's own liquid in the scenes of the kitchen test, for trying the settings together with the Flanagan layer that pours until a level is reached.

The liquid has the true level.  Our property system asks the world agent for such a level if there is one, so for this test it is kept from it, and asks only
for what somebody has noted down, as in the test before.  Otherwise nothing would be unknown to it.
"""
from dataclasses import dataclass

import math

from kr_systems.knowledge_systems.properties.digital_twin import reading
import semantic_digital_twin.semantic_annotations.semantic_annotations as S
from kr_systems import NOT_KNOWN
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel
from kr_systems.world.world_agent import FillLevelOf, RoomInside


@dataclass(eq=False, kw_only=True)
class NotedLevelOf(FillLevelOf):
    """Takes the place of the agent's question where the property system asks for the level."""

    _measured = None


@dataclass(eq=False, kw_only=True)
class NobodyMeasured(RoomInside):
    """The same for how much goes into something."""

    def __call__(self) -> float:
        return NOT_KNOWN


reading.FillLevelOf, reading.RoomInside = NotedLevelOf, NobodyMeasured


def volume(t):
    """How much goes into a round vessel, in cubic metres."""
    return math.pi * (t["radius"] - t.get("wall", 0.004)) ** 2 * (t["height"] - t.get("wall", 0.004))


@dataclass(eq=False, kw_only=True)
class CartonWithLevel(S.MilkCarton, HasFillLevel):
    """CRAM's milk carton has no fill level of its own, and neither have the others."""


@dataclass(eq=False, kw_only=True)
class MugWithLevel(S.Mug, HasFillLevel):
    """See above."""


@dataclass(eq=False, kw_only=True)
class CupWithLevel(S.Cup, HasFillLevel):
    """See above."""


@dataclass(eq=False, kw_only=True)
class BowlWithLevel(S.Bowl, HasFillLevel):
    """See above."""


KINDS = {"MilkCarton": CartonWithLevel, "Mug": MugWithLevel, "Cup": CupWithLevel, "Bowl": BowlWithLevel}


def fill(made, data, into):
    for name in ("milk", into):
        made[name].measured_capacity = volume(data[name])  # not the box around it
        made[name].initialize_fill_level(initial_fill=data[name]["fill"])
    made[into].receive_outflow_from(source=made["milk"])


def judge_liquid(found, data, into, levels):
    """The same rules, but with what CRAM's liquid did instead of the largest angle.  What leaves the carton and does not arrive has run over."""
    (source, vessel), (source_end, vessel_end) = levels[0], levels[-1]
    left, arrived = (source - source_end) * volume(data["milk"]) * 1e6, (vessel_end - vessel) * volume(data[into]) * 1e6
    room = (1 - vessel) * volume(data[into]) * 1e6
    why = [w for w in found["why_not"] if w not in ("ran over", "nothing poured", "spilled")]
    if left > arrived + 2:
        why.append("ran over")
    if arrived < 20:
        why.append("nothing poured")
    return {"ml_poured": left, "ml_arrived": arrived, "ml_room": room, "levels": [source, vessel, source_end, vessel_end], "into": into,
            "little": 20 <= arrived < 0.25 * min(room, source * volume(data["milk"]) * 1e6), "why_not": why, "success": not why}
