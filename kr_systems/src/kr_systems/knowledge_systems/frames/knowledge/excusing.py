"""
Why something counts as a cup although it is not quite like one.  Minsky's list: it is hidden from here, it has broken
off, it is a toy, or it is just an unusual one.  An excuse with a reason says more than an excuse, because each leads to
something else to believe, and to something else to do.
"""

from __future__ import annotations

import enum
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.sides import SIDE_VIEWS, tells
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.matching import Fit
    from kr_systems.knowledge_systems.frames.knowledge.recognition import Viewpoint
    from kr_systems.knowledge_systems.frames.knowledge.settings import Excusing

SIZES = ("width", "height", "length")
SIGNS_OF_DAMAGE = ("broken", "cracked", "chipped")


class Reason(enum.Enum):
    HIDDEN = "hidden"
    BROKEN = "broken"
    TOY = "toy"
    VARIANT = "variant"


@dataclass(frozen=True, kw_only=True)
class Excuse:
    reason: Reason
    sentence: str
    """In words that go on after 'it is taken for a Cup'."""
    implies: dict[str, tuple[bool, float]] = field(default_factory=dict)
    """What is to be believed of it because of that, with confidences."""


@dataclass(frozen=True, kw_only=True)
class Excuser:
    settings: Excusing

    def unseen(self, features: dict[str, Value], view: Viewpoint, slots: dict[str, Slot]) -> list[Excuse]:
        """What is missing only because of where it was seen from."""
        if view.seen_from is None:
            return []
        return [
            Excuse(
                reason=Reason.HIDDEN,
                sentence=f"its {_plain(name)} is not seen from the {view.seen_from}, and may be on the far side",
            )
            for name in SIDE_VIEWS[view.seen_from].may_hide
            if name in slots
            and slots[name].typical is True
            and not tells(name, features.get(name, True), view.seen_from)
            and not any(tells(name, seen[name], side) for side, seen in view.others.items() if name in seen)
        ]

    def of(self, fit: Fit, state: dict[str, Value], slots: dict[str, Slot]) -> Excuse | None:
        """
        Why it may be one after all, although this does not fit.

        :param state: what else was seen of it, such as cracks.
        """
        if len(fit.differences) != 1:
            return None
        [difference] = fit.differences
        name, usual = difference.slot, slots.get(difference.slot)
        if usual is not None and difference.direction == "no" and name.startswith("has_"):
            part = _plain(name)
            if sign := next((sign for sign in SIGNS_OF_DAMAGE if state.get(sign) is True), None):
                return Excuse(
                    reason=Reason.BROKEN,
                    sentence=f"its {part} has most likely broken off, because it is {sign}",
                    implies={f"{part.replace(' ', '_')}_broken": (True, self.settings.broken_if_damaged)},
                )
            if usual.confidence >= self.settings.always_has_one:
                return Excuse(
                    reason=Reason.BROKEN,
                    sentence=f"its {part} may have broken off, because nearly all have one",
                    implies={f"{part.replace(' ', '_')}_broken": (True, self.settings.broken_if_missing)},
                )
        return Excuse(reason=Reason.VARIANT, sentence="it is an unusual one")

    def toy(self, features: dict[str, Value], fit: Fit, slots: dict[str, Slot]) -> Excuse | None:
        """Everything about it is right, but all of it is too small by the same factor."""
        factors = [
            features[name] / slots[name].typical
            for name in SIZES
            if isinstance(features.get(name), float) and name in slots and isinstance(slots[name].typical, float)
        ]
        if any(d.slot not in (*SIZES, "weight") or d.direction != "less" for d in fit.differences):
            return None
        if len(factors) < len(SIZES) or not max(factors) <= self.settings.toy_at_most or min(factors) <= 0:
            return None
        if max(factors) / min(factors) > self.settings.toy_alike:
            return None
        return Excuse(
            reason=Reason.TOY,
            sentence=f"it may be a toy, because all of it is {1 / (sum(factors) / len(factors)):.1f} times too small",
            implies={"toy": (True, self.settings.sure_of_toy)},
        )


def _plain(name: str) -> str:
    return name.removeprefix("has_").replace("_", " ")
