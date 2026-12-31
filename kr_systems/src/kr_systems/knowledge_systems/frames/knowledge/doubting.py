"""
What a person should look at: what a language model said and nobody uses, what is used although it is a little odd, and what was
written down but stands out among similar things.  To stand out is no mistake, since every family has odd members.  Whatever a person
has said or somebody has seen is not on the list.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Substance
from kr_systems.knowledge_systems.frames.frame_classes.fixed import fixed_facts
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.comparing import Peers
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin
from kr_systems.knowledge_systems.frames.knowledge.examining import WITHOUT_ASKING, Case
from kr_systems.knowledge_systems.frames.knowledge.suitability import suited_for
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust, is_careful

WRITTEN = "handwritten"


@dataclass(frozen=True, kw_only=True)
class Doubt:
    """One fact that may be wrong."""

    frame: str
    slot: str
    """Or what it is said to be used for."""
    value: Value | None
    unit: str | None
    why: str
    is_used: bool
    """If not, what is usual for its family counts instead."""
    is_slight: bool
    """It is only a little odd."""
    by: str
    """Who said it."""

    @property
    def rank(self) -> int:
        """The lower, the more urgent: what is used although it is odd comes first."""
        return (0 if self.is_used else 1) + (2 if self.is_slight else 0)

    def __str__(self) -> str:
        if self.value is None:
            return self.slot
        return f"{self.slot} {Slot(unit=self.unit).describe(self.value)}"


class Doubts:
    """Looks through what is known, as it is now, without asking anybody."""

    def __init__(self, knowledge: KnowledgeBase):
        self._knowledge = knowledge
        self._peers = Peers(knowledge)

    def all(self) -> list[Doubt]:
        """The most urgent ones first."""
        frames = (*self._knowledge.kinds, *self._knowledge.actions)
        return sorted((doubt for frame in frames for doubt in self.of(frame)), key=lambda doubt: doubt.rank)

    def of(self, frame: type[Frame]) -> list[Doubt]:
        """What is doubtful about what was said of this very frame, and not of its family."""
        found = {doubt.slot: doubt for doubt in self._of_what_was_written(frame)}
        found |= {doubt.slot: doubt for doubt in self._of_what_a_model_said(frame)}
        return sorted([*found.values(), *self._of_uses(frame)], key=lambda doubt: doubt.rank)

    def _of_uses(self, frame: type[Frame]) -> Iterator[Doubt]:
        """What a model says it is used for, although other things are used for that.  A new sort of thing may well be."""
        knowledge = self._knowledge
        for use in knowledge.learned_uses:
            if use.thing != frame.__name__ or use.origin == WRITTEN or not knowledge.knows_action(use.action):
                continue
            suited = suited_for(knowledge, knowledge.action(use.action)).get(use.role)
            if suited and suited.rules_out(knowledge, use.thing):
                yield Doubt(
                    frame=use.thing,
                    slot=f"used as the {use.role} of {use.action}",
                    value=None,
                    unit=None,
                    why=f"that is usually {suited}",
                    is_used=True,
                    is_slight=False,
                    by=use.origin,
                )

    def _of_what_a_model_said(self, frame: type[Frame]) -> Iterator[Doubt]:
        """What the checks found when it said so, unless that is settled by now."""
        for claim in self._knowledge.claims.get(frame.__name__, ()):
            if self._is_settled(frame, claim.slot) or not (claim.objection or claim.doubt):
                continue
            is_used = self._knowledge.trust(frame, claim.slot) in (Trust.PLAUSIBLE, Trust.CONFIRMED)
            yield _doubt(frame, claim, claim.objection or claim.doubt, is_used=is_used, is_slight=not claim.objection)

    def _of_what_was_written(self, frame: type[Frame]) -> Iterator[Doubt]:
        """The same checks for what nobody has examined so far."""
        said = self._written(frame) if issubclass(frame, Entity) else {}
        if not said:
            return
        case = Case(knowledge=self._knowledge, frame=frame, claims=said, peers=self._peers)
        found = {}
        for check in WITHOUT_ASKING:
            found = {slot: (why, True) for slot, why in check.doubts(case).items()} | found
            found |= {slot: (why, False) for slot, why in check.objections(case).items() if found.get(slot, ("", True))[1]}
        for slot, (why, is_slight) in found.items():
            if not self._goes_without_saying(frame, said[slot], is_slight):
                yield _doubt(frame, said[slot], why, is_used=True, is_slight=is_slight)

    def _goes_without_saying(self, frame: type[Frame], claim: Claim, is_slight: bool) -> bool:
        """
        Whether it is not worth a person's time: a rare word such as a colour of its own, what a whole family of things has, or what is
        on the safe side anyway.
        """
        is_family = any(frame in kind.lineage()[1:] for kind in self._knowledge.kinds)
        return is_careful(claim.slot, claim.value) or isinstance(claim.value, str) and (is_slight or is_family)

    def _written(self, frame: type[Frame]) -> dict[str, Claim]:
        """What was written of the frame itself, as if somebody had claimed it now."""
        knowledge, origin = self._knowledge, self._knowledge.origin(frame)
        if frame in (Item, Substance) or origin in (Origin.WORLD_MODEL, Origin.BORROWED):
            return {}  # what holds for things in general, or was only copied from something similar
        return {
            name: Claim(slot=name, value=slot.typical, unit=slot.unit, by=slot.origin or origin.value)
            for name, slot in knowledge.slots(frame).items()
            if slot.typical is not None
            and not (slot.transient or slot.is_part)
            and knowledge.is_of_its_own(frame, name)
            and knowledge.claim(frame.__name__, name) is None
            and not self._is_settled(frame, name)
        }

    def _is_settled(self, frame: type[Frame], slot: str) -> bool:
        if slot in fixed_facts(frame) or self._knowledge.sightings(frame.__name__, slot):
            return True
        claim = self._knowledge.claim(frame.__name__, slot)
        return claim is not None and self._knowledge.trust(frame, slot) is Trust.CONFIRMED


def _doubt(frame: type[Frame], claim: Claim, why: str, is_used: bool, is_slight: bool) -> Doubt:
    return Doubt(
        frame=frame.__name__,
        slot=claim.slot,
        value=claim.value,
        unit=claim.unit,
        why=why,
        is_used=is_used,
        is_slight=is_slight,
        by=claim.by,
    )


def report(doubts: list[Doubt]) -> str:
    """The list in three parts."""
    parts = {
        "Used although it is odd": [d for d in doubts if d.is_used and not d.is_slight],
        "Said by a model, but odd and not used": [d for d in doubts if not d.is_used],
        "Used, and only a little odd": [d for d in doubts if d.is_used and d.is_slight],
    }
    lines = [line for title, some in parts.items() if some for line in (f"{title}:", *_together(some))]
    return "\n".join(lines) or "Nothing is doubtful."


def _together(doubts: list[Doubt]) -> Iterator[str]:
    """One line for what does not go together, such as a form and two sizes."""
    lines: dict[tuple[str, str], list[Doubt]] = {}
    for doubt in doubts:
        lines.setdefault((doubt.frame, doubt.why), []).append(doubt)
    for (frame, why), alike in lines.items():
        yield f"  {frame}: {', '.join(str(doubt) for doubt in alike)}. {why[0].upper()}{why[1:].rstrip('.')}."
