"""
What an action or an event starts from and what it leads to, as two frames.  They share their
terminals, so each says something about the same slots, and what the action or event changes is found
by comparing them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.expressions import Expression, SlotOf, evaluate, parse, requirement
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.records import documented
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value


@dataclass(frozen=True, kw_only=True)
class Aspect:
    """What one slot of one of the things holds at that moment."""

    slot: str = documented("role.slot, e.g. target.clean")
    holds: str | None = documented(
        "An expression over the names of the roles and numbers, and the values before. Null if it can be anything, or "
        "nobody can tell."
    )

    @classmethod
    def all(cls, held: dict[str, str | None]) -> tuple[Aspect, ...]:
        """A short way to write several."""
        return tuple(cls(slot=slot, holds=holds) for slot, holds in held.items())

    @property
    def terminal(self) -> SlotOf:
        """The slot as an object."""
        return parse(self.slot)

    @property
    def value(self) -> Expression | None:
        """What it holds as an object."""
        return None if self.holds is None else parse(self.holds)

    def __str__(self) -> str:
        return f"{self.slot} is {'anything' if self.holds is None else self.holds}"


@dataclass(frozen=True, kw_only=True)
class Chance:
    """How likely something is for one kind of thing, and for special cases of it that have no chance of their own."""

    kind: str = documented("A known class that the target can be of, or a material it can be made of.")
    confidence: float = documented("0 to 1, how often it happens to such a thing.")


@dataclass(frozen=True, kw_only=True)
class Possibility:
    """A slot of the frame afterwards that is not certain.  It is a default, and gives way to whatever is seen."""

    slot: str = documented("role.slot, a truth value, e.g. target.broken")
    becomes: bool = documented("What it may be now.")
    chances: tuple[Chance, ...] = documented(
        "By kind of target, the most general first. It cannot happen to a kind that nothing here covers."
    )
    given: str | None = documented(
        "An expression over the values before the event that must hold for it to be possible, or null.", default=None
    )


@dataclass(frozen=True, kw_only=True)
class Effect:
    """One slot in which the two frames differ."""

    slot: str
    was: str | None
    becomes: str

    def __str__(self) -> str:
        return f"{self.slot}: {self.was or 'anything'} becomes {self.becomes}"


@dataclass(frozen=True, kw_only=True)
class Snapshot:
    """How the things in an action or event are at one moment: the frame before it, or the one after it."""

    name: str
    """Such as AfterPlacing."""
    lineage: tuple[str, ...]
    """The name, and those of the frames it inherits from, nearest first."""
    aspects: tuple[Aspect, ...]
    possible: tuple[Possibility, ...] = ()

    def aspect(self, slot: str) -> Aspect | None:
        return next((aspect for aspect in self.aspects if aspect.slot == slot), None)

    def changes_to(self, later: Snapshot) -> tuple[Effect, ...]:
        """The slots that hold something else in a later frame of the same things."""
        found = []
        for aspect in later.aspects:
            earlier = self.aspect(aspect.slot)
            was = earlier.holds if earlier else None
            if aspect.holds not in (None, was, aspect.slot):
                found.append(Effect(slot=aspect.slot, was=was, becomes=aspect.holds))
        return tuple(found)


@dataclass(frozen=True, kw_only=True)
class Transition:
    """The two frames of an action or event."""

    before: Snapshot
    after: Snapshot

    @classmethod
    def of(
        cls,
        lineage: Iterable[str],
        before: Iterable[Aspect],
        after: Iterable[Aspect],
        possible: tuple[Possibility, ...] = (),
        requires: Iterable[str] = (),
    ) -> Transition:
        """
        :param lineage: what it belongs to, and what that inherits from, nearest first.
        :param requires: conditions that have to hold before it.  Those that say what a slot holds are
            part of the frame before, so nobody has to write them twice.
        """
        required = dict(found for text in requires if (found := requirement(text)))
        early: dict[str, str | None] = {aspect.slot: aspect.holds for aspect in before} | required
        late: dict[str, str | None] = {aspect.slot: aspect.holds for aspect in after}
        early |= {slot: None for slot in (*late, *(p.slot for p in possible)) if slot not in early}
        unsure = {possibility.slot for possibility in possible}
        shared = {slot: holds for slot, holds in early.items() if slot not in late and slot not in unsure}
        late |= {slot: slot if holds is None else holds for slot, holds in shared.items()}
        late = {slot: late[slot] for slot in early if slot in late}  # so that the two can be read side by side
        names = tuple(lineage)
        return cls(
            before=Snapshot(
                name=BEFORE + names[0], lineage=tuple(BEFORE + n for n in names), aspects=Aspect.all(early)
            ),
            after=Snapshot(
                name=AFTER + names[0],
                lineage=tuple(AFTER + n for n in names),
                aspects=Aspect.all(late),
                possible=possible,
            ),
        )

    @property
    def changes(self) -> tuple[Effect, ...]:
        """What is certainly different afterwards."""
        return self.before.changes_to(self.after)

    def carried_out_on(self, frame: Frame) -> list[tuple[Frame, str, Value | Frame]]:
        """
        What is different when it happens to the things in a frame: a thing, its slot, and the new
        value, as far as that can be told.
        """
        found = []
        for effect in self.changes:
            role, _, slot = effect.slot.partition(".")
            thing = getattr(frame, role)
            try:
                value = evaluate(effect.becomes, frame)
            except UnknownValue:
                continue
            if thing is not None:
                found.append((thing, slot, value))
        return found


BEFORE, AFTER = "Before", "After"
"""How the names of the two frames begin."""


def merged(general: tuple[Aspect, ...], special: tuple[Aspect, ...]) -> tuple[Aspect, ...]:
    """What one frame says together with what it inherits."""
    return tuple({aspect.slot: aspect for aspect in (*general, *special)}.values())
