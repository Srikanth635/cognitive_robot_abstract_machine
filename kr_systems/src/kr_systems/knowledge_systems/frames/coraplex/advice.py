"""What the frames say about a designator.  The fields of Coraplex come first, and what the frames add comes after them."""

from __future__ import annotations

import typing
from collections.abc import Iterator
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames import FrameNode, Representation, RoleChoice
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody

from kr_systems.knowledge_systems.frames.coraplex.designators import DesignatorField, State
from kr_systems.knowledge_systems.frames.coraplex.outcome import Expected


@dataclass(frozen=True, kw_only=True)
class FieldAdvice:
    """One field of the designator, with what the frames know about it."""

    field: DesignatorField
    role: str | None = None
    """The role in the frame that it fills, if there is one."""
    entity: str | None = None
    """What fills it, or would as a rule, under the name that the frames use.  None if several are equally usual."""
    choice: RoleChoice | None = None
    """For a field that was left open, who could fill it."""
    suggested: tuple[HasRootBody, ...] = ()
    """What usually fills it and is there, as annotations of the digital twin, the most usual first."""
    by_rank: tuple[tuple[HasRootBody, ...], ...] = ()
    """The same in groups, the most usual group first.  Those in one group are equally usual, and which of them it is to be
    is up to whoever carries out the action."""
    remark: str = ""

    @property
    def path(self) -> str:
        return self.field.path

    def __str__(self) -> str:
        remark = f". {self.remark}" if self.remark else ""
        return f"{self.path} ({self.field.state.value}): {self._shown}{remark}"

    @property
    def _shown(self) -> str:
        if self.choice:
            return str(self.choice).partition(": ")[2]
        if self.entity:
            return self.entity
        return _short(self.field.value) if self.field.state is State.STATED else "left to Coraplex"


@dataclass(frozen=True, kw_only=True)
class Advice:
    """What the frames say about one step of a designator.  Most designators have only one."""

    designator: str
    """The name of the action in Coraplex."""
    fields: tuple[FieldAdvice, ...]
    representation: Representation
    """All frames, with the world as it is.  For a later step, as the steps before it should leave it."""
    leads_to: tuple[Expected, ...] = ()
    """What the frame after the action says, as far as that can be told, with who and which place is meant."""
    if_chosen: tuple[Expected, ...] = ()
    """What it says of things that the frames left open, such as which of two mugs is poured into.  Whoever chooses has to say so to have it checked."""

    @property
    def problem(self) -> str | None:
        return self.representation.problem

    @property
    def frame(self) -> FrameNode | None:
        """The frame of the action itself."""
        goals = self.representation.goals
        return self.representation.frame(goals[0]) if goals else None

    def field(self, path: str) -> FieldAdvice:
        return next(found for found in self.fields if found.path == path)

    @property
    def open_fields(self) -> tuple[FieldAdvice, ...]:
        """Those that something has to be found for before the action can be carried out."""
        return tuple(found for found in self.fields if found.field.state in (State.OPEN, State.CANDIDATES))

    @property
    def added(self) -> dict[str, typing.Any]:
        """What the frame says about the action and Coraplex has no field for, such as the usual amount."""
        roles = {found.role for found in self.fields}
        slots = self.frame.slots if self.frame else ()
        return {slot.name: slot for slot in slots if slot.name not in roles}

    def lines(self) -> Iterator[str]:
        frame = f" as [{self.frame.id}]" if self.frame else ""
        yield f"{self.designator}{frame}" + (f", problem: {self.problem}" if self.problem else "")
        for found in self.fields:
            if found.field.state is not State.DEFAULT:
                yield f"  {found}"
        kept = [f"{f.path}={_short(f.field.value)}" for f in self.fields if f.field.state is State.DEFAULT]
        if kept:
            yield f"  defaults of Coraplex: {', '.join(kept)}"
        yield from (f"  added: {slot}" for slot in self.added.values())
        if self.frame:
            yield from (f"  usually: {step}" for step in self.frame.steps)
            for title, moment in (("before", self.frame.starts_as), ("after", self.frame.ends_as)):
                if moment:
                    yield f"  {title}: {'; '.join(map(str, moment.slots))}"
            for expected in self.frame.expectations:
                repair = f", which usually takes [{expected.repair}]" if expected.repair else ""
                yield f"  expects {expected.sentence}: {expected.verdict}{repair}"

    def __str__(self) -> str:
        return "\n".join(self.lines())


def _short(value: typing.Any) -> str:
    """A value in a few words.  Bodies and poses are long."""
    if value is None or isinstance(value, bool | int | float | str):
        return "nothing said" if value is None else str(value)
    name = getattr(value, "name", None)
    return str(name) if name is not None else type(value).__name__
