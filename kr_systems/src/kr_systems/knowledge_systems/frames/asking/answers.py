"""The frames of one answer, as objects that refer to each other and are asked in the same words as what is stored."""

from __future__ import annotations

import typing
from dataclasses import dataclass, field, replace

from krrood.entity_query_language.factories import variable

from kr_systems.knowledge_systems.frames.boundary.representation import (
    PART_OF,
    ExpectationState,
    FilledSlot,
    FrameNode,
    Moment,
    Representation,
    StepShown,
)
from kr_systems.knowledge_systems.frames.frame_classes.expressions import SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.asking.known import (
    NOT_KNOWN,
    Catalogue,
    KnownClaim,
    KnownFrame,
    KnownState,
    Named,
    NoSuchName,
    NotKnown,
)


class World(typing.Protocol):
    """Whoever knows what the names in an answer stand for, such as the reader of a digital twin."""

    def find(self, name: str) -> typing.Any:
        """What has that name, or None."""


@dataclass(kw_only=True, eq=False)
class AnswerFrames:
    """The frames of one answer, as objects that refer to each other."""

    answer: Representation
    catalogue: Catalogue
    reader: World | None = None
    _frames: dict[str, ShownFrame] = field(init=False, repr=False)
    _slots: set[str] = field(init=False, repr=False)
    """The slots that only frames of this answer have, such as the door of a fridge."""

    def __post_init__(self) -> None:
        self._frames = {
            node.id: (ShownAction if node.role in ACTIONS else ShownFrame)(node=node, among=self)
            for node in self.answer.frames
        }
        self._slots = {PART_OF, *(slot.name for node in self.answer.frames for slot in node.slots)}

    def check_slot(self, name: str) -> None:
        """
        :raises NoSuchName: if neither a frame of the answer nor any other has such a slot.
        """
        if name not in self._slots:
            self.catalogue.check_slot(name)

    def frame(self, name: str) -> ShownFrame:
        """
        :raises NoSuchName: if the answer has no frame of that name.
        """
        if name not in self._frames:
            raise NoSuchName(f"The answer has no frame {name!r}. It has {', '.join(self._frames)}.")
        return self._frames[name]

    def find(self, name: str | None) -> ShownFrame | None:
        return self._frames.get(name)

    def frame_of(self, thing: typing.Any) -> ShownFrame:
        """
        The frame for something in the world that the answer is about: an annotation, or what the world calls it.

        :raises NoSuchName: if the answer has none for it.
        """
        for frame in self._frames.values():
            entity = frame.node.grounding.entity if frame.node.grounding else None
            if entity is not None and (entity == thing if isinstance(thing, str) else frame.annotation is thing):
                return frame
        raise NoSuchName(f"The answer has no frame for {thing}.")

    @property
    def stored(self) -> list[ShownFrame]:
        """Every frame of the answer, as the domain of a variable."""
        return list(self._frames.values())

    def all(self) -> ShownFrame:
        """Every frame of the answer, as a variable of EQL."""
        return variable(ShownFrame, self.stored)

    def things(self) -> ShownFrame:
        """Things, their parts, places, people and the robot."""
        return variable(ShownFrame, [frame for frame in self._frames.values() if frame.node.role in THINGS])

    def actions(self) -> ShownAction:
        """What was asked for, and what usually brings about what that needs."""
        return variable(ShownAction, [frame for frame in self._frames.values() if frame.node.role in ACTIONS])


THINGS = ("thing", "part", "surface", "person", "robot")
ACTIONS = ("action", "possible action", "event")


@dataclass(kw_only=True, eq=False, repr=False)
class ShownFrame:
    """
    One frame of an answer.  What fills a slot can be asked for by its name: ``cup.weight`` is a number, and ``cup.location`` the frame
    of the place.  The verbs are those of :class:`~kr_systems.knowledge_systems.frames.asking.known.KnownFrame`, and say what is usual for such things.
    """

    node: FrameNode
    """The same as plain data, with everything that is not asked for here."""
    among: AnswerFrames

    @property
    def __class__(self) -> type:
        """As for :class:`~kr_systems.knowledge_systems.frames.asking.known.KnownFrame`: ``variable(Vessel, shown.stored)`` stands for the vessels of the answer."""
        return self.known.frame_class or type(self)

    @property
    def name(self) -> str:
        return self.node.id

    @property
    def known(self) -> KnownFrame | NotKnown:
        """What is stored of such things in general."""
        return self.among.catalogue.find(self.node.kind) or NOT_KNOWN

    def has_slot(self, slot: str) -> bool:
        return self.known.has_slot(slot) or any(slot == each.name for each in self.node.slots)

    def is_fixed(self, slot: str) -> bool:
        return self.known.is_fixed(slot)

    def involves(self, frame: Named, role: str | None = None) -> bool:
        return self.known.involves(frame, role)

    def belongs_in(self, place: Named) -> bool:
        return self.known.belongs_in(place)

    def could_go_in(self, place: Named) -> bool:
        return self.known.could_go_in(place)

    def is_used_in(self, action: Named) -> bool:
        return self.known.is_used_in(action)

    def could_be_used_in(self, action: Named) -> bool:
        return self.known.could_be_used_in(action)

    def requires(self, state: str | KnownState, value: Value = True, of: Named | ShownFrame | None = None) -> bool:
        return self.known.requires(state, value, of)

    def causes(self, state: str | KnownState, value: Value = True, of: Named | ShownFrame | None = None) -> bool:
        return self.known.causes(state, value, of)

    def enables(self, frame: Named | ShownFrame) -> bool:
        return self.known.enables(frame)

    def calls_for(self, frame: Named) -> bool:
        return self.known.calls_for(frame)

    def precedes(self, frame: Named) -> bool:
        return self.known.precedes(frame)

    @property
    def purposes(self) -> tuple[str, ...]:
        """What such things are good for, in a word, such as drinking."""
        return self.node.good_for

    @property
    def annotation(self) -> typing.Any:
        """What it is in the world that the answer is about, such as an annotation of the semantic digital twin, if it was found there."""
        grounding, reader = self.node.grounding, self.among.reader
        return reader.find(grounding.entity) if reader and grounding and grounding.entity else None

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return self.name == other if isinstance(other, str) else self is other

    def __hash__(self) -> int:
        return hash(self.name)

    def __getattr__(self, name: str) -> typing.Any:
        if name.startswith("_") or "among" not in self.__dict__:
            raise AttributeError(name)
        slot = self.slot(name)
        if not slot or slot.status == "unknown":
            return NOT_KNOWN
        return self.among.find(slot.frame) if slot.frame else slot.value

    def slot(self, name: str) -> FilledSlot | NotKnown:
        """
        What fills a slot, with how that is known and how sure it is.

        :raises NoSuchName: if no frame at all has such a slot.
        """
        found = next((slot for slot in self.node.slots if slot.name == name), None)
        if found is None:
            self.among.check_slot(name)
        return found or NOT_KNOWN

    def is_a(self, kind: Named) -> bool:
        wanted = self.among.catalogue.meant_by(kind)
        return wanted is not None and wanted.name in self.node.lineage

    def is_seen(self, slot: str) -> bool:
        """Whether what fills a slot was observed."""
        return self.slot(slot).status == "observed"

    def is_supposed(self, slot: str) -> bool:
        """Whether what fills a slot is only what is usual, and gives way to whatever is seen."""
        return self.slot(slot).status == "default" and not self.is_fixed(slot)


@dataclass(kw_only=True, eq=False, repr=False)
class ShownAction(ShownFrame):
    """
    An action or event of an answer, done to certain things.  So ``requires``, ``causes`` and ``enables`` do not ask here what could be
    the same thing, but what is.
    """

    def requires(self, state: str | KnownState, value: Value = True, of: Named | ShownFrame | None = None) -> bool:
        return any(claim.says(state, value) and self._is_about(claim, of) for claim in self._claims("demands", state))

    def causes(self, state: str | KnownState, value: Value = True, of: Named | ShownFrame | None = None) -> bool:
        return any(claim.says(state, value) and self._is_about(claim, of) for claim in self._claims("results", state))

    def enables(self, frame: Named | ShownFrame) -> bool:
        """Whether it brings about what another action of the answer requires, of the very same thing."""
        if not isinstance(frame, ShownAction):
            return self.known.enables(frame)
        return any(
            result.fulfils(demand) and self._is_same(result, frame, demand)
            for result in self._claims("results")
            for demand in frame._claims("demands")
        )

    def _claims(self, which: str, state: str | KnownState | None = None) -> list[KnownClaim]:
        if isinstance(state, str):
            self.among.catalogue.check_slot(state.rpartition(".")[2])
        return getattr(self.known, which) if self.known else []

    def _at(self, term: SlotOf) -> ShownFrame | NotKnown:
        """What plays a role, or where that is."""
        if term.role == "robot":
            player = next((frame for frame in self.among._frames.values() if frame.node.role == "robot"), None)
        else:
            player = self.among.find(next((slot.frame for slot in self.node.slots if slot.name == term.role), None))
        if player is None:
            return NOT_KNOWN
        return getattr(player, term.slot) if term.slot else player

    def _is_about(self, claim: KnownClaim, thing: Named | ShownFrame | None) -> bool:
        if thing is None:
            return True
        player = self._at(SlotOf(claim.about.role)) if claim.about else NOT_KNOWN
        if not player:
            return False
        if isinstance(thing, ShownFrame):
            return player is thing
        is_kind = isinstance(thing, (str, type, KnownFrame)) or hasattr(type(thing), "known")
        return player.is_a(thing) if is_kind else player.annotation is thing

    def _is_same(self, result: KnownClaim, other: ShownAction, demand: KnownClaim) -> bool:
        """Whether two of them are about the same thing, and if they say where it is, about the same place."""
        if not (result.about and demand.about):
            return False
        mine, its = self._at(SlotOf(result.about.role)), other._at(SlotOf(demand.about.role))
        if not mine or mine is not its:
            return False
        place, wanted = result.formula.right, demand.formula.right
        if isinstance(place, SlotOf) and isinstance(wanted, SlotOf):
            return bool(there := self._at(place)) and there is other._at(wanted)
        return True

    @property
    def is_wanted(self) -> bool:
        """Whether it was asked for, and is not only shown because another one needs it."""
        return self.name in self.among.answer.goals

    @property
    def needs(self) -> list[ShownNeed]:
        """What has to be so before it."""
        return [ShownNeed(of=self, state=state) for state in self.node.expectations]

    @property
    def lacks(self) -> list[ShownNeed]:
        """What of that is not so yet."""
        return [need for need in self.needs if need.is_met == False]  # noqa: E712, since it may be not known

    @property
    def steps(self) -> list[ShownStep]:
        """What it usually consists of, in order."""
        return [ShownStep(of=self, number=n, step=step) for n, step in enumerate(self.node.steps, start=1)]

    @property
    def before(self) -> ShownMoment | NotKnown:
        """How things are when it starts, such as ``action.before.target.location``."""
        return self._moment(self.node.starts_as)

    @property
    def after(self) -> ShownMoment | NotKnown:
        """How things should be when it is over."""
        return self._moment(self.node.ends_as)

    def _moment(self, moment: Moment | None) -> ShownMoment | NotKnown:
        return ShownMoment(of=self, moment=moment) if moment else NOT_KNOWN


@dataclass(frozen=True, kw_only=True, repr=False)
class ShownMoment:
    """The frame before or after an action or event of an answer, or with a role, what that says of the one who plays it."""

    of: ShownAction
    moment: Moment
    role: str = ""

    def __getattr__(self, name: str) -> typing.Any:
        if name.startswith("_") or "moment" not in self.__dict__:
            raise AttributeError(name)
        self.of.among.catalogue.check_slot(name)
        if not self.role:
            return replace(self, role=name)
        found = next((slot for slot in self.moment.slots if slot.name == f"{self.role}.{name}"), None)
        if found is None or found.status == "unknown":
            return NOT_KNOWN
        return self.of.among.find(found.frame) or found.value

    def __repr__(self) -> str:
        return f"{self.moment.name}{f'.{self.role}' if self.role else ''}"


@dataclass(frozen=True, kw_only=True, repr=False)
class ShownNeed:
    """Something that has to be so before an action, held against what is believed."""

    of: ShownAction
    state: ExpectationState

    @property
    def words(self) -> str:
        return self.state.sentence

    @property
    def is_met(self) -> bool | NotKnown:
        return {"satisfied": True, "violated": False}.get(self.state.verdict, NOT_KNOWN)

    @property
    def is_guessed(self) -> bool:
        """Whether that rests on something that is only usual."""
        return bool(self.state.rests_on)

    @property
    def brought_about_by(self) -> ShownFrame | None:
        """The action that usually makes it so, if it is not."""
        return self.of.among.find(self.state.repair)

    def __repr__(self) -> str:
        return f"{self.words}: {self.state.verdict}"


@dataclass(frozen=True, kw_only=True, repr=False)
class ShownStep:
    """A step of an action, done to certain things."""

    of: ShownAction
    number: int
    step: StepShown

    @property
    def does(self) -> KnownFrame | None:
        """The action or movement that it is."""
        return self.of.among.catalogue.find(self.step.action)

    @property
    def things(self) -> list[ShownFrame]:
        """What takes part in it."""
        found = (self.of.among.find(role.frame) for role in self.step.roles)
        return [thing for thing in found if thing]

    @property
    def words(self) -> str:
        return self.step.words

    def __repr__(self) -> str:
        return f"{self.of} {self.number}: {self.step}"
