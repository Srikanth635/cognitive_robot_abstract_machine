"""
Everything that is stored, as objects that refer to each other: a thing to the places where it is kept, an action to its
steps, conditions and the frames before and after it, and a step to the action that it is.

What can be asked is the same for every frame, be it for a thing, an action, a room or a story:

* the verbs of :class:`KnownFrame`: ``is_a``, ``has_slot``, ``is_fixed``, ``is_doubtful``, ``involves``, ``belongs_in``, ``could_go_in``, ``requires``, ``causes``, ``enables``,
  ``calls_for`` and ``precedes``.  Each takes a frame or a state, or its name;
* its slots by their names, such as ``thing.weight``, and for what happens the frames before and after it, such as
  ``action.after.target.clean``.

Both work on a variable of KRROOD's entity query language, which can stand on either side: ``thing.belongs_in(place)`` pairs all things
with their places.  In ``verbs.py`` the verbs are predicates as well.  :func:`~kr_systems.knowledge_systems.frames.asking.laying_out.lay_out` makes the objects.
"""

from __future__ import annotations

import difflib
import enum
import operator
import re
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

from kr_systems import Evidence, Statement, Trust

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES, ONLY_FOR, HasState
from kr_systems.knowledge_systems.frames.frame_classes.attached import Attachment, attached_to
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import ELSEWHERE, why_not_here
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import AllOf, Comparison, Expression, Fixed, Sign, SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import in_brief
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, spanning
from kr_systems.knowledge_systems.frames.frame_classes.values import DOES_NOT_APPLY, NOT_KNOWN, NotKnown
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.asking.filling import Asking


class NoSuchName(FrameError, LookupError):
    """
    Somebody asked for a frame or slot that does not exist, most likely with a slip in the spelling.  It is no
    ``AttributeError``, since a query passes over these without a word.
    """


class KnownWord(str):
    """
    A word from a list, such as a colour.  It is an error to compare it with a word that is not in the list, since that would find
    nothing without telling why.
    """

    def __new__(cls, word: enum.StrEnum) -> typing.Self:
        made = super().__new__(cls, word)
        made.word = word
        return made

    def __eq__(self, other: object) -> bool:
        known = tuple(type(self.word))
        if type(other) is str and other not in known:
            raise NoSuchName(f"There is no {_said(type(self.word))} {other!r}, only {', '.join(known)}.")
        return str(self) == other

    def __ne__(self, other: object) -> bool:
        """What is not known is different as well."""
        return not self == other

    def __lt__(self, other: object) -> bool:
        return self._compared(other, operator.lt)

    def __le__(self, other: object) -> bool:
        return self._compared(other, operator.le)

    def __gt__(self, other: object) -> bool:
        return self._compared(other, operator.gt)

    def __ge__(self, other: object) -> bool:
        return self._compared(other, operator.ge)

    def _compared(self, other: object, holds: typing.Callable[[typing.Any, typing.Any], bool]) -> bool:
        if not isinstance(other, str):
            return NotImplemented
        _ = self == other  # tells if there is no such word
        return holds(self.word, str(other))

    __hash__ = str.__hash__


Named = typing.Union[str, "KnownFrame", "StandsForFrame", typing.Any]
"""A frame, its name, something that has a frame, such as a thing that was seen, or whatever the catalogue recognises."""


@typing.runtime_checkable
class StandsForFrame(typing.Protocol):
    """Something of which more is known in general."""

    @property
    def known(self) -> KnownFrame | NotKnown | None:
        """What is stored of such things."""


@dataclass(kw_only=True, eq=False)
class Catalogue:
    """All frames that were laid out together, by name."""

    frames: dict[str, KnownFrame] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    slots: set[str] = field(default_factory=set)
    """The names of all slots and roles that any frame has."""
    recognise: typing.Callable[[typing.Any], str | None] | None = None
    """
    Gives the name of the frame for something of somebody else, such as an object of a world, or None if there is no frame for it.
    It raises a ``TypeError`` for what it has never heard of.
    """
    asking: Asking | None = None
    """Who looks for what is missing, while somebody has allowed that.  See ``Frames.asking``."""
    find_doubts: typing.Callable[[], dict[tuple[str, str], str]] = dict
    """Compares everything that is known, and gives what is doubtful by frame and slot.  It is only done when somebody asks."""

    is_borrowed: typing.Callable[[KnownSlot], bool] = lambda slot: False
    """Whether what is in a slot is there only since somebody guessed what family the thing is of.  It is only looked up when somebody asks."""

    find_basis: typing.Callable[[KnownSlot], tuple[str | None, tuple[Evidence, ...]]] = lambda slot: (None, ())
    """Gives the language model that said what is in a slot, or None, and what was observed of that.  It is only looked up when somebody asks."""

    def find(self, name: str | None) -> KnownFrame | None:
        """The frame of exactly that name, or None."""
        return self.frames.get(self.aliases.get(name, name)) if name else None

    def frame(self, name: str | KnownFrame) -> KnownFrame:
        """
        The frame of that name, which can also be written like "milk carton".

        :raises NoSuchName: if there is none.
        """
        if isinstance(name, KnownFrame):
            return name
        if not isinstance(name, str):
            raise TypeError(f"{name!r} is neither a frame nor the name of one.")
        for spelled in (name, class_name(name) if name else name):
            if found := self.find(spelled):
                return found
        if (
            self.asking
            and name
            and name not in APPLICABLE_STATES
            and (found := self.asking.if_unknown(class_name(name)))
        ):
            return found
        if applicable := APPLICABLE_STATES.get(name):
            state = applicable.states[0]
            raise NoSuchName(
                f'{name} is no kind of thing. Ask x.has_slot("{state}") for what the state {state!r} applies to.'
            )
        raise NoSuchName(f"There is no frame {name!r}.{_did_you_mean(name, [*self.frames, *self.aliases])}")

    def meant_by(self, named: Named | NotKnown | None) -> KnownFrame | None:
        """
        The frame that somebody asks about, or None if that is itself not known.

        :raises NoSuchName: if there is none of that name.
        """
        if hasattr(type(named), "known"):  # on the class, since a variable of a query seems to have everything
            named = named.known
        if named is None or isinstance(named, NotKnown):
            return None
        if isinstance(named, type) and issubclass(named, (Frame, HasState)):  # Vessel is the same as "Vessel"
            return self.frame(named.__name__)
        if self.recognise and not isinstance(named, (str, KnownFrame)):
            return self.find(self.recognise(named))
        return self.frame(named)

    @cached_property
    def states(self) -> list[KnownState]:
        """Everything that some frame requires or causes, each once."""
        claims = (claim for frame in self.frames.values() for claim in (*frame.demands, *frame.results))
        return list(dict.fromkeys(claim.state for claim in claims))

    @cached_property
    def order(self) -> set[tuple[str, str]]:
        """Which frame usually comes before which, by their names."""
        return {pair for frame in self.frames.values() for pair in frame.pairs_in_order()}

    @cached_property
    def doubts(self) -> dict[tuple[str, str], str]:
        """What a person should look at, by frame and slot, with the reason."""
        return self.find_doubts()

    def forget_what_follows(self) -> None:
        """After something was added, what was worked out from the frames is worked out again."""
        for name in ("states", "order", "doubts"):
            self.__dict__.pop(name, None)
        for frame in self.frames.values():
            for name in ("demands", "results", "_involved"):
                frame.__dict__.pop(name, None)

    def check_slot(self, name: str, of: KnownFrame | None = None) -> None:
        """
        :param of: the frame that somebody asks about.  While it is allowed to ask, a model may know of a slot that no frame has yet.
        :raises NoSuchName: if no frame at all has a slot or role of that name.
        """
        if name in ELSEWHERE and name not in self.slots:
            raise NoSuchName(why_not_here(name))
        if name not in self.slots and self.asking and of:
            self.asking.if_no_frame_has(name, of)
        if name not in self.slots:
            same = self.asking.other_words.get(name) if self.asking else None
            hint = f" That is {same}." if same else _did_you_mean(name, self.slots)
            raise NoSuchName(f"No frame has a slot {name!r}.{hint}")


def _did_you_mean(name: str, options: typing.Iterable[str]) -> str:
    by_lower = {option.lower(): option for option in options}
    close = difflib.get_close_matches(name.lower().replace(" ", ""), by_lower, n=3)
    return f" Did you mean {' or '.join(by_lower[each] for each in close)}?" if close else ""


# What frames consist of --------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownSlot(Statement):
    """What is typical of one slot of a frame, inherited or its own."""

    frame: KnownFrame
    name: str
    typical: Value | None
    """For what is a frame itself, such as the tool of an action, the name of that frame.  See :attr:`link`."""
    confidence: float
    unit: str | None
    others: tuple[Value, ...]
    """Further usual values, the likeliest first."""
    chances: tuple[tuple[Value, float], ...] = field(default=())
    """All usual values with how often each is so, the likeliest first."""
    least: float | None = None
    most: float | None = None
    """For a number, what is usual lies between these two."""
    is_fixed: bool = False
    """Whether it is always so, by what such things are, and no default that gives way to what is seen."""
    links: tuple[KnownFrame | None, ...] = field(default=())
    """If the usual values are frames, or words that stand for some, those, the likeliest first.  None where there is no such frame."""

    @property
    def said_by(self) -> str | None:
        """The language model that said so, of this frame or of the more general one that it is inherited from.  None if a person did."""
        return self.frame.catalogue.find_basis(self)[0]

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        """What was observed, held against what a model said."""
        return self.frame.catalogue.find_basis(self)[1]

    @property
    def is_hypothesis(self) -> bool:
        """Also so for what was taken over from a family that is itself a guess."""
        return super().is_hypothesis or self.frame.catalogue.is_borrowed(self)

    @property
    def trust(self) -> Trust:
        """Nobody wrote down what was taken over from a family that is itself a guess."""
        found = super().trust
        return Trust.GUESSED if found is Trust.WRITTEN and self.is_hypothesis else found

    @property
    def doubt(self) -> str | None:
        """Why a person should look at what was said of it, or None if nothing speaks against that."""
        return self.frame.catalogue.doubts.get((self.frame.name, self.name))

    @property
    def link(self) -> KnownFrame | None:
        """The frame that usually fills it, if it is one."""
        return self.links[0] if self.links else None

    @property
    def value(self) -> typing.Any:
        """What is typical, as a frame if it is one."""
        if self.typical is None:
            return NOT_KNOWN
        return self.link or (KnownWord(self.typical) if isinstance(self.typical, enum.StrEnum) else self.typical)

    def chance_of(self, value: Value | KnownFrame) -> float:
        """How often it holds that, as far as is known."""
        for (each, chance), link in zip(self.chances, self.links or [None] * len(self.chances), strict=True):
            if _is_same(each, value) or (link is not None and link == value):
                return chance
        return 0.0

    def __repr__(self) -> str:
        if self.is_fixed:
            return f"{self.frame}.{self.name}: always {Slot(unit=self.unit).describe(self.typical)}"
        said = Slot(
            typical=self.typical,
            confidence=self.confidence,
            unit=self.unit,
            alternatives=self.chances[1:],
            span=spanning(self.least, self.most),
        )
        return f"{self.frame}.{self.name}: {said}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownRole:
    """Something that takes part in an action or event."""

    of: KnownFrame
    name: str
    kind: KnownFrame | None
    """The most general frame that can play it."""
    usual: KnownFrame | None
    """What usually plays it, if there is such a thing."""
    confidence: float
    """How often that is so."""
    part_of: str | None = None
    """If it is a part of what plays another role, that role."""
    families: tuple[str, ...] = ()
    """The names of the families that people really use for it.  See :attr:`fits`."""
    state: str | None = None
    """Instead of those, a state that has to apply to the thing: only what is cut or whole can be cut."""

    @property
    def fits(self) -> tuple[KnownFrame, ...]:
        """
        What people really use for it, which is less than what can play it: one fries in a pan or a pot, although any vessel can hold
        something.  Empty if everything will do, or if a :attr:`state` says it.
        """
        found = (self.of.catalogue.find(name) for name in self.families)
        return tuple(family for family in found if family)

    def suits(self, thing: KnownFrame) -> bool:
        """Whether such a thing is of use for it.  Never so if everything will do."""
        if self.state:
            return self.state in thing.applicable_slots
        return any(name in thing.lineage for name in self.families)

    @property
    def is_fit_for(self) -> KnownFrame | None:
        """The most special frame that is known of whatever plays it."""
        return self.usual or self.kind

    def __repr__(self) -> str:
        usual = f", usually {self.usual} ({self.confidence:.2f})" if self.usual else ""
        return f"{self.name}: {self.kind}{usual}{f', a part of the {self.part_of}' if self.part_of else ''}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownState:
    """
    How something can be, whatever plays that role: ``held == True`` is the same state for the source of pouring and for the target
    of placing.  So what one action causes can be found again in what another one requires.
    """

    slot: str
    value: Value | NotKnown
    """Not known if it takes more than one value to say it, as in ``target.weight <= robot.payload``."""
    formula: str
    """All of it, as it is compared."""
    slots: tuple[str, ...]
    """Every slot that it mentions."""

    @classmethod
    def of(cls, condition: Expression) -> KnownState:
        match condition:
            case Comparison(left=SlotOf(slot=str(slot)), sign=Sign.IS, right=Fixed(value=value)):
                return cls(slot=slot, value=value, formula=f"{slot} == {value!r}", slots=(slot,))
        slots = tuple(dict.fromkeys(slot.slot or slot.role for slot in condition.slots))
        return cls(slot=slots[0], value=NOT_KNOWN, formula=str(condition), slots=slots)

    def mentions(self, slot: str) -> bool:
        """Whether it has anything to do with a slot, such as ``weight``."""
        return slot in self.slots

    def __eq__(self, other: object) -> bool:
        return isinstance(other, KnownState) and self.formula == other.formula

    def __hash__(self) -> int:
        return hash(self.formula)

    def __repr__(self) -> str:
        return self.formula


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownCondition:
    """Something that has to be so."""

    of: KnownFrame
    condition: Expression
    words: str
    """The same for people."""
    brought_about_by: KnownAction | None
    """The action that usually makes it true, if there is one."""
    fillers: dict[str, str] = field(default_factory=dict)
    """What takes part in that action, by its roles: a role of this frame, or a slot of one."""
    holds_for: KnownFrame | None = None
    """For a rule, what it is about."""
    given: Expression | None = None
    """For a rule, to which of these it applies."""

    def requires(self, slot: str, value: Value = True) -> bool:
        """Whether it says that a slot holds something, be it all that it says or a part of it."""
        self.of.catalogue.check_slot(_last(slot))
        return any(_says(each, slot, value) for each in _all_of(self.condition))

    def mentions(self, slot: str) -> bool:
        """Whether it has anything to do with a slot, such as ``weight``, ``target.weight`` or ``target``."""
        return any(_is_called(each, slot) or each.role == slot for each in self.condition.slots)

    def __repr__(self) -> str:
        about = f"every {self.holds_for}{f' with {self.given}' if self.given else ''}: " if self.holds_for else ""
        return f"{about}{self.condition}{f' (else {self.brought_about_by})' if self.brought_about_by else ''}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownAspect:
    """What one slot holds before or after an action or event."""

    of: KnownFrame
    role: str
    slot: str
    holds: Expression | None
    """None if it can be anything."""

    @property
    def value(self) -> typing.Any:
        """What it holds: a value, or the name of the role that is there, such as ``destination``."""
        return _value_of(self.holds)

    def __repr__(self) -> str:
        return f"{self.role}.{self.slot} is {'anything' if self.holds is None else self.holds}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownMoment:
    """
    The frame before an action or event, or the one after it.  What it says of a role can be asked for by the names of both:
    ``placing.after.robot.hand_empty``.
    """

    of: KnownHappening
    name: str
    """Such as AfterPlacing."""
    aspects: tuple[KnownAspect, ...]

    def __getattr__(self, role: str) -> KnownPart:
        if role.startswith("_") or "of" not in self.__dict__:
            raise AttributeError(role)
        self.of.catalogue.check_slot(role)
        return KnownPart(moment=self, role=role)

    def __repr__(self) -> str:
        return f"{self.name}({'; '.join(map(repr, self.aspects))})"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownPart:
    """What one role is like at such a moment, as far as the action or event has to do with it."""

    moment: KnownMoment
    role: str

    def __getattr__(self, slot: str) -> typing.Any:
        """What a slot holds then: a value, or the name of the role that is there, such as ``destination``."""
        if slot.startswith("_") or "moment" not in self.__dict__:
            raise AttributeError(slot)
        self.moment.of.catalogue.check_slot(slot)
        aspects = (each for each in self.moment.aspects if (each.role, each.slot) == (self.role, slot))
        return next((each.value for each in aspects), NOT_KNOWN)

    def __repr__(self) -> str:
        return f"{self.moment.name}.{self.role}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownChange:
    """A slot that holds something else afterwards."""

    of: KnownFrame
    role: str
    slot: str
    was: typing.Any
    """A value, the name of a role, or not known if it can have been anything."""
    becomes: typing.Any
    holds: Expression | None
    """The same as it is written, or None if it can be anything afterwards."""
    chances: tuple[tuple[KnownFrame, float], ...] = field(default=())
    """If it only may happen: how often it does, for different kinds of target.  Empty if it is certain."""
    given: Expression | None = None
    """If it only may happen, what has to be so for that."""

    @property
    def is_certain(self) -> bool:
        return not self.chances

    def chance_for(self, thing: Named) -> float:
        """How often it happens to such a thing."""
        if self.is_certain:
            return 1.0
        meant = self.of.catalogue.meant_by(thing)
        lineage = meant.lineage if meant else ()
        by_name = {frame.name: chance for frame, chance in self.chances}
        return next((by_name[name] for name in lineage if name in by_name), 0.0)

    def __repr__(self) -> str:
        return f"{self.role}.{self.slot}: {self.was} {'becomes' if self.is_certain else 'may become'} {self.becomes}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownStep:
    """One of the smaller things that an action usually consists of."""

    of: KnownAction
    number: int
    """Its place in the usual order, from 1."""
    does: KnownFrame | None
    """The action or movement that it is.  None if there are only words for it."""
    fillers: dict[str, str]
    """Who plays the roles of that: a role of the whole action, or the class of something else."""
    things: tuple[KnownFrame, ...]
    """The frames of these, as far as they are known."""
    until: Expression | None
    """What is true as soon as it has done its work."""
    repeats: bool
    words: str
    """The same for people."""

    def is_a(self, kind: Named) -> bool:
        """Whether it is such an action or movement."""
        return self.does is not None and self.does.is_a(kind)

    def involves(self, frame: Named) -> bool:
        """Whether such a thing, action or movement plays a part in it."""
        wanted = self.of.catalogue.meant_by(frame)
        return wanted is not None and any(
            each.is_a(wanted) or each.involves(wanted) for each in (self.does, *self.things) if each
        )

    def precedes(self, other: KnownStep) -> bool:
        """Whether it is an earlier step of the same action."""
        return self.of is other.of and self.number < other.number

    def __repr__(self) -> str:
        until = str(self.until) if self.until else None
        brief = in_brief(self.does.name if self.does else None, self.fillers, until, self.repeats, self.words)
        return f"{self.of} {self.number}: {brief}"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownClue:
    """Something that belongs to a situation, or that speaks against it."""

    of: KnownSituation
    name: str
    kind: KnownFrame | None
    """What it is."""
    place: KnownFrame | None
    """Where it has to be, if that matters."""
    given: Expression | None
    """How it has to be, if that matters."""
    is_expected: bool
    """False if it is usually not there."""
    confidence: float
    words: str

    def __repr__(self) -> str:
        return f"{self.words} ({self.confidence:.2f})"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownStage:
    """One of the things that happen in a story."""

    of: KnownStory
    number: int
    name: str
    is_when: KnownFrame | None
    """The situation, event, action or end state that it is."""
    confidence: float

    def precedes(self, other: KnownStage) -> bool:
        """Whether it comes earlier in the same story."""
        return self.of is other.of and self.number < other.number

    def __repr__(self) -> str:
        return f"{self.of} {self.number}: {self.is_when or self.name} ({self.confidence:.2f})"


@dataclass(frozen=True, kw_only=True, repr=False)
class KnownClaim:
    """That a frame requires or causes one thing, and of what."""

    of: KnownFrame
    state: KnownState
    formula: Expression
    """The same, with the role that it is about."""
    kind: KnownFrame | None
    """What can play that role."""
    chance_for: typing.Callable[[Named], float] | None = None
    """If it only may become so, how often it does for some thing."""

    @property
    def about(self) -> SlotOf | None:
        """The role and slot that it is about, or None if it is about more than one."""
        return self.formula.left if _is_about_one(self.formula) else None

    def says(self, state: str | KnownState, value: Value) -> bool:
        return self.state == state if isinstance(state, KnownState) else _says(self.formula, state, value)

    def can_be_of(self, thing: Named) -> bool:
        """Whether it can be about such a thing."""
        wanted = self.of.catalogue.meant_by(thing)
        if wanted is None or self.kind is None or not wanted.is_a(self.kind):
            return False
        return not _is_about_one(self.formula) or wanted.can_be(self.formula.left.slot)

    def fulfils(self, other: KnownClaim) -> bool:
        """Whether that is what another one asks for, and both can be about the same thing."""
        mine, its = self.formula, other.formula
        if not (_is_about_one(mine) and _is_about_one(its) and mine.sign == its.sign == Sign.IS):
            return self.state == other.state
        if mine.left.slot != its.left.slot or not _overlap(self.kind, other.kind):
            return False
        if isinstance(mine.right, SlotOf) and isinstance(its.right, SlotOf):
            return _overlap(self.of.kind_at(mine.right), other.of.kind_at(its.right))
        return self.state == other.state


def _overlap(one: KnownFrame | None, other: KnownFrame | None) -> bool:
    """Whether something can be both."""
    return one is None or other is None or one.is_a(other) or other.is_a(one)


# Frames ----------------------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class KnownFrame:
    """
    A frame as it is stored, and not about any one thing.

    What usually fills a slot can be asked for by the name of the slot: ``cup.weight`` is 0.3, and ``cup.location`` is the frame
    of a shelf.  A frame is equal to its name.
    """

    name: str
    sort: str
    """What it is a frame for: thing, action, event, room, situation, story, end state or movement."""
    lineage: tuple[str, ...]
    """The frame itself and the more general ones above it."""
    origin: str
    """Who wrote or described it."""
    summary: str = ""
    slots: list[KnownSlot] = field(default_factory=list)
    applicable_slots: tuple[str, ...] = ()
    """For a thing, which of the slots that only some things have make sense for it, such as open."""
    frame_class: type | None = None
    """The class of the frames for such things or actions in the frame system, such as ``Vessel``."""
    catalogue: Catalogue = field(default_factory=Catalogue)

    @property
    def __class__(self) -> type:
        """
        What is stored of a vessel passes for an instance of ``Vessel`` as well as of :class:`KnownThing`, so it is found by
        ``variable(Vessel, frames.stored)`` and ``HasType(variable=thing, types_=Vessel)``, as what is in a world of CRAM is by its class.
        """
        return self.frame_class or type(self)

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.name == other or other.islower() and self.name == class_name(other)
        return isinstance(other, KnownFrame) and (self.name, self.sort) == (other.name, other.sort)

    def __hash__(self) -> int:
        return hash(self.name)

    def __getattr__(self, name: str) -> typing.Any:
        if name.startswith("_") or "catalogue" not in self.__dict__:
            raise AttributeError(name)
        return self.usual(name).value

    @property
    def above(self) -> KnownFrame | None:
        """The more general frame that it is a special case of."""
        return next(filter(None, map(self.catalogue.find, self.lineage[1:])), None)

    @property
    def has_guessed_family(self) -> bool:
        """
        Whether nobody said what it is a sort of, so that it was put with what it looks like or is used as.  What is asked of its family
        is a guess as well then: ``entity(thing).where(thing.is_a("Fruit"), thing.has_guessed_family == False)``.
        """
        return any(each.origin == Origin.BORROWED.value for each in map(self.catalogue.find, self.lineage) if each)

    @property
    def below(self) -> list[KnownFrame]:
        """Its special cases, and those of these."""
        return [frame for frame in self.catalogue.frames.values() if frame is not self and self.name in frame.lineage]

    # What can be asked of every frame.  Whatever does not apply to a sort of frame is simply not so.

    def is_a(self, kind: Named) -> bool:
        """Whether it is that or a special case of it."""
        wanted = self.catalogue.meant_by(kind)
        return wanted is not None and wanted.name in self.lineage

    def has_slot(self, slot: str) -> bool:
        """
        Whether it has such a slot at all, whatever is in it: ``thing.has_slot("open")`` is so for what is open or closed, and not for
        a plate.  For an action or event, its roles count as well.

        :raises NoSuchName: if no frame at all has such a slot.
        """
        self.catalogue.check_slot(slot, self)
        return slot in self.applicable_slots or any(slot == each.name for each in self.slots)

    def is_fixed(self, slot: str) -> bool:
        """
        Whether what it has in a slot is always so, by what such things are: a wooden spoon is of wood, or it would be something else.
        Everything else is a default, which is only usual and gives way to what is seen.  That it :meth:`is_a` vessel is always so.

        :raises NoSuchName: if no frame at all has such a slot.
        """
        self.catalogue.check_slot(slot)
        return any(each.is_fixed for each in self.slots if each.name == slot)

    def is_doubtful(self, slot: str) -> bool:
        """
        Whether a person should look at what was said of a slot of this very frame: it is far from what similar things have, or a model
        said something so odd that it is not used.  It may be right all the same.  ``slot.doubt`` of :attr:`slots` says why.

        :raises NoSuchName: if no frame at all has such a slot.
        """
        self.catalogue.check_slot(slot)
        return (self.name, slot) in self.catalogue.doubts

    def involves(self, frame: Named, role: str | None = None) -> bool:
        """
        Whether something usually plays a part in it: what an action is done with and its steps, the parts of a thing, what a room or
        an end state has, what a situation shows, and what happens in a story.  Also if that is a part of a part.

        :param role: only in this role of the action or event itself, such as ``action.involves("Sponge", role="tool")``.
        """
        wanted = self.catalogue.meant_by(frame)
        if role is not None:
            self.catalogue.check_slot(role)
        parts = self._involved if role is None else self.usually_plays(role)
        return wanted is not None and any(each.is_a(wanted) for each in parts)

    def belongs_in(self, place: Named) -> bool:
        """Whether it is usually kept there: in or on a place, in a vessel, or for a place, in such a room."""
        return self.is_in_one_of(place=place, homes=self.homes())

    def could_go_in(self, place: Named) -> bool:
        """Whether it is usually kept there, or could be if nothing of that is there."""
        return self.is_in_one_of(place=place, homes=[*self.homes(), *self.other_homes()])

    def is_used_in(self, action: Named) -> bool:
        """Whether people usually do that with such a thing, whatever role it plays in it: a mug is used in brewing."""
        wanted = self.catalogue.meant_by(action)
        return wanted is not None and any(self.is_a(each) for each in wanted.usual_fillers())

    def could_be_used_in(self, action: Named) -> bool:
        """
        Whether it is usually used in that, or is of use for it at least: any vessel can be poured into, but one fries in a pan or a pot
        and not in a mug.  What can be done with everything, such as picking up, does not count.
        """
        wanted = self.catalogue.meant_by(action)
        return wanted is not None and (self.is_used_in(wanted) or wanted.takes(self))

    def requires(self, state: str | KnownState, value: Value = True, of: Named | None = None) -> bool:
        """
        Whether something has to be so for it, such as ``requires("clean")`` or ``requires("tool.held")``.

        :param of: only if it can be about such a thing.  The same variable here and in another condition is the same thing.
        """
        return self._is_claimed(self.demands, state, value, of)

    def causes(self, state: str | KnownState, value: Value = True, of: Named | None = None) -> bool:
        """
        Whether something becomes so by it that was not, such as ``causes("clean")`` or ``causes("target.open", False)``.  It counts
        as well if that only may happen.  How often it does is what :meth:`chance_of` says.

        :param of: only if it can be about such a thing.  The same variable here and in another condition is the same thing.
        """
        return self._is_claimed(self.results, state, value, of)

    def enables(self, frame: Named) -> bool:
        """
        Whether it brings about something that another one requires, of what can be the same thing.  Whether it is the same is
        only known where both are about something in particular, as in an answer.
        """
        wanted = self.catalogue.meant_by(frame)
        return wanted is not None and any(
            result.fulfils(demand) for result in self.results for demand in wanted.demands
        )

    def calls_for(self, frame: Named) -> bool:
        """
        Whether something else is usually done for it: what brings about what an action requires, what is done after an event, what
        makes an end state true, and which end state people want in a situation.
        """
        wanted = self.catalogue.meant_by(frame)
        return wanted is not None and any(each.is_a(wanted) for each in self.wanted_with_it())

    def precedes(self, frame: Named) -> bool:
        """
        Whether it usually comes before something else: as a step of the same action, in the same story, as the situation before,
        or because it brings about what the other one requires.
        """
        wanted = self.catalogue.meant_by(frame)
        return wanted is not None and any(
            (self.name, name) in self.catalogue.order for name in (wanted.name, *(each.name for each in wanted.below))
        )

    def chance_of(self, state: str, value: Value | KnownFrame = True, of: Named | None = None) -> float:
        """
        How often something is so, such as ``cup.chance_of("material", "plastic")``, or with ``of``, how often it becomes so for such a
        thing: ``falling.chance_of("broken", of="Glass")``.
        """
        if of is None:
            known = self.usual(state)
            return known.chance_of(value) if known else 0.0
        self.catalogue.check_slot(_last(state))
        return max((claim.chance_for(of) for claim in self.results if claim.says(state, value)), default=0.0)

    def _is_claimed(self, claims: list[KnownClaim], state: str | KnownState, value: Value, thing: Named | None) -> bool:
        if isinstance(state, str):
            self.catalogue.check_slot(_last(state))
        return any(claim.says(state, value) and (thing is None or claim.can_be_of(thing)) for claim in claims)

    # What the different sorts of frames have to say to that ------------------------------------------

    def takes_part(self) -> Iterator[KnownFrame | None]:
        """What directly plays a part in it."""
        return iter(())

    def usually_plays(self, role: str) -> list[KnownFrame]:
        """What usually plays a role of it, the likeliest first, or else the most general frame that can."""
        return []

    def usual_fillers(self) -> list[KnownFrame]:
        """What is usually used in it."""
        return []

    def takes(self, thing: KnownFrame) -> bool:
        """Whether such a thing is of use for it, as far as that is said of it."""
        return False

    def homes(self) -> list[KnownFrame]:
        return []

    def other_homes(self) -> list[KnownFrame]:
        return []

    def conditions(self) -> list[KnownCondition]:
        return []

    def all_changes(self) -> list[KnownChange]:
        return []

    def wanted_with_it(self) -> list[KnownFrame]:
        return [each.brought_about_by for each in self.conditions() if each.brought_about_by]

    def pairs_in_order(self) -> Iterator[tuple[str, str]]:
        """Which frame it says comes before which, by their names."""
        return iter(())

    def kind_at(self, term: SlotOf) -> KnownFrame | None:
        """What can be at the end of ``destination`` or ``target.location``, or None if anything can."""
        return self.catalogue.find("Surface") if term.slot == "location" else None

    @cached_property
    def demands(self) -> list[KnownClaim]:
        """All that has to be so for it, in order."""
        return [
            KnownClaim(of=self, state=KnownState.of(part), formula=part, kind=each.holds_for or self._kind_in(part))
            for each in self.conditions()
            for part in _all_of(each.condition)
        ]

    @cached_property
    def results(self) -> list[KnownClaim]:
        """All that becomes so by it, or may become so."""
        found = []
        for change in self.all_changes():
            if change.holds is not None:
                formula = Comparison(SlotOf(change.role, change.slot), Sign.IS, change.holds)
                state, kind = KnownState.of(formula), self._kind_in(formula)
                found.append(KnownClaim(of=self, state=state, formula=formula, kind=kind, chance_for=change.chance_for))
        return found

    def _kind_in(self, formula: Expression) -> KnownFrame | None:
        """What can play the role that a condition is about."""
        return self.kind_at(SlotOf(formula.left.role)) if _is_about_one(formula) else None

    @cached_property
    def _involved(self) -> set[KnownFrame]:
        """Everything that plays a part in it.  Of what is a thing, the parts are left out: a cap is no part of pouring."""
        found, open_ones = set(), [self]
        while open_ones:
            for part in filter(None, open_ones.pop().takes_part()):
                if part not in found:
                    found.add(part)
                    if not isinstance(part, (KnownThing, KnownRoom)):
                        open_ones.append(part)
        return found

    def is_in_one_of(self, *, place: Named, homes: list[KnownFrame]) -> bool:
        """Whether a place is one of these homes, or a room that such things are kept in."""
        wanted = self.catalogue.meant_by(place)
        if wanted is None:
            return False
        if isinstance(wanted, KnownRoom):
            return any(self.is_a(each) for each in wanted.places)
        return any(each.is_a(wanted) for each in homes)

    def usual(self, slot: str) -> KnownSlot | NotKnown:
        """
        All that is known of one slot: what is typical, how often that is so, in which unit, and what else is usual.

        :raises NoSuchName: if no frame at all has such a slot.
        """
        self.catalogue.check_slot(slot, self)
        found = next((each for each in self.slots if each.name == slot), None)
        if found is None and self._makes_no_sense(slot):
            return DOES_NOT_APPLY
        if self.catalogue.asking:
            found = self.catalogue.asking.if_needed(self, slot) or found
        return found or NOT_KNOWN

    def _makes_no_sense(self, slot: str) -> bool:
        """Whether it is a state that such things cannot be in, or how to do what is not done to them."""
        return self.sort == "thing" and slot in ONLY_FOR and slot not in self.applicable_slots

    @property
    def attached(self) -> tuple[Attachment, ...]:
        """What it does by itself if something is needed, unknown, new or does not fit, its own and what it inherits."""
        return tuple(attached_to(self.frame_class).values()) if self.frame_class else ()

    def can_be(self, state: str) -> bool:
        """Whether it, or something that is a special case of it, can be in a state at all."""
        return not self._makes_no_sense(state) or any(not each._makes_no_sense(state) for each in self.below)


@dataclass(kw_only=True, eq=False, repr=False)
class KnownThing(KnownFrame):
    """A thing, a place, a substance, a part of something or what something is made of."""

    purposes: tuple[str, ...] = ()
    """What it is good for, in a word, such as drinking."""
    parts: list[KnownFrame] = field(default_factory=list)
    """What it consists of, as far as that matters, such as the cap of a bottle."""
    vessels: list[KnownFrame] = field(default_factory=list)
    """For a substance, what it usually comes in, the likeliest first."""
    second_best_vessels: list[KnownFrame] = field(default_factory=list)
    """For a substance, what it can come from if its usual vessels are not there, the best first."""
    second_best_places: list[KnownFrame] = field(default_factory=list)
    """Where it can go if none of its usual places is there, the best first."""

    @property
    def places(self) -> list[KnownFrame]:
        """Where it is usually kept, the likeliest first.  For a substance, that is where its vessels are kept."""
        location = self.usual("location") if any(slot.name == "location" for slot in self.slots) else None
        own = list(location.links) if location else []
        return list(dict.fromkeys([*own, *(place for vessel in self.vessels for place in vessel.places)]))

    def takes_part(self) -> Iterator[KnownFrame | None]:
        return iter(self.parts)

    def homes(self) -> list[KnownFrame]:
        return [*self.places, *self.vessels]

    def other_homes(self) -> list[KnownFrame]:
        return [*self.second_best_places, *self.second_best_vessels]


@dataclass(kw_only=True, eq=False, repr=False)
class KnownMaterial(KnownThing):
    """What something is made of, such as the frame CeramicMaterial, which is equal to ``ceramic`` as well."""

    word: str

    def __eq__(self, other: object) -> bool:
        return other == self.word if isinstance(other, str) and other.islower() else super().__eq__(other)

    __hash__ = KnownFrame.__hash__


@dataclass(kw_only=True, eq=False, repr=False)
class KnownHappening(KnownFrame):
    """Something that leaves the world different: an action or an event."""

    roles: list[KnownRole] = field(default_factory=list)
    before: KnownMoment
    after: KnownMoment
    changes: list[KnownChange] = field(default_factory=list)
    """What is certainly different afterwards."""
    also_used: dict[str, list[KnownFrame]] = field(default_factory=dict)
    """What else usually plays a role, going by the things and not by the action itself."""

    def role(self, name: str) -> KnownRole | NotKnown:
        self.catalogue.check_slot(name)
        return next((role for role in self.roles if role.name == name), NOT_KNOWN)

    def takes_part(self) -> Iterator[KnownFrame | None]:
        return (each for role in self.roles for each in self.usually_plays(role.name))

    def usually_plays(self, role: str) -> list[KnownFrame]:
        plays = self.role(role)
        if not plays:
            return []
        known = self.usual(role) if any(slot.name == role for slot in self.slots) else NOT_KNOWN
        usual = list(known.links) or [each for each in (plays.is_fit_for,) if each]
        return [*usual, *(each for each in self.also_used.get(role, ()) if each not in usual)]

    def has_slot(self, slot: str) -> bool:
        return super().has_slot(slot) or any(slot == role.name for role in self.roles)

    def kind_at(self, term: SlotOf) -> KnownFrame | None:
        if term.slot:
            return super().kind_at(term)
        return next((role.kind for role in self.roles if role.name == term.role), None)

    def all_changes(self) -> list[KnownChange]:
        return self.changes


@dataclass(kw_only=True, eq=False, repr=False)
class KnownAction(KnownHappening):
    """Something that can be done."""

    needs: list[KnownCondition] = field(default_factory=list)
    """What has to be so before it, in the order in which people see to it."""
    steps: list[KnownStep] = field(default_factory=list)
    """What it usually consists of, in order."""
    is_general: bool = False
    """Whether it is only the general idea of several actions, which are :attr:`below`."""

    def usual_fillers(self) -> list[KnownFrame]:
        own = {role.name for role in self.roles if role.part_of is None and role.name != "robot"}
        named = [link for slot in self.slots if slot.name in own for link in slot.links if link]
        return [*named, *(each for role, those in self.also_used.items() for each in those)]

    def takes(self, thing: KnownFrame) -> bool:
        return any(role.suits(thing) for role in self.roles)

    def takes_part(self) -> Iterator[KnownFrame | None]:
        yield from super().takes_part()
        for step in self.steps:
            yield from (step.does, *step.things)

    def conditions(self) -> list[KnownCondition]:
        return self.needs

    def pairs_in_order(self) -> Iterator[tuple[str, str]]:
        yield from ((first.name, self.name) for first in self.wanted_with_it())
        yield from _in_order([step.does for step in self.steps])


@dataclass(kw_only=True, eq=False, repr=False)
class KnownMovement(KnownFrame):
    """What a step can be if it is no action by itself, such as tilting."""


@dataclass(kw_only=True, eq=False, repr=False)
class KnownEvent(KnownHappening):
    """Something that happens without anybody wanting it."""

    may_change: list[KnownChange] = field(default_factory=list)
    """What may be different afterwards as well."""
    wishes: list[KnownCondition] = field(default_factory=list)
    """What people want to be so again after it, each with the action for that."""

    def all_changes(self) -> list[KnownChange]:
        return [*self.changes, *self.may_change]

    def wanted_with_it(self) -> list[KnownFrame]:
        return [wish.brought_about_by for wish in self.wishes if wish.brought_about_by]

    def pairs_in_order(self) -> Iterator[tuple[str, str]]:
        return ((self.name, then.name) for then in self.wanted_with_it())


@dataclass(kw_only=True, eq=False, repr=False)
class KnownRoom(KnownFrame):
    """A sort of room."""

    places: list[KnownFrame] = field(default_factory=list)
    """What such a room usually has that things are put on, the surest first."""
    chances: dict[str, float] = field(default_factory=dict)
    """How often it has each of these, by name."""

    def takes_part(self) -> Iterator[KnownFrame | None]:
        return iter(self.places)


@dataclass(kw_only=True, eq=False, repr=False)
class KnownSituation(KnownFrame):
    """Something that can be going on in a room."""

    clues: list[KnownClue] = field(default_factory=list)
    followed_by: KnownSituation | None = None
    """What usually comes next."""
    wishes: list[KnownFrame] = field(default_factory=list)
    """The end states that people usually want then."""

    def takes_part(self) -> Iterator[KnownFrame | None]:
        return (each for clue in self.clues if clue.is_expected for each in (clue.kind, clue.place))

    def wanted_with_it(self) -> list[KnownFrame]:
        return self.wishes

    def pairs_in_order(self) -> Iterator[tuple[str, str]]:
        return _in_order([self, self.followed_by])


@dataclass(kw_only=True, eq=False, repr=False)
class KnownStory(KnownFrame):
    """What usually happens one after another."""

    stages: list[KnownStage] = field(default_factory=list)

    def takes_part(self) -> Iterator[KnownFrame | None]:
        return (stage.is_when for stage in self.stages)

    def pairs_in_order(self) -> Iterator[tuple[str, str]]:
        return _in_order([stage.is_when for stage in self.stages])


@dataclass(kw_only=True, eq=False, repr=False)
class KnownEndState(KnownFrame):
    """How something should be in the end, such as a tidy room or a table set for breakfast."""

    rules: list[KnownCondition] = field(default_factory=list)
    """What has to be so for everything of some kind."""
    things: list[KnownFrame] = field(default_factory=list)
    """What has to be there: for a table, what one person needs and what stands in the middle."""

    def takes_part(self) -> Iterator[KnownFrame | None]:
        yield from self.things
        yield from (rule.holds_for for rule in self.rules)

    def conditions(self) -> list[KnownCondition]:
        return self.rules


def _in_order(frames: list[KnownFrame | None]) -> Iterator[tuple[str, str]]:
    """Each with all that come after it."""
    known = [frame.name for frame in frames if frame is not None]
    return ((first, later) for n, first in enumerate(known) for later in known[n + 1 :] if first != later)


# How values and slots are compared -----------------------------------------------------------------


def _said(sort: type) -> str:
    """OpenAt is open_at."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", sort.__name__).lower()


def _is_same(one: typing.Any, other: typing.Any) -> bool:
    """Equal, but yes is not 1."""
    return isinstance(one, bool) == isinstance(other, bool) and one == other


def _value_of(holds: Expression | None) -> typing.Any:
    if holds is None:
        return NOT_KNOWN
    return holds.value if isinstance(holds, Fixed) else str(holds)


def _last(slot: str) -> str:
    return slot.rpartition(".")[2]


def _is_called(slot: SlotOf, name: str) -> bool:
    """Whether a slot of a role is meant by ``target.clean`` or just ``clean``."""
    return name in (str(slot), slot.slot)


def _all_of(condition: Expression) -> tuple[Expression, ...]:
    """What has to be so in any case for a condition to be true."""
    return (
        tuple(inner for part in condition.of for inner in _all_of(part))
        if isinstance(condition, AllOf)
        else (condition,)
    )


def _is_about_one(condition: Expression) -> bool:
    return isinstance(condition, Comparison) and isinstance(condition.left, SlotOf)


def _says(condition: Expression, slot: str, value: Value) -> bool:
    match condition:
        case Comparison(left=SlotOf() as left, sign=Sign.IS, right=held):
            return _is_called(left, slot) and _is_same(_value_of(held), value)
    return False
