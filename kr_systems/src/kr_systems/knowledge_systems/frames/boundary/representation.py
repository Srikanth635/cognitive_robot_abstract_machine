"""
What the generator gives back: its own picture of an input, as a system of frames that share their
fillers.  It is plain data, so it can be sent to any other program.

Every slot says where its value comes from.  A slot that nothing fills is a question that is still
open.  Actions are shown with what they change, so the same thing appears before and after.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.generated import in_brief
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Span, Value, ranging

PART_OF = "part_of"
"""The slot for the piece of furniture that a drawer, a door or a handle belongs to."""


@dataclass(frozen=True, kw_only=True)
class FilledSlot:
    """One slot of one frame."""

    name: str
    value: Value | None = None
    frame: str | None = None
    """The id of the frame that fills it, instead of a value."""
    status: str
    """
    observed, stated, inferred, default, given (by who asked), wanted, unknown, or open for a role of a
    possible action.
    """
    confidence: float = 1.0
    unit: str | None = None
    use: str = ""
    """
    For what is known besides, the frames that read it.  ``background`` if nothing uses it yet, and empty if that goes
    without saying.
    """
    aspect: str = ""
    """The frame within the frame that it belongs to: shape or appearance."""
    others: tuple[tuple[Value, float], ...] = ()
    """What else is usual, with confidences, as long as it is only a default."""
    span: Span | None = None
    """For a number that is only a default, the least and the most that is usual."""

    def __str__(self) -> str:
        used = {"": "", "background": ", background"}.get(self.use, f", for {self.use}")
        if self.status == "unknown":
            return f"{self.name}: ?{used}"
        shown = f"[{self.frame}]" if self.frame else self.shown
        sure = f" {self.confidence:.2f}" if self.status == "default" or self.confidence < 1 else ""
        others = "".join(f", or {value} {chance:.2f}" for value, chance in self.others)
        return f"{self.name}: {shown} ({self.status}{sure}{ranging(self.span)}{others}){used}"

    @property
    def shown(self) -> str:
        """The value in words."""
        return Slot(unit=self.unit).describe(self.value)


@dataclass(frozen=True, kw_only=True)
class ExpectationState:
    """What a frame takes for granted, held against what is believed."""

    sentence: str
    verdict: str
    """satisfied, violated or unknown.  Or open, if nobody is about to do it."""
    repair: str | None = None
    """The id of the action that usually makes it true, if it is violated and something does."""
    rests_on: tuple[str, ...] = ()
    """Slots it depends on that are only defaults so far."""


@dataclass(frozen=True, kw_only=True)
class StepRole:
    """What plays a role in a step."""

    name: str
    of: str
    """The role of the whole action that it has, or the class of something that nobody mentioned."""
    frame: str | None = None
    """The id of its frame, if it has one."""

    def __str__(self) -> str:
        return f"[{self.frame}]" if self.frame else self.of


@dataclass(frozen=True, kw_only=True)
class StepShown:
    """One of the smaller things that an action usually consists of."""

    action: str | None
    """An action or a movement.  None if there are only words for it."""
    roles: tuple[StepRole, ...]
    until: str | None
    """What is true as soon as it has done its work."""
    repeats: bool
    words: str
    """The same for people."""

    def __str__(self) -> str:
        return in_brief(
            self.action, {role.name: str(role) for role in self.roles}, self.until, self.repeats, self.words
        )


@dataclass(frozen=True, kw_only=True)
class Similar:
    """A frame to try instead, if this one turns out not to fit."""

    frame: str
    """The id of that frame."""
    if_it_is: tuple[str, ...]
    """What would speak for it, such as: without a handle.  Empty if the two can hardly be told apart."""
    basis: str
    """experience, advice or comparison."""

    @property
    def condition(self) -> str:
        return f"if {' and '.join(self.if_it_is)}" if self.if_it_is else "hard to tell from"

    def __str__(self) -> str:
        return f"{self.condition}{', rather' if self.if_it_is else ''} [{self.frame}] ({self.basis})"


@dataclass(frozen=True, kw_only=True)
class FrameLink:
    """One frame refers to another."""

    start: str
    relation: str
    """The slot of the first one that the second one fills, or else what connects them."""
    end: str

    def __str__(self) -> str:
        return f"[{self.start}] {self.relation} [{self.end}]"


@dataclass(frozen=True, kw_only=True)
class Grounded:
    """Which entity of the believed world a thing is."""

    entity: str | None
    certainty: str
    """given, the only one, chosen, open, ambiguous, doubtful, assumed, or found while looking around."""
    reason: str
    others: tuple[str, ...] = ()

    def __str__(self) -> str:
        others = f". Others: {', '.join(self.others)}" if self.others else ""
        return f"{self.entity or 'nothing'} ({self.certainty}: {self.reason}{others})"


@dataclass(frozen=True, kw_only=True)
class Moment:
    """The frame before an action or event, or the one after it, filled in."""

    name: str
    """Such as BeforePlacing."""
    lineage: tuple[str, ...]
    slots: tuple[FilledSlot, ...]
    """Called like target.held.  Both frames of an action or event have the same ones."""

    def slot(self, name: str) -> FilledSlot:
        return next(slot for slot in self.slots if slot.name == name)

    def __str__(self) -> str:
        return f"[{self.name}] {'; '.join(map(str, self.slots))}"


@dataclass(frozen=True, kw_only=True)
class UsedIn:
    """An action that such things usually play a part in.  It says what people do with them, and not what a robot should do."""

    action: str
    """The name of its frame."""
    role: str
    confidence: float | None = None
    """How usual that is for the action.  None if the action only allows such things, and nobody says that it is usual."""

    def __str__(self) -> str:
        sure = "" if self.confidence is None else f" {self.confidence:.2f}"
        return f"{self.role} of {self.action}{sure}"


@dataclass(frozen=True, kw_only=True)
class FrameNode:
    """One instance of a frame."""

    id: str
    role: str
    """
    scene, situation, story, thing, part, person, surface, robot, action, end state or event.  Or possible action, for
    one that nobody asked for and that usually brings about what another frame expects.  Or similar kind, for the frame of a kind of
    thing that something in view could be mistaken for, with nothing but what is usual.  Or side view, for the frame
    of what a thing looks like from where it was seen.
    """
    kind: str
    lineage: tuple[str, ...]
    """The frames it is a special case of, nearest first."""
    origin: str
    """Who wrote the frame: handwritten, model or borrowed."""
    is_provisional: bool = False
    """Whether the frame has yet to prove itself."""
    slots: tuple[FilledSlot, ...] = ()
    grounding: Grounded | None = None
    said_by: str = ""
    """Which model described it, if one did."""
    to_find_out: tuple[str, ...] = ()
    """For a thing, questions whose answers nobody has given, and before what they matter."""
    similar: tuple[Similar, ...] = ()
    """For a thing, the frames to try if this one does not fit.  Only in the whole network."""
    good_for: tuple[str, ...] = ()
    """For a thing, its purposes in a word, such as drinking.  Only in the whole network, as :attr:`used_in`."""
    used_in: tuple[UsedIn, ...] = ()
    """For a thing, the actions whose frames name such things, or that such things were said to be used in."""
    seen_as: tuple[str, ...] = ()
    """For a thing, the ids of the frames for the sides it was seen from.  They share their terminals with it."""
    elsewhere: tuple[str, ...] = ()
    """For a side view, what one would expect to see from the other sides, as far as that is not known."""
    steps: tuple[StepShown, ...] = ()
    """For an action, what it usually consists of, in order."""
    expectations: tuple[ExpectationState, ...] = ()
    starts_as: Moment | None = None
    """For an event or action, the frame of its own things before it."""
    ends_as: Moment | None = None
    """The frame of the same things after it."""
    changes: tuple[str, ...] = ()
    """What differs between them."""
    serves: str | None = None
    """The id of the action that it makes possible."""

    def slot(self, name: str) -> FilledSlot:
        return next(slot for slot in self.slots if slot.name == name)


@dataclass(frozen=True, kw_only=True)
class MayBe:
    """Something that an event may have changed as well."""

    thing: str
    slot: str
    suspected: bool
    likelihood: float
    """How likely the suspicion is true."""
    because: str
    """The event that may have done it."""

    def __str__(self) -> str:
        what = self.slot if self.suspected else f"no longer {self.slot}"
        return f"{self.thing} is {what}: {self.likelihood:.0%} likely after {self.because}"


@dataclass(frozen=True, kw_only=True)
class ToFind:
    """Something that belongs to a situation, and that nobody has looked for."""

    terminal: str
    sentence: str
    likelihood: float
    where: tuple[str, ...]
    """Where to look."""
    if_so: str
    """What would be going on then, with how well that would fit."""
    if_not: str

    def __str__(self) -> str:
        where = f" Look at {', '.join(self.where)}." if self.where else ""
        return (
            f"Is it so that {self.sentence}? {self.likelihood:.0%} likely.{where} "
            f"If so: {self.if_so}. If not: {self.if_not}."
        )


@dataclass(frozen=True, kw_only=True)
class RunnerUp:
    """What else might be going on."""

    kind: str
    fit: float
    why_not: str

    def __str__(self) -> str:
        return f"{self.kind} ({self.fit:.2f}): {self.why_not}"


@dataclass(frozen=True, kw_only=True)
class GoingOn:
    """The situation that was recognised, and how."""

    frame: str
    """The id of its frame."""
    fit: float
    """0 to 1: what is as expected, as a part of everything that counts for or against it."""
    because: tuple[str, ...]
    against: tuple[str, ...]
    unexplained: tuple[str, ...]
    """What is out of the ordinary and does not belong to it."""
    runners_up: tuple[RunnerUp, ...]
    tried: tuple[str, ...]
    """The frames that were held against the room, in order, until one was good enough."""
    to_find: tuple[ToFind, ...]
    before: str | None
    """What was going on when somebody last looked, if that was something else."""
    next: str | None
    """What usually comes after it."""
    usually_wanted: tuple[str, ...]
    """What people usually want done then.  Nothing of it is a goal until somebody asks for it."""
    besides: tuple[GoingOn, ...] = ()
    """What else is going on at the same time."""

    def lines(self) -> typing.Iterator[str]:
        yield f"[{self.frame}], fit {self.fit:.2f}" + (f", after {self.before}" if self.before else "")
        for title, entries in (
            ("because", self.because),
            ("although", self.against),
            ("does not explain that", self.unexplained),
            ("rather than", self.runners_up),
            ("tried", (", then ".join(self.tried),)),
            ("to find out", self.to_find),
            ("usually next", (self.next,) if self.next else ()),
            ("usually wanted then", self.usually_wanted),
        ):
            yield from (f"{title}: {entry}" for entry in entries)
        for other in self.besides:
            first, *rest = other.lines()
            yield from (f"at the same time: {first}", *(f"  {line}" for line in rest))


@dataclass(frozen=True, kw_only=True)
class StageShown:
    """One stage of a story, and where it stands."""

    name: str
    frame: str
    """What it is: the name of a situation, event, action or end state."""
    status: str
    """seen, not seen, now, asked for, or to come."""
    likelihood: float
    """How often such a story has it."""

    def __str__(self) -> str:
        sure = f" ({self.likelihood:.2f})" if self.status in ("not seen", "to come") else ""
        return f"{self.name} ({self.frame}): {self.status}{sure}"


@dataclass(frozen=True, kw_only=True)
class Unfolding:
    """The story that the present is a part of, and how far it has come."""

    frame: str
    """The id of its frame."""
    stages: tuple[StageShown, ...]
    """In their order."""
    fit: float
    """0 to 1: how much of what usually comes before the present was seen."""
    rather_than: tuple[str, ...] = ()
    """Other stories that the present is a stage of, with how well they fit, best first."""

    def lines(self) -> typing.Iterator[str]:
        others = f", rather than {' or '.join(self.rather_than)}" if self.rather_than else ""
        yield f"[{self.frame}] ({self.fit:.2f}){others}"
        yield from map(str, self.stages)


@dataclass(frozen=True, kw_only=True)
class GoalFit:
    """An end state, held against the room as it is now."""

    frame: str
    """The id of its frame."""
    fit: float
    """0 to 1: how much of it is the case already."""
    missing: tuple[str, ...]

    def __str__(self) -> str:
        missing = f", for want of this: {'; '.join(self.missing)}" if self.missing else ""
        return f"{self.frame} is {self.fit:.0%} there{missing}"


@dataclass(frozen=True, kw_only=True)
class Word:
    """A word of the input that is not the name of a frame, and which frame it was taken for."""

    said: str
    frame: str
    how: str
    """Such as: another word for it."""
    confidence: float
    having: dict[str, Value] = field(default_factory=dict)
    """What else the word says about the thing."""

    def __str__(self) -> str:
        said = "".join(f", {slot} = {value}" for slot, value in self.having.items())
        return f"{self.said} is taken for {self.frame}{said} ({self.how}, {self.confidence:.2f})"


@dataclass(frozen=True, kw_only=True)
class Candidate:
    """Something that could play an open role."""

    entity: str
    kind: str
    fit: str
    """usual, instead if it only stands in for something usual that is not there, possible, or unlikely."""
    because: tuple[str, ...] = ()
    """What speaks for it or against it."""
    rank: int = 0
    """0 for the most usual.  Those with the same rank are equally usual, whatever order they are in."""

    def __str__(self) -> str:
        because = f": {'; '.join(self.because)}" if self.because else ""
        return f"{self.entity} ({self.fit}{because})"


@dataclass(frozen=True, kw_only=True)
class RoleChoice:
    """A role that whoever asked left open, and who could play it."""

    role: str
    usual: tuple[str, ...] = ()
    """The kinds that usually play it, likeliest first."""
    confidence: float = 0.0
    """How often the first of them does."""
    chosen: str | None = None
    """The one that is most usual.  None if nothing in view fits, or if several are equally usual."""
    equally_usual: tuple[str, ...] = ()
    """Those that share the first place, if there are several.  Which of them it is to be is for others to choose."""
    is_settled: bool = False
    """Whether what is usual speaks for that one alone.  Otherwise others would do as well."""
    candidates: tuple[Candidate, ...] = ()
    """The best first.  Those that cannot play the role at all are not in here."""

    @property
    def in_words(self) -> str:
        if self.chosen and self.is_settled:
            return self.chosen
        if self.chosen:
            return f"{self.chosen} is the most usual"
        if self.equally_usual:
            return f"{' and '.join(self.equally_usual)} are equally usual"
        return f"none in view, usually {self.usual[0]}" if self.usual else "undecided"

    def __str__(self) -> str:
        candidates = f". Candidates: {', '.join(map(str, self.candidates))}" if self.candidates else ""
        return f"{self.role}: {self.in_words}{candidates}"


@dataclass(frozen=True, kw_only=True)
class Representation:
    """A system of frames for one input."""

    input: str
    text: str
    problem: str | None
    """Why it could not be understood or cannot be done, if so."""
    context: str
    frames: tuple[FrameNode, ...]
    going_on: GoingOn | None
    """What is going on in the room, as far as that can be told."""
    goals: tuple[str, ...]
    """Ids of the frames of what is wanted: actions, or end states."""
    goal_fits: tuple[GoalFit, ...]
    """For the end states among them, how far they are from the room as it is now."""
    story: Unfolding | None
    """What the present, and what is asked for, are a part of."""
    may_be: tuple[MayBe, ...]
    """What an event may have done as well."""
    questions: tuple[str, ...]
    """What could not be decided."""
    assumptions: tuple[str, ...]
    """What was not said and was filled with what is usual."""
    remarks: tuple[str, ...]
    """What is unusual, and what was accepted all the same."""
    new: tuple[str, ...]
    """Frames that were made for this input, and are kept."""
    words: tuple[Word, ...] = ()
    """What was taken for a frame of another name."""
    choices: tuple[RoleChoice, ...] = ()
    """For an action with open roles, who could play them."""

    @property
    def links(self) -> tuple[FrameLink, ...]:
        """How the frames hang together: which one fills, repairs or serves which."""
        found = []
        for node in self.frames:
            found += [(node.id, slot.name, slot.frame) for slot in node.slots if slot.frame]
            found += [(node.id, near.condition, near.frame) for near in node.similar]
            found += [(node.id, "takes", x.repair) for x in node.expectations if x.repair]
            found += [(node.id, "serves", node.serves)] if node.serves else []
        return tuple(FrameLink(start=s, relation=r, end=e) for s, r, e in dict.fromkeys(found))

    def loose_ends(self) -> list[str]:
        """What refers to a frame that is not in here, in sentences.  There should be none."""
        shown = {node.id for node in self.frames}
        named = [(link.start, link.relation, link.end) for link in self.links]
        named += [(node.id, "seen as", side) for node in self.frames for side in node.seen_as]
        named += [("the input", "asks for", goal) for goal in self.goals]
        named += [("the input", "is far from", fit.frame) for fit in self.goal_fits]
        named += [("the room", "is in", part.frame) for part in (self.going_on, self.story) if part]
        return [f"{start} {relation} {end}, which is not shown." for start, relation, end in named if end not in shown]

    def frame(self, id: str) -> FrameNode:
        return next(node for node in self.frames if node.id == id)

    def of_role(self, role: str) -> list[FrameNode]:
        return [node for node in self.frames if node.role == role]

    def to_data(self) -> dict[str, typing.Any]:
        return pack(self)

    def __str__(self) -> str:
        said = f": {self.text!r}" if self.text else ""
        lines = [f"{self.input}{said}, in {self.context}"]
        if self.problem:
            lines.append(f"  problem: {self.problem}")
        for role in dict.fromkeys(node.role for node in self.frames):
            lines += ["", "stories" if role == "story" else f"{role}s"] if role != "scene" else ["", role]
            for node in self.of_role(role):
                lines += self._shown(node)
        for title, entries in (
            ("what is going on", tuple(self.going_on.lines()) if self.going_on else ()),
            ("the story", tuple(self.story.lines()) if self.story else ()),
            ("goals", self.goals),
            ("open roles", self.choices),
            ("how far that is", self.goal_fits),
            ("may be so as well", self.may_be),
            ("questions", self.questions),
            ("words", self.words),
            ("assumptions", self.assumptions),
            ("remarks", self.remarks),
            ("new frames", self.new),
        ):
            if entries:
                lines += ["", title, *(f"  {entry}" for entry in entries)]
        return "\n".join(lines)

    def _shown(self, node: FrameNode) -> typing.Iterator[str]:
        author = f"{node.origin}: {node.said_by}" if node.said_by else node.origin
        author = f"{author}, provisional" if node.is_provisional else author
        for_what = f", for {node.serves}" if node.serves else ""
        yield f"  [{node.id}] {' < '.join(node.lineage)} ({author}){for_what}"
        if node.grounding:
            yield f"      is {node.grounding}"
        yield from (f"      {slot}" for slot in node.slots if not slot.aspect)
        for aspect in dict.fromkeys(slot.aspect for slot in node.slots if slot.aspect):
            yield f"      {aspect}: [{'; '.join(str(slot) for slot in node.slots if slot.aspect == aspect)}]"
        if node.good_for:
            yield f"      good for {', '.join(node.good_for)}"
        if usual := [str(use) for use in node.used_in if use.confidence is not None]:
            yield f"      usually used as {', '.join(usual)}"
        if possible := [str(use) for use in node.used_in if use.confidence is None]:
            yield f"      could be used as {', '.join(possible)}"
        yield from (f"      {near}" for near in node.similar)
        yield from (f"      to find out: {question}" for question in node.to_find_out)
        yield from (f"      expected {there}" for there in node.elsewhere)
        if node.steps:
            yield "      usually done like this"
            yield from (f"        {number}. {step}" for number, step in enumerate(node.steps, start=1))
        moments = (("before", node.starts_as), ("after", node.ends_as))
        for expectation in node.expectations:
            repair = f", which usually takes [{expectation.repair}]" if expectation.repair else ""
            guess = f", going by the default of {', '.join(expectation.rests_on)}" if expectation.rests_on else ""
            yield f"      expects {expectation.sentence}: {expectation.verdict}{repair}{guess}"
        yield from (f"      {title} {moment}" for title, moment in moments if moment)
        yield from (f"      then {change}" for change in node.changes)
