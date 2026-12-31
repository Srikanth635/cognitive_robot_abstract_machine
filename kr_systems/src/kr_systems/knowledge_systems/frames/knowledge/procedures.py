"""
Carries out what is attached to the frames (``frames/attached.py``): it finds a value that is needed, makes a frame for what is unknown,
links a new frame to those that there are, and finds out why something does not fit.

It looks in the cheapest place first: what is known already, then the library, and a language model only if the knowledge base has one and
the frame allows it.  Whatever a model says goes through the checks, is marked as its word, and never takes the place of what a person said
or what was seen.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import typing
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import ONLY_FOR
from kr_systems.knowledge_systems.frames.frame_classes.attached import Source, Trigger, attached_to
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Substance
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin
from kr_systems.knowledge_systems.frames.knowledge.evidence import agree
from kr_systems.knowledge_systems.frames.knowledge.placing import SWEEPING
from kr_systems.knowledge_systems.frames.knowledge.uses import USES, Attribute, Misfit, Use
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase


TOO_GENERAL = (*SWEEPING, "Part", "Material")
"""So general that nothing is usual for all of them."""


A_SLIP = 0.8
"""How alike two names are, from 0 to 1, if one is most likely the other with a slip in the spelling."""


def meant_instead(name: str, known: typing.Iterable[str]) -> str | None:
    """The known name that somebody most likely meant and misspelled, or None if it is a word of its own."""
    return next(iter(difflib.get_close_matches(name, [*known], n=1, cutoff=A_SLIP)), None)


@dataclass(frozen=True, kw_only=True)
class Done:
    """What came of one procedure."""

    trigger: Trigger
    about: str
    outcome: str
    source: str | None = None
    """Who had the answer.  None if nobody had."""

    def __str__(self) -> str:
        by = f" (from {self.source})" if self.source else ""
        return f"{self.trigger.value}, {self.about}: {self.outcome}{by}"


class Procedures:
    def __init__(self, knowledge: KnowledgeBase):
        """
        :param knowledge: whose describer is asked, and where what it says is kept.
        """
        self.knowledge = knowledge
        self.done: list[Done] = []

    # If needed ---------------------------------------------------------------------------------------------

    def if_needed(self, frame: str, slot: str) -> Slot | None:
        """
        What is usual for a slot, found now if nobody has said so yet.  None if it stays open, or if it is about one moment: whether
        this cup is clean has to be seen.

        :raises KeyError: if there is no such frame.
        """
        knowledge, kind = self.knowledge, self.knowledge.any_frame(frame)
        if (wanted := self.missing(frame, slot)) is None:
            known = knowledge.slots(kind).get(slot)
            return known if known and known.typical is not None else None
        about = f"{frame}.{slot}"
        with self._looking_in(kind, Trigger.IF_NEEDED) as may_look:
            default = knowledge.adviser.tell_value(frame, wanted) if may_look else None
            if default is None:
                self._note(Trigger.IF_NEEDED, about, "nobody knows")
                return None
            by = self._who()
            knowledge.learn_value(frame, wanted, default)
        found = knowledge.slots(kind).get(slot)
        if found is None or found.typical != default.value:
            claim = knowledge.claim(frame, slot)
            objection = f", since {claim.objection}" if claim and claim.objection else ""
            self._note(
                Trigger.IF_NEEDED, about, f"{wanted.describe(default.value)} was said, and is not used{objection}", by
            )
            return None
        self._note(Trigger.IF_NEEDED, about, str(found), by)
        return found

    def missing(self, frame: str, slot: str) -> Slot | None:
        """The slot without a default if there is something to look for, or None if it is known, or is nothing that is usual."""
        if frame in TOO_GENERAL or self.knowledge.claim(frame, slot):  # or somebody said something, and it did not pass
            return None
        kind = self.knowledge.any_frame(frame)
        known = self.knowledge.slots(kind).get(slot)
        if known is not None and not self.knowledge.lacks(frame, slot):
            return None
        if known is None:
            return self.knowledge.slot_like(slot, kind)
        is_to_be_seen = known.is_part or slot in ONLY_FOR or self.knowledge.is_about_a_moment(known)
        return None if is_to_be_seen else known

    def if_no_frame_has(
        self, slot: str, frame: str, seen: Value | None = None, trigger: Trigger = Trigger.IF_NEEDED
    ) -> Attribute | None:
        """
        Give the frames a slot that none of them has had so far, if somebody can tell what it is.  It is empty, so what is usual is asked
        next, as for every slot.  None if it is nothing, or only a slip in the spelling.

        :param seen: what was observed of it, if it was.
        :raises KeyError: if there is no such frame.
        """
        knowledge, kind, about = self.knowledge, self.knowledge.any_frame(frame), f"{frame}.{slot}"
        with self._looking_in(kind, trigger) as may_look:
            found = knowledge.adviser.describe_attribute(slot, frame, seen) if may_look else None
            if found is None:
                self._note(trigger, about, "nobody knows such a property")
                return None
            if found.slot:
                new = dataclasses.replace(found.slot, origin=knowledge.describer.origin)
                knowledge.learn_slot(Action if found.kind == Action.__name__ else knowledge.any_frame(found.kind), new)
            self._note(trigger, about, str(found), self._who())
        return found

    # If unknown --------------------------------------------------------------------------------------------

    def if_unknown(self, name: str) -> type[Frame] | None:
        """
        The frame for a thing or an action that somebody speaks of, made now if there is none.  None if nobody can describe it: a frame
        that only says that it is some thing would be of no use.
        """
        knowledge = self.knowledge
        if knowledge.knows_action(name):
            return knowledge.action(name)
        sort, word = Action if self._is_action(name) else Entity, name
        if sort is Entity:
            word = Wording(knowledge=knowledge).thing(name).frame  # it may only be another word, or misspelled
            if knowledge.knows(word):
                return knowledge.kind(word)
        with self._looking_in(sort, Trigger.IF_UNKNOWN) as may_look:
            made = (self._new_action(name) if sort is Action else self._new_thing(word)) if may_look else None
            if made is None:
                self._note(Trigger.IF_UNKNOWN, name, "nobody can describe it")
                return None
            self._note(Trigger.IF_UNKNOWN, name, f"a new frame, {self._family(made)}", self._who())
        if knowledge.origin(made) is Origin.MODEL:
            knowledge.trials.setdefault(made.__name__, 0)  # until it has fitted what is seen
        if issubclass(made, Entity) and knowledge.origin(made) is Origin.MODEL:
            self.if_added(made.__name__)
        return made

    def _is_action(self, name: str) -> bool:
        """What people do has a name that ends like that.  Things of that sort, such as a ceiling, are mostly in the library."""
        library = self.knowledge.describer
        return name in library.written_actions or name.endswith("ing") and name not in library.kind_names

    def _new_thing(self, name: str) -> type[Entity] | None:
        descriptions = self.knowledge.adviser.describe(name, Entity)
        for description in descriptions:
            self.knowledge.learn_kind(description)
        return self.knowledge.kind(name) if descriptions else None

    def _new_action(self, name: str) -> type[Action] | None:
        with contextlib.suppress(FrameError):
            return self.knowledge.action_or_new(name)
        return None

    @staticmethod
    def _family(kind: type[Frame]) -> str:
        return " < ".join(general.__name__ for general in kind.lineage())

    # If added ----------------------------------------------------------------------------------------------

    def if_added(self, name: str) -> tuple[Use, ...]:
        """
        Link a thing to the frames that there are already: to the place or vessel where it is kept, and to the actions that it is used
        for.  Whatever else links it follows from its values, such as its family, its material and its parts.
        """
        knowledge, kind = self.knowledge, self.knowledge.kind(name)
        with self._looking_in(kind, Trigger.IF_ADDED) as may_look:
            if may_look:
                if issubclass(kind, (Item, Substance)):
                    self.if_needed(name, "kept_in" if issubclass(kind, Substance) else "location")
                uses = None
                if (
                    USES not in knowledge.told.get(name, ())
                    and Source.MODEL in attached_to(kind)[Trigger.IF_ADDED].sources
                ):
                    self._take_in_actions()
                    uses = knowledge.adviser.tell_uses(name)
                if uses is not None:
                    knowledge.learn_uses(name, uses)
                    self._note(Trigger.IF_ADDED, name, "; ".join(map(str, uses)) or "no action uses it", self._who())
        return tuple(use for use in knowledge.learned_uses if use.thing == name)

    def _take_in_actions(self) -> None:
        """What the library has as well, since a link needs something at its other end."""
        for name in self.knowledge.describer.written_actions:
            with contextlib.suppress(FrameError):
                self.knowledge.action_or_new(name)

    def link(self, names: typing.Iterable[str]) -> list[str]:
        """Link those of these things that a model has described and that are not linked yet.  Returns the links, in words."""
        knowledge, done = self.knowledge, []
        for name in names:
            if knowledge.origin(knowledge.kind(name)) is Origin.MODEL and USES not in knowledge.told.get(name, ()):
                done += [f"{use}." for use in self.if_added(name)]
        return done

    # If it does not fit ------------------------------------------------------------------------------------

    def if_it_does_not_fit(self, name: str, seen: Mapping[str, Value]) -> Misfit | None:
        """
        What it means that something was taken for such a thing and is not like it.  Either it is something else, or the frame lacked a
        slot, or it is only an unusual one.  None if it does fit, or if nobody can tell.  The frame is not changed, except that it gets
        the slot that it lacked, without a default.

        :raises KeyError: if there is no such frame.
        """
        knowledge, kind = self.knowledge, self.knowledge.kind(name)
        slots = knowledge.slots(kind)
        odd = {slot: value for slot, value in seen.items() if slot in slots and self.is_odd(slots[slot], value)}
        odd |= {slot: seen[slot] for slot in contradicted(kind, seen)}
        with self._looking_in(kind, Trigger.IF_IT_DOES_NOT_FIT) as may_look:
            if not may_look:
                return None
            found = self._advised(name, odd, seen) if odd else self._lacking(kind, seen)
            if found is None and odd and (
                found := knowledge.adviser.explain_misfit(name, odd, {s: self._direction(name, s, v) for s, v in odd.items()})
            ):
                self._learn_from(found, odd)
            if found:
                self._note(Trigger.IF_IT_DOES_NOT_FIT, name, str(found), found.source)
            elif odd:
                self._note(Trigger.IF_IT_DOES_NOT_FIT, name, f"nobody knows why its {' and '.join(odd)} is so")
        return found

    def is_odd(self, slot: Slot, value: Value) -> bool:
        """Whether that is not what is usual for such a slot."""
        if slot.typical is None or slot.transient:
            return False
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            is_sure = slot.confidence >= self.knowledge.settings.recognising.sure_of_name
            return value not in slot.usual and (is_sure or not isinstance(value, bool))
        if slot.usual_range:
            return not slot.usual_range[0] <= value <= slot.usual_range[1]
        return not agree(slot.typical, value, self.knowledge.settings.learning.tolerance)

    def _advised(self, name: str, odd: Mapping[str, Value], seen: Mapping[str, Value]) -> Misfit | None:
        """What a frame says by itself about what to try instead."""
        for advice in self.knowledge.advice:
            if advice.kind == name and advice.slot in odd and self._can_be(advice.instead, seen):
                if advice.direction == self._direction(name, advice.slot, odd[advice.slot]):
                    source = Source.KNOWN.value
                    return Misfit(
                        kind=name, slots=(*odd,), instead=advice.instead, because=advice.because, source=source
                    )
        return None

    def _can_be(self, name: str, seen: Mapping[str, Value]) -> bool:
        return self.knowledge.knows(name) and not contradicted(self.knowledge.kind(name), seen)

    def _lacking(self, kind: type[Entity], seen: Mapping[str, Value]) -> Misfit | None:
        """If something was seen that the frame has no place for, it gets one: as other frames have it, or as somebody describes it."""
        knowledge, slots, name = self.knowledge, self.knowledge.slots(kind), kind.__name__
        for slot in (slot for slot in seen if slot not in slots):
            if new := knowledge.slot_like(slot, kind):
                knowledge.learn_slot(kind, new)
                return Misfit(kind=name, slots=(slot,), lacks=slot, new_slot=new, source=Source.KNOWN.value)
            if self.is_unheard_of(slot):
                found = self.if_no_frame_has(slot, name, seen[slot], Trigger.IF_IT_DOES_NOT_FIT)
                if found and found.slot:
                    return Misfit(kind=name, slots=(slot,), lacks=slot, new_slot=found.slot, source=self._who())
        return None

    def is_unheard_of(self, slot: str) -> bool:
        """Whether no frame of a thing or an action says anything of such a slot, and it is no misspelled one either."""
        knowledge = self.knowledge
        if slot in ONLY_FOR or not slot.isidentifier():
            return False
        return meant_instead(slot, {name for kind in (*knowledge.kinds, *knowledge.actions) for name in knowledge.slots(kind)}) is None

    def _learn_from(self, found: Misfit, odd: Mapping[str, Value]) -> None:
        """So that nobody has to be asked the next time."""
        origin = self.knowledge.describer.origin
        if found.lacks and found.lacks not in self.knowledge.slots(self.knowledge.kind(found.kind)):
            slot = found.new_slot or Slot(name=found.lacks, yes_or_no=True, is_background=True)
            self.knowledge.learn_slot(self.knowledge.kind(found.kind), dataclasses.replace(slot, origin=origin))
        if found.instead:
            slot = next(iter(odd))
            direction = self._direction(found.kind, slot, odd[slot])
            advice = Advice(
                kind=found.kind,
                slot=slot,
                direction=direction,
                instead=found.instead,
                because=found.because,
                origin=origin,
            )
            self.knowledge.learn_advice(advice)

    def _direction(self, name: str, slot: str, value: Value) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, str):
            return str(value)
        return "more" if value > self.knowledge.slots(self.knowledge.kind(name))[slot].typical else "less"

    # Where to look -----------------------------------------------------------------------------------------

    @contextlib.contextmanager
    def _looking_in(self, kind: type[Frame], trigger: Trigger) -> Iterator[bool]:
        """Only those are asked meanwhile whom the frame allows.  What it gives is whether anybody is."""
        attached = attached_to(kind).get(trigger)
        sources = attached.sources if attached else ()
        usual = self.knowledge.describer
        asked = usual if Source.MODEL in sources else usual.by_heart() if Source.LIBRARY in sources else None
        self.knowledge.describer = asked or usual
        try:
            yield asked is not None or trigger is Trigger.IF_IT_DOES_NOT_FIT and bool(sources)
        finally:
            self.knowledge.describer = usual

    def _who(self) -> str:
        return self.knowledge.describer.name

    def _note(self, trigger: Trigger, about: str, outcome: str, source: str | None = None) -> None:
        self.done.append(Done(trigger=trigger, about=about, outcome=outcome, source=source))
