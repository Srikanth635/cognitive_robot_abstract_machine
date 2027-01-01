"""
Remembers what was felt of a thing, so that the next prediction starts from it.

The papers: people predict the weight from what they see and from earlier lifts, a mismatch corrects the memory of the weight, and one lift is usually
enough for that.  Friction and shape are corrected by what is felt when the fingers touch the thing.  So a measured value simply takes the place of
the one before.  When nothing was measured, a mismatch still tells on which side of the prediction the value is.

Only what belongs to the thing itself is remembered.  Where something is and how full it is changes without the hand, so these have to come from the
world each time.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import typing
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from kr_systems import Evidence, Statement
from kr_systems.learned import nobody_else_changes, write_json

from kr_systems.knowledge_systems.sensorimotor.comparing import got_out_of_hand
from kr_systems.knowledge_systems.sensorimotor.events import DELAY, OBSERVED, Belief, FlowBegins, FlowEnds, GoalStateReached, LiftOff, SensorimotorEvent, full_name_of
from kr_systems.knowledge_systems.sensorimotor.phases import Action
from kr_systems.knowledge_systems.sensorimotor.words import FLANAGAN_2006, OURS, Outcome, Property, Role, SensorimotorError, Source

KEPT = ("weight", "friction", "shape")
"""What is remembered of a thing."""

PACE = "pace of "
THERE = 0.005
"""Up to how far from the end of a movement it counts as having got there, in m.  Ours, the same as Coraplex takes for its goals."""


@dataclass(eq=False, kw_only=True)
class Remembered(Statement):
    """What is remembered of one property of one thing.  It was felt or concluded from what happened, so it is no word of a model."""

    thing: str
    """Its full name, by which it is recognised."""
    kind: str | None
    property: str
    value: float | None = None
    """In SI units, so a weight in kg."""
    more_than: float | None = None
    less_than: float | None = None
    """If it is only known on which side of a prediction it is."""
    took: float | None = None
    """Only for the pace: how long that movement was to take at full speed, in s.  A pace says little about one that is much faster or slower."""
    because: str = ""
    """Which event told it, and how."""
    source: str = FLANAGAN_2006
    """Who says that this is remembered then, one of the papers or ours."""
    is_simulation: bool = True
    """Whether nothing real was touched."""
    when: str = ""

    @property
    def evidence(self) -> list[Evidence]:
        return [Evidence(agrees=True, what=self.because, source=OBSERVED, is_simulation=self.is_simulation)]

    @classmethod
    def from_entry(cls, entry: typing.Any) -> Remembered | None:
        """
        :param entry: what a file holds of it.  Files from before called the source ``said_by``.
        :return: None if it cannot be right.
        """
        if not isinstance(entry, dict):
            return None
        entry = {("source" if name == "said_by" else name): value for name, value in entry.items()}
        needed, known = {"thing", "kind", "property"}, {each.name for each in dataclasses.fields(cls)}
        if not needed <= entry.keys() <= known or not isinstance(entry["thing"], str) or not isinstance(entry["property"], str):
            return None
        made = cls(**entry)
        return made if made.can_be_right else None

    @property
    def can_be_right(self) -> bool:
        """Whether its numbers are some that a thing can have, and there is one."""
        numbers = [each for each in (self.value, self.more_than, self.less_than, self.took) if each is not None]
        if self.property.startswith(PACE):  # an event can come right when its movement begins
            return bool(numbers) and all(each == 0 or Property.WEIGHT.can_be(each) for each in numbers)
        return self.property in KEPT and bool(numbers) and all(Property(self.property).can_be(each) for each in numbers)

    def allows(self, value: float) -> bool:
        return (self.more_than is None or value > self.more_than) and (self.less_than is None or value < self.less_than)

    def __str__(self) -> str:
        known = [f"{self.value:g}"] if self.value is not None else []
        known += [f"more than {self.more_than:g}"] if self.more_than is not None else []
        known += [f"less than {self.less_than:g}"] if self.less_than is not None else []
        return f"{self.property} of {self.thing}: {' and '.join(known)} ({self.because})"


class SensorimotorMemory:
    """:param path: a file to keep it in.  Without one it is forgotten with this object."""

    def __init__(self, path: Path | str | None = None):
        self.path = None if path is None else Path(path)
        self.unusable: list[typing.Any] = []
        """The entries of the file that cannot be right, such as a weight below zero.  They are left out, and stay in the file so that somebody can put them right."""
        self._entries: dict[tuple[str, str], Remembered] = {}
        self._read()

    @property
    def entries(self) -> list[Remembered]:
        """Everything remembered, as the domain of a variable."""
        return list(self._entries.values())

    def of(self, thing: typing.Any, property: str) -> Remembered | None:
        return self._entries.get((full_name_of(thing), property))

    def believe(self, thing: typing.Any, property: str, *, kind: str | None = None, cue: float | None = None, told: float | None = None) -> Belief:
        """
        What to take a property to be.  The paper of 2009 (p. 351) names where a prediction can come from: earlier lifts of this very thing, what was
        learned of its kind, and cues.  They are asked in this order, and the order is ours.

        :param told: what the digital twin says of this very thing.  It comes before all of them.
        """
        if told is not None:
            return Belief(property=property, value=told, source=Source.WORLD)
        own = self.of(thing, property)
        if own is not None and own.value is not None:
            return Belief(property=property, value=own.value, took=own.took, source=Source.THIS_THING)
        others = {
            Source.ITS_KIND: self._average_of(kind, property, own),
            Source.CUE: cue if own is None or cue is None or own.allows(cue) else None,
        }
        for source, value in others.items():
            if value is not None:
                took = self._average_of(kind, property, own, "took") if source is Source.ITS_KIND else None
                return Belief(property=property, value=value, took=took, source=source)
        if own is not None:
            return Belief(property=property, more_than=own.more_than, less_than=own.less_than, source=Source.THIS_THING)
        return Belief(property=property)

    def _average_of(self, kind: str | None, property: str, own: Remembered | None, of: str = "value") -> float | None:
        alike = [
            each for each in self.entries
            if kind is not None and each.kind == kind and each.property == property and getattr(each, of) is not None and (own is None or each.value is None or own.allows(each.value))
        ]  # fmt: skip
        counting = [getattr(each, of) for each in [each for each in alike if not each.is_simulation] or alike]
        return sum(counting) / len(counting) if counting else None

    def learn_from(self, action: Action) -> list[Remembered]:
        """Remembers what an action told that was compared with what happened, and gives back what is new."""
        thing = action.things.get(Role.OBJECT)
        if thing is None:
            return []
        with nobody_else_changes(self.path):
            self._read()  # somebody else may have remembered something meanwhile
            return self._learn_about(thing, action)

    def _learn_about(self, thing: typing.Any, action: Action) -> list[Remembered]:
        felt = [*self._felt(action, thing), *self._slipped(action, thing), *self._timed(action, thing)]
        known = {(each.thing, each.property) for each in felt}
        new = felt + [each for each in self._poured(action, thing) if (each.thing, each.property) not in known]
        new = [each for each in new if not (action.is_simulation and self._is_from_a_robot(each))]
        for each in new:
            each.when, each.is_simulation = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), action.is_simulation
            self._entries[each.thing, each.property] = each
        if new:
            self._write()
        return new

    def _is_from_a_robot(self, new: Remembered) -> bool:
        """Whether a real robot has told the same before, so that no simulation takes its place."""
        known = self._entries.get((new.thing, new.property))
        return known is not None and not known.is_simulation

    def _felt(self, action: Action, thing: typing.Any) -> Iterator[Remembered]:
        for event in action.events:
            measured = event.observed.usable if event.observed else {}
            for property in KEPT:
                belief = event.beliefs.get(property)
                if property not in event.tells or belief is None:
                    continue
                own = self.of(thing, property)
                known = {"thing": full_name_of(thing), "kind": action.kind, "property": property, "because": f"{event.phase}: {event.outcome}"}
                if property in measured:
                    if belief.source is not Source.THIS_THING or belief.value is None or isinstance(event, FlowEnds) or _differ(event, property):
                        yield Remembered(**known, value=measured[property], source=FLANAGAN_2006)
                elif isinstance(event, LiftOff) and belief.value is not None and self._was_tried(action, event):
                    if event.outcome in (Outcome.MISSING, Outcome.TOO_LATE):
                        yield Remembered(**known, more_than=belief.value, less_than=own and own.less_than, source=OURS)
                    elif event.outcome is Outcome.TOO_EARLY:
                        yield Remembered(**known, less_than=belief.value, more_than=own and own.more_than, source=OURS)

    @staticmethod
    def _was_tried(action: Action, event: SensorimotorEvent) -> bool:
        """
        Whether a movement that did not bring its event about tells anything of the thing: it has to have begun, with everything before it in order, and the thing
        has to have stayed in the hand.
        """
        if event.observed is not None:
            return True
        before = action.events[: action.events.index(event)]
        has_begun = event.movement is not None or not any(each.movement is not None for each in action.events)
        return has_begun and all(each.observed or isinstance(each, GoalStateReached) for each in before) and not any(got_out_of_hand(action, each) for each in action.unexpected)

    @staticmethod
    def _slipped(action: Action, thing: typing.Any) -> Iterator[Remembered]:
        belief = next((each.beliefs["friction"] for each in action.events if "friction" in each.beliefs), None)
        if belief is not None and belief.value is not None and any(got_out_of_hand(action, each) for each in action.unexpected):
            yield Remembered(thing=full_name_of(thing), kind=action.kind, property="friction", less_than=belief.value, because="it slipped", source=OURS)

    @staticmethod
    def _something_else_was_wrong(event: SensorimotorEvent) -> bool:
        """
        Whether an event came at another time because of something else than the movement, so that its time says nothing about the next one: the place
        was not where it was told to be, or a property such as the weight was not as believed.
        """
        move, correction = event.movement, event.correction
        after_the_end = move.ends is not None and event.observed.at > move.ends
        before_the_end = move.left is not None and move.left > THERE
        blamed = event.beliefs.get(correction.updates) if correction is not None else None
        return after_the_end or before_the_end or bool(event.surprises) or (blamed is not None and blamed.value is not None)

    def _timed(self, action: Action, thing: typing.Any) -> Iterator[Remembered]:
        """
        When in its movement each event came, in parts of the time that it would take at full speed.  One odd time should not count for more than all
        those before, so what is remembered goes half of the way, and none if something else was wrong.  A clearly faster or slower movement starts anew.
        """
        for event in action.events:
            move, belief = event.movement, event.beliefs.get("pace")
            if event.observed is None or move is None or not move.takes or belief is None or event.observed.at < move.begins:
                continue
            if self._something_else_was_wrong(event):
                continue
            pace = (event.observed.at - move.begins) / move.takes
            if belief.source is Source.THIS_THING and belief.value is not None and belief.was_like(move.takes):
                if abs(pace - belief.value) * move.takes < DELAY:
                    continue
                pace = (pace + belief.value) / 2
            yield Remembered(
                thing=full_name_of(thing), kind=action.kind, property=pace_of(event.phase), value=pace, took=move.takes, because=f"{event.phase}: {event.outcome}", source=OURS
            )

    def _poured(self, action: Action, thing: typing.Any) -> Iterator[Remembered]:
        """After pouring, the one weighs less than before and the other more.  How much is only known when it is lifted again."""
        if not any(isinstance(each, FlowBegins) and each.observed for each in action.events):
            return
        for of, side in ((thing, "less_than"), (action.things.get(Role.GOAL), "more_than")):
            before = None if of is None else self.of(of, "weight")
            if before is not None:
                bound = before.value if before.value is not None else getattr(before, side)
                if bound is not None:
                    yield Remembered(
                        thing=before.thing, kind=before.kind, property="weight", because="something was poured", source=OURS, **{side: bound}
                    )
                else:  # a bound on the other side does not hold any more
                    self._entries.pop((before.thing, "weight"))

    def forget(self, thing: typing.Any, property: str | None = None) -> int:
        """Drops what is remembered of a thing, and says how much that was."""
        with nobody_else_changes(self.path):
            self._read()
            drop = [key for key in self._entries if key[0] == full_name_of(thing) and property in (None, key[1])]
            for key in drop:
                del self._entries[key]
            self._write()
        return len(drop)

    def _read(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            found = [(each, Remembered.from_entry(each)) for each in json.loads(self.path.read_text(encoding="utf-8"))["remembered"]]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SensorimotorError(f"{self.path} does not hold what was remembered, or is damaged: {error!r}.") from error
        self.unusable = [each for each, remembered in found if remembered is None]
        entries = [remembered for _, remembered in found if remembered is not None]
        # a pace from before it was noted how long the movement took does not say for which movements it holds
        self._entries = {(each.thing, each.property): each for each in entries if each.took is not None or not each.property.startswith(PACE)}

    def _write(self) -> None:
        if self.path is None:
            return
        write_json(self.path, {"remembered": [*(dataclasses.asdict(each) for each in self.entries), *self.unusable]})


def pace_of(phase: str) -> str:
    """The name under which it is remembered when in a movement its event comes."""
    return f"{PACE}{phase}"


def _differ(event: SensorimotorEvent, property: str) -> bool:
    return any(each.property == property for each in event.surprises)
