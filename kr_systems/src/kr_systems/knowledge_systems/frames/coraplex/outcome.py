"""
What an action should lead to, and whether it did.  The frame after an action is held against the digital twin.  This only
reads and says what it finds: nothing is changed, stopped or repeated, and nothing is proposed.  That is up to Coraplex.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping
from dataclasses import dataclass

from kr_systems import Evidence, Statement
from kr_systems.knowledge_systems.frames import Beliefs, Look, Sighting, Value
from kr_systems.knowledge_systems.frames.digital_twin import WorldReader
from kr_systems.world.world_agent import PositionOf

ROBOT = "robot"


@dataclass(frozen=True, kw_only=True)
class Expected:
    """One slot of the frame after an action."""

    slot: str
    """Called like target.location."""
    entity: str | None
    """Whose slot it is, under the name that the frames use.  None for the robot."""
    value: Value | None = None
    places: tuple[str, ...] = ()
    """For a location, where it may be.  These are several if the place was left open and more than one is usual."""
    first_choice: tuple[str, ...] = ()
    """Those of the places that are the most usual, if some are more usual than others."""
    said_by: str | None = None
    """The language model that described the action, or None if a person did."""

    @property
    def role(self) -> str:
        return self.slot.partition(".")[0]

    @property
    def name(self) -> str:
        return self.slot.partition(".")[2]

    def __str__(self) -> str:
        return " or ".join(self.places) if self.places else str(self.value).lower()


class Verdict(enum.Enum):
    AS_EXPECTED = "as expected"
    NOT_FIRST_CHOICE = "not the first choice"
    """It is in a place that is usual as well, but less so than another one that was there."""
    DIFFERENT = "different"
    NOT_VISIBLE = "not visible"
    """The digital twin does not say."""
    NOT_CHECKED = "not checked"
    """The frames left open which thing it is, and nobody said which one was chosen."""


@dataclass(frozen=True, kw_only=True)
class Finding(Statement):
    """What the frame said that one slot would be, which is a hypothesis whoever wrote the frame, and what the digital twin says to that."""

    expected: Expected
    verdict: Verdict
    found: str
    source: str = "the digital twin"
    """Who or what looked."""

    @property
    def said_by(self) -> str | None:
        return self.expected.said_by

    @property
    def is_hypothesis(self) -> bool:
        return True

    @property
    def evidence(self) -> tuple[Evidence, ...]:
        if self.verdict in (Verdict.NOT_VISIBLE, Verdict.NOT_CHECKED):
            return ()
        agrees = self.verdict is not Verdict.DIFFERENT
        return (Evidence(agrees=agrees, what=f"{self.expected.slot} is {self.found}", source=self.source),)

    def __str__(self) -> str:
        if self.verdict is Verdict.NOT_CHECKED:
            return f"{self.expected.slot} should be {self.expected}, but was not checked: {self.found}"
        who = self.expected.entity or ROBOT
        said = f"{self.expected.slot} ({who}) should be {self.expected}"
        if self.verdict is Verdict.NOT_FIRST_CHOICE:
            return f"{said}, and is {self.found}, which is not the first choice: that is {' or '.join(self.expected.first_choice)}"
        return f"{said}, {'and is' if self.verdict is Verdict.AS_EXPECTED else 'but is'} {self.found}"


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What became of an action."""

    action: str
    """The name of its frame."""
    findings: tuple[Finding, ...]

    @property
    def differences(self) -> tuple[Finding, ...]:
        return self._of(Verdict.DIFFERENT)

    @property
    def is_as_expected(self) -> bool:
        """Whether nothing differs.  What cannot be seen or was not checked does not count against it, and neither does a second choice."""
        return not self.differences

    @property
    def is_first_choice(self) -> bool:
        """Whether nothing ended up in a place that is only the second choice."""
        return not self._of(Verdict.NOT_FIRST_CHOICE)

    @property
    def not_checked(self) -> tuple[Finding, ...]:
        return self._of(Verdict.NOT_CHECKED)

    def _of(self, verdict: Verdict) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.verdict is verdict)

    def __str__(self) -> str:
        how = "went as expected" if self.is_as_expected else "did not go as expected"
        if self.is_as_expected and not self.is_first_choice:
            how += ", but not in the place of first choice"
        if self.not_checked:
            how += ", as far as it was checked"
        return "\n".join([f"{self.action} {how}", *(f"  {finding}" for finding in self.findings)])


@dataclass(kw_only=True)
class OutcomeReader:
    """Looks up in the digital twin what the frame after an action speaks of."""

    reader: WorldReader

    def compare(self, action: str, leads_to: tuple[Expected, ...], chosen: Mapping[str, str] | None = None) -> Outcome:
        """
        :param chosen: for roles that the frames left open, the name of what was chosen.
        """
        beliefs = self.reader.beliefs(looking_at=list(self.reader.usable_surfaces()))
        said = [
            dataclasses.replace(expected, entity=chosen[expected.role]) if expected.role in (chosen or {}) else expected
            for expected in leads_to
        ]
        return Outcome(action=action, findings=tuple(self._finding(expected, beliefs) for expected in said))

    def _finding(self, expected: Expected, beliefs: Beliefs) -> Finding:
        if expected.entity is None and expected.role != ROBOT:
            found = f"nobody said what was chosen as {expected.role}"
            return Finding(expected=expected, verdict=Verdict.NOT_CHECKED, found=found)
        if expected.name == "location":
            is_there, found = self._location(expected, beliefs)
            verdict = Verdict.AS_EXPECTED if is_there else Verdict.DIFFERENT
            if is_there and expected.first_choice:
                best = dataclasses.replace(expected, places=expected.first_choice)
                verdict = Verdict.AS_EXPECTED if self._location(best, beliefs)[0] else Verdict.NOT_FIRST_CHOICE
            return Finding(expected=expected, verdict=verdict, found=found)
        value = _value(expected, beliefs)
        if value is None:
            return Finding(expected=expected, verdict=Verdict.NOT_VISIBLE, found="not said in the digital twin")
        verdict = Verdict.AS_EXPECTED if value == expected.value else Verdict.DIFFERENT
        return Finding(expected=expected, verdict=verdict, found=str(value).lower())

    def _location(self, expected: Expected, beliefs: Beliefs) -> tuple[bool, str]:
        if expected.entity is None:
            near = next((place for place in expected.places if self._robot_is_at(place)), None)
            return near is not None, near or beliefs.robot_at or "at no surface"
        if beliefs.held and beliefs.held.name == expected.entity:
            return False, "in the hand"
        at = place_of(expected.entity, beliefs)
        if at is None:
            return False, self._in_mid_air(expected.entity)
        return any(_is_part_of(at, place, beliefs) for place in expected.places), at

    def _robot_is_at(self, place: str) -> bool:
        """A robot between two surfaces is at both."""
        robot, surface = self.reader.robot, self.reader.find(place)
        if robot is None or surface is None:
            return False
        return self.reader.distance_to(self.reader.ask(PositionOf(thing=robot)), surface.root) <= self.reader.reach

    def _in_mid_air(self, entity: str) -> str:
        thing = self.reader.find(entity)
        if thing is None:
            return "not there"
        under = self.reader.surface_under(self.reader.ask(PositionOf(thing=thing)))
        return f"on nothing, somewhere above {under}" if under else "on nothing"


def place_of(entity: str, beliefs: Beliefs) -> str | None:
    """The surface that a thing is on."""
    return next((name for name, look in beliefs.views.items() if any(t.name == entity for t in look.things)), None)


def carried_out(beliefs: Beliefs, leads_to: tuple[Expected, ...]) -> Beliefs:
    """The world as it should be once an action is done, so that the next one can build on it."""
    for expected in leads_to:
        if expected.entity is None:
            if expected.name == "location" and len(expected.places) == 1:
                beliefs = dataclasses.replace(beliefs, robot_at=expected.places[0])
            continue
        thing = _sighting(expected.entity, beliefs)
        if thing is None:
            continue
        if expected.name == "held" and expected.value is True:
            beliefs = dataclasses.replace(_without(thing, beliefs), held=thing)
        elif expected.name == "location" and expected.places:
            bare = _without(thing, beliefs)
            if len(expected.places) > 1:  # it is out of the hand, and nobody has chosen where to
                beliefs = bare
                continue
            (place,) = expected.places
            look = bare.views.get(place, Look())
            seen = dataclasses.replace(look, things=[*look.things, thing])
            beliefs = dataclasses.replace(bare, views=bare.views | {place: seen})
        elif expected.name not in ("held", "present") and expected.value is not None:
            changed = dataclasses.replace(thing, state=thing.state | {expected.name: expected.value})
            beliefs = _with(changed, beliefs)
    return beliefs


def _value(expected: Expected, beliefs: Beliefs) -> Value | None:
    """What a slot holds now, or None if nothing says so."""
    held = beliefs.held.name if beliefs.held else None
    if expected.entity is None:
        return held is None if expected.name == "hand_empty" else None
    if expected.name == "held":
        return held == expected.entity
    if expected.name == "present":
        return _sighting(expected.entity, beliefs) is not None
    if look := beliefs.views.get(expected.entity):
        return look.surface_state.get(expected.name)
    thing = _sighting(expected.entity, beliefs)
    return thing.state.get(expected.name) if thing else None


def _sighting(entity: str, beliefs: Beliefs) -> Sighting | None:
    seen = [thing for look in beliefs.views.values() for thing in look.things]
    return next((thing for thing in [beliefs.held, *seen] if thing and thing.name == entity), None)


def _without(thing: Sighting, beliefs: Beliefs) -> Beliefs:
    views = {
        name: dataclasses.replace(look, things=[other for other in look.things if other.name != thing.name])
        for name, look in beliefs.views.items()
    }
    held = None if beliefs.held and beliefs.held.name == thing.name else beliefs.held
    return dataclasses.replace(beliefs, views=views, held=held)


def _with(changed: Sighting, beliefs: Beliefs) -> Beliefs:
    """The same with another state of one thing."""
    views = {
        name: dataclasses.replace(look, things=[changed if t.name == changed.name else t for t in look.things])
        for name, look in beliefs.views.items()
    }
    held = changed if beliefs.held and beliefs.held.name == changed.name else beliefs.held
    return dataclasses.replace(beliefs, views=views, held=held)


def _is_part_of(surface: str, whole: str, beliefs: Beliefs) -> bool:
    """Whether it is that surface, or a shelf or drawer in it."""
    seen: set[str] = set()
    while surface != whole and surface in beliefs.inside and surface not in seen:
        seen.add(surface)
        surface = beliefs.inside[surface]
    return surface == whole
