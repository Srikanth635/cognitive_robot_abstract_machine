"""
Follows an event while it happens: which scene could it be in now, and when did the world look like none of them?  Whoever sees the world is asked, so nothing of a robot is
needed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems import Evidence

from kr_systems.knowledge_systems.image_schemas.ahead import Expected, expected_after
from kr_systems.knowledge_systems.image_schemas.comparing import Looks, cannot_be_told, compare, scenes_like_now
from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.schemas import Above, ImageSchema, Link, SourcePathGoal, Support


@dataclass(frozen=True, eq=False, kw_only=True)
class Change:
    """That something was seen to hold from now on, or no longer."""

    at: float
    schema: ImageSchema
    holds: bool | None

    def __str__(self) -> str:
        return f"{self.at:6.2f}s  {self.schema} {'cannot be told' if self.holds is None else 'holds' if self.holds else 'does not hold'}"


@dataclass(frozen=True, eq=False, kw_only=True)
class Glimpse:
    """What the event looked like from one moment to the next change."""

    at: float
    scenes: list[Scene]
    """Those that it could be in.  None if the world looks like no scene that is still to come."""
    holding: list[ImageSchema]
    """What is seen to hold."""
    untold: list[ImageSchema] = field(default_factory=list)
    """What nobody could say of whether it holds."""
    likeliest: list[Scene] = field(default_factory=list)
    """Those of :attr:`scenes` that also fit best to what is seen to move.  A movement can pause, so this rules nothing out."""

    @property
    def is_surprise(self) -> bool:
        return not self.scenes

    def __str__(self) -> str:
        which = "scene " + " or ".join(str(each.number + 1) for each in self.scenes) if self.scenes else "none of the scenes"
        if 0 < len(self.likeliest) < len(self.scenes):
            which += f", by what moves {' or '.join(str(each.number + 1) for each in self.likeliest)}"
        return f"{self.at:6.2f}s  {which}: {', '.join(map(str, self.holding)) or 'nothing of it holds'}"


@dataclass(frozen=True, kw_only=True)
class Run:
    """What was seen of an event one time."""

    source: str
    seen: list[int]
    """The scenes that were shown to have come, from 1."""
    changes: list[str]
    """What began or ceased to hold, in this order, also what was seen at the start."""
    surprises: list[str]
    at_the_end: list[str]
    """What should hold at the end, and was seen to."""
    missing: list[str]
    """What should hold at the end, and was seen not to."""
    undecided: list[int] = field(default_factory=list)
    """The scenes that may have come, but nothing that could be seen shows it, from 1."""
    untold: list[str] = field(default_factory=list)
    """What should hold at the end, and nobody could see whether it does."""
    is_simulation: bool = True
    """Whether nothing real was looked at."""

    @property
    def ended_as_described(self) -> bool:
        """As far as anybody could see."""
        return not self.missing

    def __str__(self) -> str:
        scenes = f"scenes {', '.join(map(str, self.seen)) or 'none'} were seen"
        if self.undecided:
            scenes += f", and nobody could tell whether scenes {', '.join(map(str, self.undecided))} came"
        wrong = [f"it looked like no scene {each}" for each in self.surprises] + [f"at the end this was not so: {each}" for each in self.missing]
        if self.at_the_end and not self.missing:
            wrong.append(f"it ended as described{', as far as anybody could see' if self.untold else ''}: {', '.join(self.at_the_end)}")
        if self.untold:
            wrong.append(f"at the end nobody could see whether this was so: {', '.join(self.untold)}")
        return f"{self.source}: {'; '.join([scenes, 'in this order ' + ', '.join(self.changes), *wrong])}"


@dataclass(kw_only=True)
class Following:
    """
    An event only goes forward: a scene that is over does not come again, though a scene may pass too quickly to be seen::

        following = Following(event=event, looks=WorldLooks(), source="semantic digital twin")
        following.look(at=0.0)
    """

    event: Event
    looks: Looks
    source: str
    is_simulation: bool = True
    """Whether nothing real is looked at.  Whoever looks at a real robot has to say so."""
    changes: list[Change] = field(default_factory=list)
    glimpses: list[Glimpse] = field(default_factory=list)
    _held: dict[ImageSchema, bool | None] = field(default_factory=dict, init=False)
    _from: int = field(default=0, init=False)

    @property
    def now(self) -> list[Scene]:
        return self.glimpses[-1].scenes if self.glimpses else []

    @property
    def expected(self) -> list[Expected]:
        """What has to stay, begin and end next, as the domain of a variable.  After a surprise that is what the last scene that was recognised had led to expect."""
        last = next((each for each in reversed(self.glimpses) if each.scenes), None)
        return [] if last is None else expected_after(self.event, (last.likeliest or last.scenes)[-1], self._held.get)

    @property
    def surprises(self) -> list[Glimpse]:
        return [each for each in self.glimpses if each.is_surprise]

    @property
    def unseen(self) -> list[Scene]:
        """The scenes that the world never looked like."""
        possible = {id(scene) for each in self.glimpses for scene in each.scenes}
        return [each for each in self.event.scenes if id(each) not in possible]

    @property
    def seen(self) -> list[Scene]:
        """
        The scenes that were shown to have come.  At some moment it could be no other, since an event does not go back, and everything that is different in it from the
        beginning could be seen.
        """
        shown, latest = set(), len(self.event.scenes)
        for glimpse in reversed(self.glimpses):
            possible = [each for each in glimpse.scenes if each.number <= latest]
            if not possible:
                continue
            latest = possible[-1].number
            if len(possible) == 1 and not self._is_hidden(possible[0], glimpse):
                shown.add(latest)
        return [each for each in self.event.scenes if each.number in shown]

    @property
    def undecided(self) -> list[Scene]:
        """The scenes that may have come, but nothing that could be seen shows it."""
        told = {id(each) for each in (*self.seen, *self.unseen)}
        return [each for each in self.event.scenes if id(each) not in told]

    @property
    def untold(self) -> list[ImageSchema]:
        """What should hold at the end of the event, and nobody could see whether it does.  If this is not empty, that nothing is missing only holds for the rest."""
        return cannot_be_told(self.event.scenes[-1], self._held.get)

    def _is_hidden(self, scene: Scene, glimpse: Glimpse) -> bool:
        """Whether something that is different in a scene from the beginning could not be seen.  What only follows from something else does not count."""
        first = self.event.scenes[0]
        different = {id(each) for each in first.relations} ^ {id(each) for each in scene.relations}
        return any(id(each) in different and each.follows_from is None for each in glimpse.untold)

    def _is_over_for(self, schema: ImageSchema) -> bool:
        """
        Whether a thing that was lifted off something had already been above it in the last scene, and is still held.  If the hand moves on with it then, that is no longer a
        part of the event.
        """
        last = self.event.scenes[-1]
        if not isinstance(schema, Above) or self.now != [last] or not self._held.get(schema):
            return False
        came_from = any(isinstance(each, Support) and each.named == schema.named for each in self.event.scenes[0].relations)
        return came_from and any(isinstance(each, Link) and schema.named[0] in each.named and self.looks(each) for each in last.relations)

    def look(self, *, at: float) -> bool:
        """Looks once, and says whether anything is different from the last time."""
        relations = [each for each in self.event.schemas if any(each in scene.relations for scene in self.event.scenes)]
        held = {each: True if self._is_over_for(each) else self.looks(each) for each in relations}
        changed = [each for each in relations if each not in self._held or self._held[each] is not held[each]]
        moving = {each.named[0]: self.looks(each) for each in self.event.schemas if isinstance(each, SourcePathGoal)}
        if not changed:
            likeliest = _likeliest(self.now, moving)
            if likeliest == self.glimpses[-1].likeliest:
                return False
            last = self.glimpses[-1]
            self.glimpses.append(Glimpse(at=at, scenes=self.now, holding=last.holding, untold=last.untold, likeliest=likeliest))
            return True
        self.changes += [Change(at=at, schema=each, holds=held[each]) for each in changed]
        self._held = held
        scenes = [each for each in scenes_like_now(self.event, held.get) if each.number >= self._from]
        if scenes:
            self._from = scenes[0].number
        untold = [each for each in relations if held[each] is None]
        holding = [each for each in relations if held[each]]
        self.glimpses.append(Glimpse(at=at, scenes=scenes, holding=holding, untold=untold, likeliest=_likeliest(scenes, moving)))
        return True

    def finish(self, *, at: float) -> list[ImageSchema]:
        """
        To be called when the event is over.  It notes as evidence which scenes were shown to have come and which were not.

        :return: what should be so at the end and is not.  What nobody could see is in :attr:`untold`.
        """
        self.look(at=at)
        for scene in self.seen:
            scene.evidence.append(self._evidence(True, "the world was seen to come to it"))
        for scene in self.unseen:
            scene.evidence.append(self._evidence(False, "the world never looked like it"))
        return compare(self.event.scenes[-1], self._held.get, source=self.source, is_simulation=self.is_simulation)

    def _evidence(self, agrees: bool, what: str) -> Evidence:
        return Evidence(agrees=agrees, what=what, source=self.source, is_simulation=self.is_simulation)

    @property
    def summary(self) -> Run:
        """What there is to remember of it, in words, so that it can be kept and shown to a model."""
        told = [each for each in self.event.scenes[-1].relations if self._held.get(each) is not None]
        return Run(
            source=self.source,
            is_simulation=self.is_simulation,
            seen=[each.number + 1 for each in self.seen],
            undecided=[each.number + 1 for each in self.undecided],
            untold=[str(each) for each in self.untold],
            changes=[f"{each.schema} {'holds' if each.holds else 'does not hold'}" for each in self.changes if each.holds is not None],
            surprises=[f"after {each.at:.2f} s: {', '.join(map(str, each.holding)) or 'nothing of it holds'}" for each in self.surprises],
            at_the_end=[str(each) for each in told if self._held[each]],
            missing=[str(each) for each in told if not self._held[each]],
        )

    def __str__(self) -> str:
        return "\n".join([self.event.name, *map(str, self.glimpses)])


def _likeliest(scenes: list[Scene], moving: dict[str, bool | None]) -> list[Scene]:
    """The scenes whose movements differ least from what is seen to move."""

    def wrong(scene: Scene) -> int:
        movers = {each.named[0] for each in scene.movements}
        return sum(seen is not None and seen is not (name in movers) for name, seen in moving.items())

    least = min(map(wrong, scenes), default=0)
    return [each for each in scenes if wrong(each) == least]
