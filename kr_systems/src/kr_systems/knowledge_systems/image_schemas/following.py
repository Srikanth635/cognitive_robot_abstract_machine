"""
Follows an event while it happens: which scene could it be in now, and when did the world look like none of them?  Whoever sees the world is asked, so nothing of a robot is
needed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems import Evidence

from kr_systems.knowledge_systems.image_schemas.ahead import Expected, expected_after
from kr_systems.knowledge_systems.image_schemas.comparing import Looks, compare, scenes_like_now
from kr_systems.knowledge_systems.image_schemas.events import Event, Scene
from kr_systems.knowledge_systems.image_schemas.schemas import ImageSchema, SourcePathGoal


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
    """The scenes that the world looked like, from 1."""
    changes: list[str]
    """What began or ceased to hold, in this order, also what was seen at the start."""
    surprises: list[str]
    at_the_end: list[str]
    """What should hold at the end, and was seen to."""
    missing: list[str]
    """What should hold at the end, and was seen not to."""

    def __str__(self) -> str:
        scenes = f"scenes {', '.join(map(str, self.seen)) or 'none'} were seen"
        wrong = [f"it looked like no scene {each}" for each in self.surprises] + [f"at the end this was not so: {each}" for each in self.missing]
        if self.at_the_end and not self.missing:
            wrong.append(f"it ended as described: {', '.join(self.at_the_end)}")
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
        seen = {id(scene) for each in self.glimpses for scene in each.scenes}
        return [each for each in self.event.scenes if id(each) not in seen]

    def look(self, *, at: float) -> bool:
        """Looks once, and says whether anything is different from the last time."""
        relations = [each for each in self.event.schemas if any(each in scene.relations for scene in self.event.scenes)]
        held = {each: self.looks(each) for each in relations}
        changed = [each for each in relations if each not in self._held or self._held[each] is not held[each]]
        moving = {each.named[0]: self.looks(each) for each in self.event.schemas if isinstance(each, SourcePathGoal)}
        if not changed:
            likeliest = _likeliest(self.now, moving)
            if likeliest == self.glimpses[-1].likeliest:
                return False
            self.glimpses.append(Glimpse(at=at, scenes=self.now, holding=self.glimpses[-1].holding, likeliest=likeliest))
            return True
        self.changes += [Change(at=at, schema=each, holds=held[each]) for each in changed]
        self._held = held
        scenes = [each for each in scenes_like_now(self.event, held.get) if each.number >= self._from]
        for scene in scenes:
            if scene in self.unseen:
                scene.evidence.append(Evidence(agrees=True, what=f"the world looked like it at {at:.2f} s", source=self.source))
        if scenes:
            self._from = scenes[0].number
        self.glimpses.append(Glimpse(at=at, scenes=scenes, holding=[each for each in relations if held[each]], likeliest=_likeliest(scenes, moving)))
        return True

    def finish(self, *, at: float) -> list[ImageSchema]:
        """To be called when the event is over.  It says what should be so at its end and is not, and notes that as evidence."""
        self.look(at=at)
        for scene in self.unseen:
            scene.evidence.append(Evidence(agrees=False, what="the world never looked like it", source=self.source))
        return compare(self.event.scenes[-1], self._held.get, source=self.source)

    @property
    def summary(self) -> Run:
        """What there is to remember of it, in words, so that it can be kept and shown to a model."""
        seen = {id(scene) for each in self.glimpses for scene in each.scenes}
        told = [each for each in self.event.scenes[-1].relations if self._held.get(each) is not None]
        return Run(
            source=self.source,
            seen=[each.number + 1 for each in self.event.scenes if id(each) in seen],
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
