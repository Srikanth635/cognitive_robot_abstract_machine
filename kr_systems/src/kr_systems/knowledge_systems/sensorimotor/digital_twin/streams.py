"""
Reads from CRAM's own model of liquids when something runs from one vessel into another, since segmind looks at solid things only.

Both vessels need a fill level, and the one that is poured into has to be told so, as in CRAM: ``vessel.receive_outflow_from(source=carton)``.  CRAM lets
nothing run while it would miss the opening, so nothing is ever spilled there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.filling import MeasuredFilling
from kr_systems.cram_interface.things import HasFillLevel
from kr_systems.cram_interface.world import Body

from kr_systems.knowledge_systems.sensorimotor import Observation

RUNS = 0.001
"""From which change of the fill level on it counts as running, in parts of the vessel per second.  CRAM's model never quite gets to zero.  Ours."""


EMPTY = 0.001
"""Up to which part of the vessel it counts as empty.  Ours."""


@dataclass(kw_only=True)
class StreamObserver:
    source: HasFillLevel
    receiver: HasFillLevel
    seen: list[Observation] = field(default_factory=list)
    _runs: bool = field(default=False, init=False)

    @staticmethod
    def can_watch(source: object, receiver: object) -> bool:
        return all(MeasuredFilling.from_thing(thing=each) is not None for each in (source, receiver))

    @property
    def contents(self) -> Body:
        """What stands for the contents of the source in CRAM."""
        return MeasuredFilling(vessel=self.source).contents

    def touch(self, one: Body, other: Body) -> bool | None:
        """Whether the contents are in one of the two vessels, or None if this is about something else."""
        if self.contents not in (one, other):
            return None
        vessel = next((each for each in (self.source, self.receiver) if each.root in (one, other)), None)
        return None if vessel is None else vessel.fill_level > EMPTY

    def look(self, at: float) -> list[Observation]:
        """What has changed since the last time."""
        runs = MeasuredFilling(vessel=self.receiver).rise > RUNS
        if runs is self._runs:
            return []
        self._runs = runs
        other = self.receiver.root if runs else self.source.root
        new = [Observation(makes_contact=runs, tracked_object=self.contents, with_object=other, at=at)]
        self.seen.extend(new)
        return new
