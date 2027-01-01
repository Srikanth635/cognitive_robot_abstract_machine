"""How an action went one time, as evidence for or against the phases that it is said to have."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from kr_systems import Evidence

from kr_systems.knowledge_systems.sensorimotor.events import OBSERVED
from kr_systems.knowledge_systems.sensorimotor.phases import Action
from kr_systems.knowledge_systems.sensorimotor.words import Outcome

CAME = (Outcome.AS_PREDICTED, Outcome.TOO_EARLY, Outcome.TOO_LATE)
"""The event ended its phase.  That it came at another time is about the prediction, and not about which event ends the phase."""
DID_NOT_COME = (Outcome.MISSING, Outcome.BEFORE_ITS_TURN)


@dataclass(frozen=True, kw_only=True)
class Run:
    """What became of the events of an action one time."""

    came: dict[str, bool]
    """Whether the event that ends a phase came, by the phase.  Those of which nobody said anything are left out."""
    is_simulation: bool

    @classmethod
    def from_action(cls, action: Action) -> Run:
        came = {each.phase: each.outcome in CAME for each in action.events if each.outcome in (*CAME, *DID_NOT_COME)}
        return cls(came=came, is_simulation=action.is_simulation)

    @property
    def went_as_described(self) -> bool:
        return all(self.came.values())

    def to_json(self) -> dict[str, Any]:
        return {"came": self.came, "is_simulation": self.is_simulation}


def hold_against(action: Action, runs: list[Run]) -> None:
    """Has the events of an action know what was seen of them in earlier runs."""
    for run in _that_count(runs):
        for event in action.events:
            if event.phase in run.came:
                came = run.came[event.phase]
                what = f"{event} {'came' if came else 'did not come in its turn'} in an earlier run"
                event.earlier.append(Evidence(agrees=came, what=what, source=OBSERVED, is_simulation=run.is_simulation))


def _that_count(runs: list[Run]) -> Iterator[Run]:
    """
    A run that went wrong says little about which phases the action has.  So it counts only as long as not more runs went as described.  Runs of a real robot and
    simulated ones are weighed apart.
    """
    for is_simulation in (False, True):
        alike = [each for each in runs if each.is_simulation is is_simulation]
        good = [each for each in alike if each.went_as_described]
        yield from good if 2 * len(good) > len(alike) else alike
