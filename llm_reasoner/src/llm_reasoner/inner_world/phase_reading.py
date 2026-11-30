"""
The phases a run went through, read from what happened in it: each phase from the event
its kind begins at to the one it ends at, in the order the ontology chains the kinds of
phase of an action.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import UUID

from typing_extensions import Self

from llm_reasoner.inner_world.exceptions import PhasesWithoutOrder
from llm_reasoner.inner_world.situations import SimulatedRun, TimeSpan
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ActionKind,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    PhaseKind,
)


# %% the order of the phases
@dataclass(frozen=True, kw_only=True)
class PhaseChain:
    """
    Kinds of phase chained by their events: each begins at the event the one before it
    ends at.
    """

    kinds: frozenset[PhaseKind]
    """
    The kinds of phase chained.
    """

    @classmethod
    def from_action_kind(cls, *, action_kind: ActionKind) -> Self:
        """
        :return: The chain of the kinds of phase the ontology states the action kind has.
        """
        return cls(
            kinds=frozenset(
                kind for kind in PhaseKind if kind.action_kind is action_kind
            )
        )

    def ordered_kinds(self) -> list[PhaseKind]:
        """
        :return: The kinds of phase, the first one beginning at an event no other ends
            at; none when there are none.
        :raises PhasesWithoutOrder: If the kinds do not form one chain.
        """
        if not self.kinds:
            return []
        endings = {kind.ending_event_kind for kind in self.kinds}
        firsts = [
            kind for kind in self.kinds if kind.beginning_event_kind not in endings
        ]
        following = {kind.beginning_event_kind: kind for kind in self.kinds}
        if len(firsts) != 1 or len(following) != len(self.kinds):
            raise PhasesWithoutOrder(kinds=sorted(self.kinds))
        ordered = firsts
        while ordered[-1].ending_event_kind in following:
            ordered.append(following[ordered[-1].ending_event_kind])
        if len(ordered) != len(self.kinds):
            raise PhasesWithoutOrder(kinds=sorted(self.kinds))
        return ordered


# %% the reading
@dataclass(frozen=True, kw_only=True)
class ReadPhase:
    """
    A phase a run went through.
    """

    kind: PhaseKind
    """
    The kind of the phase.
    """

    span: TimeSpan
    """
    The seconds of the run from the event it began at to the one it ended at.
    """


@dataclass(frozen=True, kw_only=True)
class MissingEvent:
    """
    An event a phase begins or ends at that was not found, so the phase was not read.
    """

    phase: PhaseKind
    """
    The kind of the phase.
    """

    event: DetectedEventKind
    """
    The kind of the event not found.
    """


@dataclass(frozen=True, kw_only=True)
class PhaseReading:
    """
    The phases a run went through and the events of the others that were not found.
    """

    phases: list[ReadPhase]
    """
    The phases read, in the order of their kinds.
    """

    missing_events: list[MissingEvent]
    """
    For each phase not read, the first of its events not found.
    """


# %% the reader
@dataclass(frozen=True, kw_only=True)
class PhaseReader:
    """
    Reads the phases of an action from the events of a run.
    """

    action_kind: ActionKind
    """
    The kind of action whose phases are read.
    """

    def read_phases(self, *, run: SimulatedRun, individual: UUID) -> PhaseReading:
        """
        Each phase begins at the first of its beginning events no earlier than the end
        of the phase read before it, and ends at the first of its ending events no
        earlier than its beginning.

        :param individual: The id of what the events of the phases happen to.
        :return: The phases found and the events of the others not found.
        """
        phases, missing_events = [], []
        earliest = -math.inf
        for kind in PhaseChain.from_action_kind(
            action_kind=self.action_kind
        ).ordered_kinds():
            beginning = self._first_second(
                event=kind.beginning_event_kind,
                run=run,
                individual=individual,
                earliest=earliest,
            )
            if beginning is None:
                missing_events.append(
                    MissingEvent(phase=kind, event=kind.beginning_event_kind)
                )
                continue
            ending = self._first_second(
                event=kind.ending_event_kind,
                run=run,
                individual=individual,
                earliest=beginning,
            )
            if ending is None:
                missing_events.append(
                    MissingEvent(phase=kind, event=kind.ending_event_kind)
                )
                continue
            phases.append(
                ReadPhase(kind=kind, span=TimeSpan(start=beginning, end=ending))
            )
            earliest = ending
        return PhaseReading(phases=phases, missing_events=missing_events)

    @staticmethod
    def _first_second(
        *,
        event: DetectedEventKind,
        run: SimulatedRun,
        individual: UUID,
        earliest: float,
    ) -> float | None:
        """
        :return: The first second, no earlier than the earliest, at which an event of
            the kind happened to the individual, ``None`` when none did.
        """
        return min(
            (
                detected.second
                for detected in run.detected_events
                if detected.kind is event
                and detected.individuals[0] == individual
                and detected.second >= earliest
            ),
            default=None,
        )
