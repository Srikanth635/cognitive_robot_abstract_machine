"""
The phases a run went through, read from what happened in it: each phase from the event
its kind begins at to the one it ends at, in the order the ontology chains the kinds of
phase of an action.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from uuid import UUID

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

from llm_reasoner.general_knowledge.profiles import ActionProfiles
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
    The phases a run went through, up to the first phase that was not found.
    """

    phases: list[ReadPhase]
    """
    The phases read, in the order of their kinds.
    """

    missing_event: MissingEvent | None
    """
    The first event not found, of the first phase not read; ``None`` when every phase
    was read.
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
        earlier than its beginning. No phase is read after the first one not found.

        :param individual: The id of what the events of the phases happen to.
        :return: The phases found and the event the reading stopped at.
        """
        phases = []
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
                return PhaseReading(
                    phases=phases,
                    missing_event=MissingEvent(
                        phase=kind, event=kind.beginning_event_kind
                    ),
                )
            ending = self._first_second(
                event=kind.ending_event_kind,
                run=run,
                individual=individual,
                earliest=beginning,
            )
            if ending is None:
                return PhaseReading(
                    phases=phases,
                    missing_event=MissingEvent(
                        phase=kind, event=kind.ending_event_kind
                    ),
                )
            phases.append(
                ReadPhase(kind=kind, span=TimeSpan(start=beginning, end=ending))
            )
            earliest = ending
        return PhaseReading(phases=phases, missing_event=None)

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


# %% the phases of an action of a profiled kind
@dataclass(frozen=True, kw_only=True)
class ProfiledPhaseReader:
    """
    Reads the phases of an action whose class an ontology profile describes, its kind of
    action being the task the profile states the class carries out.
    """

    profiles: ActionProfiles
    """
    The profiles of the actions the ontologies describe.
    """

    def read_action_phases(
        self, *, action: Action, run: SimulatedRun, bodies: list[Body]
    ) -> PhaseReading | None:
        """
        :param action: The action whose run is read.
        :param bodies: The bodies whose events the phases may be read from.
        :return: The reading of the body through the most phases, the first of them
            on a tie; ``None`` when no profile describes the action's class or no
            body is given.
        """
        action_class_name = type(action).__name__
        if action_class_name not in self.profiles.ontology_iris_by_action_class_name:
            return None
        profile = self.profiles.profile_of(action_class_name=action_class_name)
        reader = PhaseReader(action_kind=ActionKind(profile.task.iri))
        return max(
            (reader.read_phases(run=run, individual=body.id) for body in bodies),
            key=lambda reading: len(reading.phases),
            default=None,
        )
