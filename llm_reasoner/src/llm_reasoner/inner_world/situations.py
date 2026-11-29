"""
What a run of a world is found to hold and to happen in it: situations between its
things with the time they held, events with the second they were detected at, and the
run made of them.

Things are named by the ids of the entities they are.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)


# %% times
@dataclass(frozen=True, kw_only=True)
class TimeSpan:
    """
    The seconds of a run from which until which something held.
    """

    start: float
    """
    The first second.
    """

    end: float
    """
    The last second.
    """


# %% situations
@dataclass(frozen=True, kw_only=True)
class Situation:
    """
    A relation between things of a world.
    """

    relation: RelationDefinition
    """
    The relation.
    """

    individuals: tuple[UUID, ...]
    """
    The ids of what fills its arguments, in their order.
    """


@dataclass(frozen=True, kw_only=True)
class HeldSituation:
    """
    A situation and the time it held during a run.
    """

    situation: Situation
    """
    The situation.
    """

    span: TimeSpan
    """
    When it held.
    """


# %% events
@dataclass(frozen=True, kw_only=True)
class DetectedEvent:
    """
    Something found to happen to things of a world during a run.
    """

    kind: DetectedEventKind
    """
    What happened.
    """

    individuals: tuple[UUID, ...]
    """
    The ids of what it happened to, followed by what that was placed on or inserted
    into.
    """

    second: float
    """
    The second of the run it was detected at.
    """


# %% the run
@dataclass(frozen=True, kw_only=True)
class SimulatedRun:
    """
    A run of a world as it was observed: what held in it and what happened in it.
    """

    held_situations: list[HeldSituation]
    """
    When each situation held, in the order they began.
    """

    detected_events: list[DetectedEvent]
    """
    What happened, in the order it was detected.
    """

    duration: float
    """
    How long the run lasted, in seconds.
    """
