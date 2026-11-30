"""
Watches of how far a body leans from upright: the event told when it leans beyond a tilt
and the one told when it comes back within it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.situations import DetectedEvent
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)


# %% watching a tilt
@dataclass(kw_only=True)
class TiltWatch(ABC):
    """
    A body watched for leaning beyond a tilt, which a pair of events tells.
    """

    body: Body
    """
    The body watched.
    """

    _beyond: bool = field(default=False, init=False)
    """
    Whether the body leaned beyond :attr:`threshold` when last observed.
    """

    @property
    @abstractmethod
    def threshold(self) -> float:
        """
        The tilt, in radians from upright, the body is watched to lean beyond.
        """

    @classproperty
    @abstractmethod
    def leaning_beyond(cls) -> DetectedEventKind:
        """
        What is told when the body comes to lean beyond :attr:`threshold`.
        """

    @classproperty
    @abstractmethod
    def leaning_within(cls) -> DetectedEventKind:
        """
        What is told when the body comes back within :attr:`threshold`.
        """

    def detect_event(self, *, tilt: float, time: float) -> DetectedEvent | None:
        """
        :param tilt: How far the body leans from upright now, in radians.
        :param time: The second of the run it is.
        :return: What happened to the body since it was last observed, ``None`` when it
            stayed on the side of :attr:`threshold` it was on; a body first observed
            beyond it is told to have come to lean beyond it then.
        """
        beyond = tilt > self.threshold
        if beyond == self._beyond:
            return None
        self._beyond = beyond
        return DetectedEvent(
            kind=self.leaning_beyond if beyond else self.leaning_within,
            individuals=(self.body.id,),
            second=time,
        )


# %% standing upright
@dataclass(kw_only=True)
class UprightWatch(TiltWatch):
    """
    A body watched for tilting away from upright and standing upright again.
    """

    upright_tolerance: float = 0.1
    """
    How far, in radians, the body may lean and still stand upright.
    """

    @property
    def threshold(self) -> float:
        return self.upright_tolerance

    @classproperty
    def leaning_beyond(cls) -> DetectedEventKind:
        return DetectedEventKind.TILT_STARTED

    @classproperty
    def leaning_within(cls) -> DetectedEventKind:
        return DetectedEventKind.TILT_ENDED


# %% flowing out
@dataclass(kw_only=True)
class FlowOnsetWatch(TiltWatch):
    """
    A container watched for letting its content flow out, read off its tilt: the flow
    starts once it leans beyond its flow-onset tilt and ends once it is back within it.

    .. note:: The flow is inferred, not simulated, and the onset holds for the direction
        it was derived for, however the container leans.
    """

    flow_onset_tilt: float
    """
    The smallest tilt, in radians, at which the container no longer keeps its content.
    """

    @property
    def threshold(self) -> float:
        return self.flow_onset_tilt

    @classproperty
    def leaning_beyond(cls) -> DetectedEventKind:
        return DetectedEventKind.FLOW_STARTED

    @classproperty
    def leaning_within(cls) -> DetectedEventKind:
        return DetectedEventKind.FLOW_ENDED
