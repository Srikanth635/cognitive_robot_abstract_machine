"""
What can be asked of trials in a query, in the same form as CRAM's own predicates::

    trial = variable(PutDownTrial, domain=inner_world.trials)
    entity(trial).where(
        trial.placed == "milk",
        TippedOver(trial=trial, name="vase"),
    )

An unfinished trial, or one without the thing, gives no answer: ``== None`` finds it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from kr_systems.knowledge_core import NOT_KNOWN, NotKnown, ValueOf, YesOrNo
from krrood.patterns.classproperty import classproperty

from kr_systems.inner_world.trial import PutDownTrial, ThingInTrial


@dataclass(eq=False, kw_only=True)
class AboutThingInTrial(YesOrNo, ABC):
    """
    Something that became of one thing in a trial.
    """

    trial: PutDownTrial
    """
    The trial.
    """

    name: str
    """
    The name of the thing in the digital twin.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "trial"

    @abstractmethod
    def holds_for(self, *, thing: ThingInTrial) -> bool:
        """
        :return: Whether it is so for the thing.
        """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        found = [each for each in self.trial.things if each.name == self.name]
        if not self.trial.is_finished or not found:
            return NOT_KNOWN
        return self.holds_for(thing=found[0])


@dataclass(eq=False, kw_only=True)
class TippedOver(AboutThingInTrial):
    """
    Whether the thing lies in the end.
    """

    def holds_for(self, *, thing: ThingInTrial) -> bool:
        return thing.tipped_over


@dataclass(eq=False, kw_only=True)
class FellDown(AboutThingInTrial):
    """
    Whether the thing is no longer on what carried it.
    """

    def holds_for(self, *, thing: ThingInTrial) -> bool:
        return thing.fell_down


@dataclass(eq=False, kw_only=True)
class WasTouched(AboutThingInTrial):
    """
    Whether something ran into the thing.
    """

    def holds_for(self, *, thing: ThingInTrial) -> bool:
        return thing.was_touched


@dataclass(eq=False, kw_only=True)
class WentWell(YesOrNo):
    """
    Whether everything still stands at the end of a trial.
    """

    trial: PutDownTrial
    """
    The trial.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "trial"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        return self.trial.goes_well if self.trial.is_finished else NOT_KNOWN


@dataclass(eq=False, kw_only=True)
class MovedBy(ValueOf):
    """
    How far a thing was pushed in a trial, in metres.
    """

    trial: PutDownTrial
    """
    The trial.
    """

    name: str
    """
    The name of the thing in the digital twin.
    """

    def __call__(self) -> float:
        found = [each for each in self.trial.things if each.name == self.name]
        return found[0].moved if found and self.trial.is_finished else NOT_KNOWN
