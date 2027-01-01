"""
How a system is reached. Each has one :class:`Expert`, which knows how that system is
asked, and nothing else does.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from kr_systems import Contract, KnowledgeSystem
from typing_extensions import TYPE_CHECKING, Any, Callable, Sequence

from kr_systems.coordinator.parts import Measured, Said, Source, Value
from kr_systems.coordinator.structure import Structure

if TYPE_CHECKING:
    from kr_systems.coordinator.failing import Cause
    from kr_systems.coordinator.judging import Ending
    from kr_systems.coordinator.step import Step


@dataclass(frozen=True, kw_only=True)
class Topic:
    """
    One sort of question that a system can answer.
    """

    name: str
    """
    What the system calls it.
    """

    words: str
    """
    What one gets to know by it.
    """

    warns: bool = False
    """
    Whether it can warn of harm. Then it is asked for every step, whether anybody thinks
    of it or not.
    """


@dataclass(frozen=True, kw_only=True)
class Wanted:
    """
    A question that has to be put to a model so that a system can learn from a step.
    """

    contract: Contract[Any, Any]
    """
    How the question is put.
    """

    about: Any
    """
    What the contract needs for it.
    """

    asked: Structure
    """
    What it asks about, as an object. The same is only asked once.
    """

    read_structures: Callable[[Any], tuple[Structure, ...]]
    """
    Makes objects of the answer, which are what is kept.
    """


@dataclass(eq=False, kw_only=True)
class Expert(ABC):
    """
    One system, as the coordinator sees it.
    """

    name: str
    """
    What the system is called.
    """

    is_for: str
    """
    What the system is for, in its own words. This is all that the coordinator knows of
    it.
    """

    topics: Sequence[Topic]
    """
    The sorts of questions that it can answer.
    """

    answers_at_once: bool = False
    """
    Whether it can be asked beforehand without a model, and then says the same as with
    one or nothing at all. That saves time, since what it says can be read earlier.
    """

    system: KnowledgeSystem | None = None
    """
    The system itself, if a model can be lent to it.
    """

    def topic_named(self, *, name: str) -> Topic:
        """
        :return: The topic with a name.
        """
        return next(each for each in self.topics if each.name == name)

    @abstractmethod
    def answer(self, *, topic: str, step: Step) -> list[Said]:
        """
        Asks the system. Whatever it raises if it knows nothing is noted, and nothing is
        made up in its place.

        :param topic: The name of the topic.
        :return: What the system says, as it says it.
        """

    def wants_to_know(self, *, step: Step) -> Wanted | None:
        """
        :return: What has to be asked of a model so that the system can learn from the
            step afterwards, if there is anything. The answer is in
            :attr:`~kr_systems.coordinator.step.Step.known_for`.
        """
        return None

    def values(self, *, step: Step) -> list[Value]:
        """
        :return: What it takes the properties of the things to be, with where it has that
            from, so that the right one is blamed if something of it is wrong.
        """
        return []

    def measured(self, *, step: Step, source: Source) -> list[Measured]:
        """
        :return: What was found out about properties while the step was carried out, if
            it is this system that notices such things.
        """
        return []

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        Keeps what the step showed about its own field, in its own store, for later ones.

        It must not take for usual what the robot did itself, nor for seen what the
        source cannot show.

        :return: What it has learned, in words.
        """
        return []

    def explain_failure(
        self, *, step: Step, source: Source, causes: Sequence[Cause]
    ) -> list[Cause]:
        """
        :param source: Who has tried it.
        :param causes: What whoever looked on has found already.
        :return: Which of the decisions may have made a try fail, by what the system
            knows; nothing if it cannot tell.
        """
        return []

    def look_back(self, *, step: Step, source: Source) -> list[Said]:
        """
        Has the system hold what it said against what happened, in its own way. Whatever
        it keeps from that, it keeps itself.

        :return: What of it turned out wrong, each with the value that it went by if that
            was the reason.
        """
        return []

    def __str__(self) -> str:
        """
        :return: The expert in words.
        """
        return self.name
