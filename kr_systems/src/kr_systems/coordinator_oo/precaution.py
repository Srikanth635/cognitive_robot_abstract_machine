"""
What is done when a system that could have warned breaks.

That it says nothing then does not mean that there is nothing to mind. Nobody knows
whether something could be damaged, so the robot goes on as carefully as it can, or
holds still, and each value says that its risk is not known.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, Sequence

from kr_systems.coordinator_oo.parts import Decision, Open, OpenNumber, OpenWay
from kr_systems.coordinator_oo.words import By

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.step import Step


@dataclass(eq=False, kw_only=True)
class Broken:
    """
    A system that could have warned of harm, or bounded something, and broke.
    """

    step: Step
    """
    The step that it was asked for.
    """

    system: str
    """
    The name of the system.
    """

    topic: str
    """
    The sort of question that it broke at.
    """

    problem: str
    """
    What went wrong in it.
    """

    concerned: Sequence[str]
    """
    The names of what it could have said something for.
    """

    def __str__(self) -> str:
        """
        :return: The same in words.
        """
        return f"{self.system} broke at '{self.topic}' ({self.problem})"


@dataclass(kw_only=True)
class TakingPrecaution:
    """
    Makes one decision as careful as can be, as far as systems broke that it concerns.
    """

    decision: Decision
    """
    What was decided from what the others said.
    """

    open_field: Open | None
    """
    What it was decided for; none if it is no field of the action.
    """

    broken: Sequence[Broken]
    """
    The systems that broke.
    """

    def decide(self) -> Decision:
        """
        :return: The decision itself if nothing broke that concerns it. Otherwise one
            that says so, and is more careful if it can be.
        """
        concerning = [
            each for each in self.broken if self.decision.field in each.concerned
        ]
        if not concerning:
            return self.decision
        decision = self._more_careful(because="; ".join(map(str, concerning)))
        decision.unsure_because = "; ".join(map(str, concerning))
        return decision

    def _more_careful(self, *, because: str) -> Decision:
        """
        A way that somebody spoke against is not added, since that had a reason.

        :return: The decision with the careful value, or as it is if that is no safer.
        """
        before, field = self.decision, self.open_field
        if isinstance(field, OpenNumber) and before.number is not None:
            number = field.more_careful(number=before.number)
            if number == before.number:
                return before
            return self._replaced(
                because=because, was=f"{before.number:g}", number=number
            )
        nobody_minded = before.is_added is False and before.settled_by is By.USUAL
        if isinstance(field, OpenWay) and field.is_careful and nobody_minded:
            return self._replaced(because=because, was="not added", is_added=True)
        return before

    def _replaced(self, *, because: str, was: str, **value: Any) -> Decision:
        """
        :return: A decision with another value.
        """
        before = self.decision
        return Decision(
            step=before.step,
            field=before.field,
            settled_by=By.PRECAUTION,
            because=f"{because}, so it is done as carefully as can be (before that: "
            f"{was}, because {before.because})",
            overruled=[*before.overruled],
            earlier=before,
            beside=[*before.beside],
            **value,
        )
