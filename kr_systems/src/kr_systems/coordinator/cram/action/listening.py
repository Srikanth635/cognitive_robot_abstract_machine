"""
Lets the inner world look on while CRAM tries where to put something down.

CRAM tries every candidate without forces. For the first one that passes, the inner
world lets the end of it happen in MuJoCo, and notes whether something would have been
knocked over. The candidate is carried out all the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kr_systems.cram_interface.plans import PlanExecutor
from kr_systems.world.inner_world import ActionTrialWithForces, InnerWorld, Verdict
from typing_extensions import Self

from kr_systems.coordinator.listening import Listener, Note


@dataclass(eq=False, kw_only=True)
class PutDownNote(Note):
    """
    What the inner world says of a place that CRAM chose.
    """

    verdict: Verdict | None = None
    """
    What became of the things around, or None if it could not be tried.
    """

    problem: str = ""
    """
    Why it could not be tried.
    """

    seconds: float = 0.0
    """
    How long it took.
    """

    @property
    def would_have_changed(self) -> bool | None:
        return None if self.verdict is None else not self.verdict.goes_well

    def __str__(self) -> str:
        if self.verdict is None:
            return f"{self.action}: could not be tried, {self.problem}"
        placed = self.verdict.trials[0].placed
        if self.verdict.goes_well:
            return f"{self.action}: {placed} can be put down there"
        harmed = ", ".join(sorted({each.name for each in self.verdict.harmed}))
        return (
            f"{self.action}: would have asked CRAM for another candidate, since "
            f"{harmed} would not stay standing when {placed} is put down"
        )


@dataclass(eq=False, kw_only=True)
class InnerWorldListener(Listener):
    """
    Has the inner world look on::

        listener = InnerWorldListener.keeping_in(folder="memory")
        coordinator = Coordinator(experts=[...], listeners=[listener])
        ...
        note = variable(PutDownNote, domain=coordinator.stored)
        entity(note).where(note.would_have_changed == True)
    """

    name: str = "inner world"
    """
    What it is called.
    """

    inner_world: InnerWorld
    """
    Where the actions are tried.
    """

    @classmethod
    def keeping_in(cls, *, folder: Path | str | None = None) -> Self:
        """
        :param folder: Where the trials are kept, in a folder of their own.
        :return: The listener for a coordinator.
        """
        kept = None if folder is None else Path(folder) / "inner world"
        return cls(inner_world=InnerWorld(folder=kept))

    def _join(self, *, executor: PlanExecutor) -> None:
        if isinstance(executor.child_chooser.trial, ActionTrialWithForces):
            return
        ActionTrialWithForces.join(
            executor=executor, inner_world=self.inner_world, tell=self._note
        )

    def _note(
        self, *, action: str, verdict: Verdict | None, problem: str, seconds: float
    ) -> None:
        """
        Writes down what was found for one candidate.
        """
        self.notes.append(
            PutDownNote(
                listener=self.name,
                action=action,
                verdict=verdict,
                problem=problem,
                seconds=seconds,
            )
        )
