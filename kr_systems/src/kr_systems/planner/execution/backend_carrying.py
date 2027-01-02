"""
Brings things with the language model backend: the planner only says which thing goes
where, and how that is done is left open.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.coordinator.cram.action.ways import WayName
from kr_systems.cram_interface.plans import PlanExecutor
from kr_systems.cram_interface.statecharts import Sequence
from krrood.entity_query_language.query.match import Match
from kr_systems.language_model_backend import LanguageModelBackend, Stop
from kr_systems.language_model_backend.held_by_forces import HeldByForces
from kr_systems.careful_execution.when_there_is_no_way import CarefulChooser

from kr_systems.planner.execution.carrying_out import CoraplexCarrier, Errand
from kr_systems.planner.execution.places import Places
from kr_systems.planner.execution.statements import StatementWriter


@dataclass(kw_only=True)
class DoneErrand:
    """
    What became of one errand.
    """

    errand: Errand
    """
    What was to be brought where.
    """

    succeeded: bool
    """
    Whether the robot could do it.
    """

    stops: tuple[Stop, ...]
    """
    Why the backend offered nothing, or nothing more.
    """

    given_up: tuple[str, ...]
    """
    What of the advice could not be kept, in words.
    """

    failed_because: tuple[str, ...]
    """
    Why no way of doing a step worked, in words.
    """


@dataclass(kw_only=True)
class BackendCarrier(CoraplexCarrier):
    """
    Lets a robot bring things with Coraplex, and leaves to the backend how each is held
    and how carefully it is moved.
    """

    backend: LanguageModelBackend
    """
    What fills the open statements.
    """

    most_candidates: int = 500
    """
    How many ways of taking it, and of putting it down, are tried at most.
    """

    errands: list[DoneErrand] = field(default_factory=list, init=False)
    """
    Everything that was asked for so far.
    """

    def _run(self, *, errand: Errand) -> bool:
        """
        Has the open statements of the errand filled by the backend while they run.
        """
        executor = self._executor()
        self.backend.join(executor=executor)
        chooser = CarefulChooser.for_executor(
            executor, self.backend.shared.helpers.leeway, only_the_plan=True
        )
        for each in executor.extensions:
            if isinstance(each, HeldByForces):
                chooser.trial = each.trial_like(trial=chooser.trial)
        stops_before = len(self.backend.memory.stops)
        statements = self._statements(errand=errand, executor=executor)
        self.backend.think_ahead(plan=Sequence(nodes=[*statements]))
        steps = self.with_arms_out_of_the_way(
            statements=statements,
            errand=errand,
            keeps_upright=self._keeps_upright(statements=statements),
        )
        with self.backend.shared.coordinator.moving():
            succeeded = self._carry_out(
                executor=executor,
                errand=errand,
                steps=steps,
            )
        given_up = (each for outcome in chooser.outcomes for each in outcome.given_up)
        self.errands.append(
            DoneErrand(
                errand=errand,
                succeeded=succeeded,
                stops=tuple(self.backend.memory.stops[stops_before:]),
                given_up=tuple(given_up),
                failed_because=tuple(
                    outcome.failed_because
                    for outcome in chooser.outcomes
                    if outcome.failed_because
                ),
            )
        )
        return succeeded

    def _statements(self, *, errand: Errand, executor: PlanExecutor) -> list[Match]:
        """
        :return: What is to be done, with everything open but the things and the places,
            and without picking up what is in a hand already.
        """
        writer = StatementWriter(
            context=executor.context,
            places=Places(goal=errand.goal),
            most_candidates=self.most_candidates,
        )
        return [
            writer.open_statement(linked=each)
            for each in self._still_to_do(errand=errand)
        ]

    def _keeps_upright(self, *, statements: list[Match]) -> bool:
        """
        Pulling an arm in tilts what it holds.

        :return: Whether it was decided to keep the thing upright.
        """
        return any(
            thought.one.adds(way=WayName.KEEP_UPRIGHT)
            for thought in self.backend.shared.thoughts
            if any(thought.filling.whole is each for each in statements)
        )
