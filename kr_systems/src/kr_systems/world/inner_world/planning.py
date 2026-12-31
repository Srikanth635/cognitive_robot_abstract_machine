"""
Tries what CRAM is about to do in the inner world as well.

CRAM tries every candidate of an underspecified action in a copy of the world without
forces. Only a candidate that passed there is tried with forces.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.underspecified import ActionTrial, TrialBuilder
from cramph.composites import StatementNode
from cramph.executor import StatechartExecutor
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from typing_extensions import Protocol

from kr_systems.world.inner_world.motion import MotionRecorder
from kr_systems.world.inner_world.system import InnerWorld, Verdict


class Teller(Protocol):
    """
    Somebody who wants to hear what was found for each candidate.
    """

    def __call__(
        self, *, action: str, verdict: Verdict | None, problem: str, seconds: float
    ) -> None:
        """
        :param action: The candidate, in words.
        :param verdict: What was found, or None if it could not be tried.
        :param problem: Why not.
        :param seconds: How long that took.
        """


@dataclass(kw_only=True)
class _Unnoticed(MotionRecorder):
    """
    A recorder that never stops the trial that it watches.
    """

    _problem: Exception | None = field(default=None, init=False, repr=False)
    """
    What went wrong while it looked.
    """

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        if self._problem is not None:
            return
        try:
            super().after_tick(executor=executor)
        except Exception as error:
            self._problem = error

    def raise_problem(self) -> None:
        """
        :raises Exception: What went wrong while it looked, if anything did.
        """
        if self._problem is not None:
            raise self._problem


@dataclass(kw_only=True)
class ActionTrialWithForces(ActionTrial):
    """
    CRAM's trial of a candidate, followed by one in the inner world if something is put
    down.
    """

    inner_world: InnerWorld = field(default_factory=lambda: InnerWorld.in_use())
    """
    Where it is tried with forces.
    """

    counts: bool = False
    """
    Whether a candidate that harms something is given up.

    Otherwise it is only noted, and nothing that goes wrong in here reaches the plan.
    """

    tell: Teller | None = None
    """
    Who hears of each candidate that puts something down.
    """

    verdicts: list[Verdict] = field(default_factory=list, init=False)
    """
    What was found, for each candidate that put something down.
    """

    _recorder: _Unnoticed | None = field(default=None, init=False, repr=False)
    """
    Watches the current candidate.
    """

    @classmethod
    def join(
        cls,
        *,
        executor: PlanExecutor,
        inner_world: InnerWorld,
        counts: bool = False,
        tell: Teller | None = None,
    ) -> ActionTrialWithForces:
        """
        Has an executor try its candidates this way from now on.

        :return: The trial, which collects the verdicts.
        """
        chooser = executor.child_chooser
        made = cls(
            executor=executor,
            trial_executor_type=chooser.trial_executor_type,
            inner_world=inner_world,
            counts=counts,
            tell=tell,
        )
        chooser.trial = made
        return made

    @property
    def robot(self) -> AbstractRobot:
        """
        The robot that performs the plan.
        """
        return self.executor.context.require_extension(extension_type=RobotAccess).robot

    def succeeds(
        self,
        *,
        rebuild: TrialBuilder,
        tried_statements: frozenset[StatementNode] = frozenset(),
    ) -> bool:
        self._recorder = None
        verdict, problem, begin = None, "", time.perf_counter()
        try:
            self._recorder = _Unnoticed.for_robot(robot=self.robot)
        except Exception as error:
            problem = self._problem(error=error)
        passed = super().succeeds(rebuild=rebuild, tried_statements=tried_statements)
        if not passed:
            return False
        if self._recorder is not None:
            begin = time.perf_counter()
            try:
                self._recorder.raise_problem()
                if not self._recorder.put_down:
                    return True
                verdict = self._verdict()
                self.verdicts.append(verdict)
            except Exception as error:
                problem = self._problem(error=error)
        if self.tell is not None:
            self.tell(
                action=str(rebuild),
                verdict=verdict,
                problem=problem,
                seconds=time.perf_counter() - begin,
            )
        return verdict is None or verdict.goes_well or not self.counts

    def _problem(self, *, error: Exception) -> str:
        """
        :return: What went wrong in here, in words.
        :raises Exception: The error itself if the verdict counts, since then nobody may
            go on without one.
        """
        if self.counts:
            raise error
        return f"{type(error).__name__}: {error}"

    def _verdict(self) -> Verdict:
        """
        :return: What the inner world says of the first thing that was put down. What is
            put down later stands in a world that has changed until then.
        """
        chances = random.getstate(), np.random.get_state()
        try:
            first = self._recorder.put_down[0]
            return self.inner_world.try_put_down(
                world=self.world,
                robot=self.robot,
                motion=self._recorder.motion(thing=first),
            )
        finally:
            # CRAM samples its next candidates as if nobody had looked on.
            random.setstate(chances[0])
            np.random.set_state(chances[1])

    def _trial_executor(self, *, world: World) -> PlanExecutor:
        executor = super()._trial_executor(world=world)
        if self._recorder is not None:
            executor.extensions.append(self._recorder)
        return executor
