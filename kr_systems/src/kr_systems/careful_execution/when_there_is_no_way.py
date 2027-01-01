"""
What to do when a step of the plan cannot be carried out with all the advice kept.

Coraplex tries the candidates of an open step in a copy of the world before the robot moves, and gives up when none works.  This goes on where
it gives up, and still before the robot moves:

1. It tries more places to stand, also such that the plan did not offer, if the plan left the place open.
2. It lets the margins of the advice give way, see :mod:`leeway`, and takes as little as is needed.
3. If nothing is left, it fails and says what stood in the way.

It takes the place of the part of Coraplex that chooses the candidates, for one executor, and changes nothing in CRAM.
"""

from __future__ import annotations

import itertools
import re
import typing
from collections import Counter
from dataclasses import dataclass, field

from kr_systems.cram_interface.actions import (
    Action,
    NavigateAction,
    PickUpAction,
    PlaceAction,
    PouringAction,
)
from kr_systems.cram_interface.plans import (
    FailedTrial,
    PlanExecutor,
    ReachabilityLocation,
    StatementGrounding,
    SubtreeRebuild,
    UnderspecifiedChildChooser,
)
from kr_systems.cram_interface.statecharts import (
    ChildChooserAccess,
    LifeCycleValue,
    Sequence,
    StatechartNode,
    StatementNode,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

from kr_systems.careful_execution.leeway import GUARDS, Leeway, Outcome

MORE_PLACES = 50
"""How many places are tried besides those of the plan."""

ENOUGH = 3
"""Among how many places that work with the least advice the one that needs to give up least is looked for."""


KEPT = 5
"""How many failed trials Coraplex keeps for explaining a failure.  Each holds everything that ran in it, about 10 MB."""


@dataclass(frozen=True)
class WhyNot:
    """How a trial failed, in words only, so that the trial itself can be forgotten."""

    kind: str
    said: str

    @classmethod
    def of(cls, trial: FailedTrial) -> WhyNot:
        seen = (getattr(each, "why_it_failed", None) for each in trial.statechart.nodes)
        return cls(type(trial.failure).__name__, next((each for each in seen if each), None) or str(trial.failure))


def _inner(action: Action) -> typing.Iterator[Action]:
    """The action and those that are given to it as its steps."""
    yield action
    for value in action.designator_parameter.values():
        if isinstance(value, Action):
            yield from _inner(value)


def _standing_at(action: Action, place: Pose2Dimensional) -> Action:
    """The same action, carried out from another place."""
    changed = {
        name: _standing_at(value, place) if isinstance(value, Action) else value for name, value in action.designator_parameter.items()
    }
    if isinstance(action, NavigateAction):
        changed["planar_goal_pose"] = place
    return type(action)(**changed)


def _place_of(action: Action) -> Pose2Dimensional | None:
    return next((each.planar_goal_pose for each in _inner(action) if isinstance(each, NavigateAction)), None)


@dataclass(kw_only=True)
class CarefulChooser(UnderspecifiedChildChooser):
    """Chooses among the candidates of a step like Coraplex, and knows what to do when there is none."""

    leeway: Leeway
    outcomes: list[Outcome] = field(default_factory=list)
    only_the_plan: bool = False
    """Whether it keeps to the candidates of the plan: no other places are looked for, and nothing is tried without the advice just to say why."""

    @classmethod
    def for_executor(cls, executor: PlanExecutor, leeway: Leeway, only_the_plan: bool = False) -> CarefulChooser:
        chooser = cls(executor=executor, trial_executor_type=executor.child_chooser.trial_executor_type, leeway=leeway, only_the_plan=only_the_plan)
        choosers = executor.context.require_extension(extension_type=ChildChooserAccess).choosers
        choosers[choosers.index(executor.child_chooser)] = chooser
        executor.child_chooser = chooser
        return chooser

    def choose_child(self, *, node: StatementNode) -> StatechartNode | None:
        """
        :return: The first candidate that works in the copy of the world, also if it
            takes other places or less advice; none if nothing works.
        """
        self.leeway.step = 0
        if len(self.statements_grounded_with(node=node)) > 1:
            return super().choose_child(node=node)
        outcome = Outcome(str(node))
        self.outcomes.append(outcome)
        failed: list[tuple[Action, WhyNot, bool]] = []
        for own, candidate in itertools.chain(((False, c) for c in self._of_the_plan(node)), ((True, c) for c in self._elsewhere(node, failed))):
            outcome.places_tried += 1
            outcome.of_them_our_own += own
            trial = self._try(node=node, candidate=candidate)
            if trial is None:
                return self._chosen(node, candidate)
            failed.append((candidate, trial, self._advice_may_be_why(trial)))
        candidate = self._find_with_less_advice(
            node=node, candidates=[each for each, _, blamed in failed if blamed], outcome=outcome
        )
        if candidate is not None:
            return self._chosen(node, candidate)
        outcome.failed_because = self._why(node=node, failed=failed)
        node.stop_grounding()
        return None

    @staticmethod
    def _chosen(node: StatementNode, candidate: Action) -> StatechartNode:
        node._yielded_candidates.add(candidate)
        return Sequence(name=f"{candidate.name}/steps", nodes=[candidate])

    # Places -----------------------------------------------------------------------------------------

    @staticmethod
    def _of_the_plan(node: StatementNode) -> typing.Iterator[Action]:
        grounding = node.context.require_extension(extension_type=StatementGrounding)
        while (candidate := node.next_candidate(
            query_backend=grounding.query_backend, default_candidate_limit=grounding.candidates_to_try
        )) is not None:  # fmt: skip
            yield candidate

    def _elsewhere(self, node: StatementNode, failed: list) -> typing.Iterator[Action]:
        """The same step from other places in reach, if the plan itself left open where to stand.  What else the candidates differ in is kept."""
        if self.only_the_plan:
            return
        candidates = [each for each, _, _ in failed]
        places = {tuple(place.to_np().round(3).flatten()) for each in candidates if (place := _place_of(each)) is not None}
        if len(places) < 2:
            return
        target, arm = self._reaches_for(candidates[0])
        if target is None:
            return
        others = ReachabilityLocation(target_pose=target, arm=arm, context=node.context, number_of_samples=MORE_PLACES * 4)
        found = (place for place in others.candidates() if tuple(place.to_np().round(3).flatten()) not in places)
        for place, like in zip(itertools.islice(found, MORE_PLACES), itertools.cycle(candidates)):
            yield _standing_at(like, place)

    @staticmethod
    def _reaches_for(action: Action) -> tuple[Pose3Dimensional | None, typing.Any]:
        for each in _inner(action):
            if isinstance(each, PouringAction):
                return each.target_container.global_pose, each.arm
            if isinstance(each, PlaceAction):
                return each.goal_pose, each.arm
            if isinstance(each, PickUpAction):
                return Pose3Dimensional(reference_frame=each.grasp_candidate.graspable.root), each.arm
        return None, None

    # Trying -----------------------------------------------------------------------------------------

    def _try(self, *, node: StatementNode, candidate: Action) -> WhyNot | None:
        """Carries it out in the copy of the world.  Gives back how it failed, or nothing if it went well."""
        self.leeway.changed.clear()
        known = len(self.trial.failed_trials)
        rebuild = self._what_to_try(node=node, candidate=candidate)
        if self.trial.succeeds(rebuild=rebuild, tried_statements=frozenset({node})):
            return None
        failed = self.trial.failed_trials[known]
        del self.trial.failed_trials[:-KEPT]
        return WhyNot.of(failed)

    @staticmethod
    def _what_to_try(*, node: StatementNode, candidate: Action) -> SubtreeRebuild:
        """
        :return: The candidate with what runs beside the step, and if another open step
            comes later in the same sequence, also what the plan does until then, since
            a candidate that gets stuck there is of no use. Nothing from that step on
            is tried, since it is not known yet how it will be done.
        """
        proposals = {node: candidate}
        root, plan = SubtreeRebuild.root_around(node=node), node.parent_node
        is_plan = isinstance(plan, Sequence) and not isinstance(plan, Action)
        following = plan.nodes[plan.nodes.index(node) + 1 :] if is_plan else []
        untried = [*itertools.dropwhile(lambda each: not isinstance(each, StatementNode), following)]
        if root is node and untried:
            root = plan
        rebuild = SubtreeRebuild.unfinished_nodes(root=root, proposals=proposals)
        for each in untried:
            rebuild.left_out.update([each, *each.descendants])
        return rebuild

    def _advice_may_be_why(self, trial: WhyNot) -> bool:
        """Not if it failed before anything began that the advice has to do with, such as when the robot does not fit where it is to stand."""
        return any(each.life_cycle_state != LifeCycleValue.NOT_STARTED for each in self.leeway.changed)

    def _find_with_less_advice(self, *, node: StatementNode, candidates: list[Action], outcome: Outcome) -> Action | None:
        """First finds places that work with the least that has to be kept, and then the one among them that can keep the most."""
        least = len(self.leeway.ladder) - 1
        self.leeway.step = least
        work = list(itertools.islice((each for each in candidates if self._try(node=node, candidate=each) is None), ENOUGH))
        for step in range(1, least + 1) if work else ():
            self.leeway.step = step
            for each in work:
                if step == least or self._try(node=node, candidate=each) is None:
                    outcome.given_up = self.leeway.given_up(step, self._margins_of(each))
                    return each
        self.leeway.step = 0
        return None

    @staticmethod
    def _margins_of(action: Action) -> set[str]:
        """Which margins have a say in this step at all."""
        pours = any(isinstance(each, PouringAction) for each in _inner(action))
        return {"distance", "loose", "from_above", "lip", "off_the_middle", "beside"} if pours else {"distance", "loose", "upright"}

    # Saying why -------------------------------------------------------------------------------------

    def _why(self, *, node: StatementNode, failed: list[tuple[Action, WhyNot, bool]]) -> str:
        """
        :return: What most often stood in the way, and what would have to give way.
        """
        blamed = [each for each, _, may_be in failed if may_be]
        reasons = Counter(self._in_words(trial) for _, trial, _ in failed)
        said = f"Tried from {len(failed)} places. Most often: " + "; ".join(f"{reason} ({n})" for reason, n in reasons.most_common(3)) + "."
        if self.only_the_plan:
            return said
        self.leeway.step = len(self.leeway.ladder) - 1
        for guard, price in GUARDS.items():
            self.leeway.without = guard
            try:
                if any(self._try(node=node, candidate=each) is None for each in blamed[:15]):
                    said += f" It would work if {price}, which is not done."
                    break
            finally:
                self.leeway.without = None
        else:
            said += " It does not work without our advice either, as far as was tried."
        self.leeway.step = 0
        return said

    @staticmethod
    def _in_words(trial: WhyNot) -> str:
        said = trial.said
        if pair := re.search(r"\('[^']*?/?([\w]+)', '[^']*?/?([\w]+)'\)", said):
            return f"{pair[1]} would hit {pair[2]}"
        if said.startswith("out of reach"):
            return said.split(":")[0]
        if limits := re.findall(r"drives \w+/(\w+) into its (?:upper|lower) position limit", said):
            return f"out of reach, {limits[0]} is at its limit"
        return "the goal is not reached" if "stopped approaching" in said else trial.kind
