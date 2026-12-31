"""
Asks the coordinator how each thing is to be picked up and put down before the robot
moves.

What goes where is up to the planner, and every coordinate up to Coraplex.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import Helpers, OneAction
from kr_systems.coordinator.cram.action.ways import WayName
from coraplex.plans.executors import PlanExecutor
from cramph.data_types import LifeCycleValue
from cramph.executor import Executor, TickingExecutorExtension
from kr_systems import Model
from krrood.entity_query_language.factories import entity, not_, variable
from krrood.entity_query_language.predicate import HasTypes
from krrood.symbol_graph.symbol_graph import Symbol
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Handle
from kr_systems.careful_execution.when_there_is_no_way import CarefulChooser
from kr_systems.world.world_agent import WorldAgent

from kr_systems.planner.execution.carrying_out import CoraplexCarrier, Errand
from kr_systems.planner.plans.frame_actions import name_of
from kr_systems.planner.goals.needs import SpotOn
from kr_systems.planner.execution.statements import LinkedAction, graspable_of

# %% what is kept of the advice


@dataclass(kw_only=True, eq=False)
class AdvisedErrand(Symbol):
    """
    What the coordinator decided for one errand, and what became of it.
    """

    errand: Errand
    """
    What was to be brought where.
    """

    actions: tuple[OneAction, ...]
    """
    What the robot does for it, each with its decisions.
    """

    given_up: tuple[str, ...] = ()
    """
    What of the advice could not be kept, in words.
    """

    succeeded: bool = False
    """
    Whether the robot could do it.
    """

    failed_because: tuple[str, ...] = ()
    """
    Why no way of doing a step worked, in words.
    """

    @property
    def is_decided(self) -> bool:
        """
        Whether everything that was open is decided, so that the robot may begin.
        """
        return all(each.step.is_ready for each in self.actions)

    @property
    def undecided(self) -> list[str]:
        """
        What was left open, with the reason.
        """
        return [
            str(decision)
            for each in self.actions
            for decision in each.step.decisions.values()
            if not decision.is_made
        ]


# %% while the robot moves


@dataclass(kw_only=True)
class FinishWhenOver(TickingExecutorExtension):
    """
    Has an action judged as soon as it is over, before the next one changes the world.
    """

    actions: tuple[OneAction, ...]
    """
    The actions.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Look at each action after every tick.
        """
        for each in self.actions:
            node = each.follower.node
            is_over = (
                node is not None and node.life_cycle_state is LifeCycleValue.SUCCEEDED
            )
            if is_over and each.step.ending is None:
                each.finish(done=True)


# %% the carrier


@dataclass(kw_only=True)
class AdvisedCarrier(CoraplexCarrier):
    """
    Lets a robot bring things with Coraplex, as carefully as the coordinator says.
    """

    coordinator: Coordinator
    """
    Who decides what the plan leaves open, such as how fast a hand moves.
    """

    model: Model
    """
    The language model that the coordinator may ask.
    """

    most_questions: int = 40
    """
    How often the model may be asked before one action.
    """

    nearby: float = 0.5
    """
    How far from the hand the coordinator is told of other things, in metres.
    """

    advised: list[AdvisedErrand] = field(default_factory=list, init=False)
    """
    Everything that was asked for so far.
    """

    def _run(self, *, errand: Errand) -> bool:
        """
        Ask first, and only begin if everything is decided.
        """
        executor = self._executor()
        helpers = Helpers.from_coordinator(coordinator=self.coordinator)
        chooser = CarefulChooser.for_executor(
            executor, helpers.leeway, only_the_plan=True
        )
        advised = AdvisedErrand(
            errand=errand, actions=self._actions(errand=errand, executor=executor)
        )
        self.advised.append(advised)
        for each in advised.actions:
            with self.coordinator.asking(self.model, most=self.most_questions):
                each.step.prepare()
        if not advised.is_decided:
            self._finish(advised=advised)
            return False
        for each in errand.held:
            self._forget_top(thing=each)
        for each in reversed(advised.actions):
            each.join(executor=executor, helpers=helpers)
        executor.extensions.append(FinishWhenOver(actions=advised.actions))
        clearances = {
            each.action.__name__: each.obstacle_clearance for each in advised.actions
        }
        steps = self._steps(
            errand=errand,
            executor=executor,
            clearances=clearances,
            keeps_upright=any(
                each.adds(way=WayName.KEEP_UPRIGHT) for each in advised.actions
            ),
        )
        with self.coordinator.moving():
            advised.succeeded = self._carry_out(
                executor=executor, errand=errand, steps=steps
            )
        advised.given_up = tuple(
            words for outcome in chooser.outcomes for words in outcome.given_up
        )
        advised.failed_because = tuple(
            outcome.failed_because
            for outcome in chooser.outcomes
            if outcome.failed_because
        )
        self._finish(advised=advised)
        return advised.succeeded

    @staticmethod
    def _forget_top(*, thing: IsGraspable) -> None:
        """
        Remove the region on top of a thing that is worked out while the world is looked
        at.

        The collision checks of CRAM only expect bodies below a hand.
        """
        if not isinstance(thing, HasSupportingSurface) or not thing.supporting_surface:
            return
        world = thing.root._world
        with world.modify_world():
            world.remove_kinematic_structure_entity(
                kinematic_structure_entity=thing.supporting_surface
            )
        thing.supporting_surface = None

    @staticmethod
    def _finish(*, advised: AdvisedErrand) -> None:
        """
        Have whatever is not judged yet judged.
        """
        failure = "" if advised.succeeded else "the robot could not do it"
        if not advised.is_decided:
            failure = f"not begun: {'; '.join(advised.undecided)}"
        for each in advised.actions:
            if each.step.ending is None:
                each.finish(done=advised.succeeded, failure=failure)

    # %% what is asked

    def _actions(
        self, *, errand: Errand, executor: PlanExecutor
    ) -> tuple[OneAction, ...]:
        """
        :return: What the coordinator is asked about, without picking up what is in a
            hand already.
        """
        return tuple(
            OneAction(
                coordinator=self.coordinator,
                context=executor.context,
                drives_there=True,
                world=WorldAgent(world=errand.goal.world),
                action=each.cram.kind,
                things=self._things(linked=each),
                intention=self._intention(linked=each),
                around=self._around(linked=each),
            )
            for each in self._still_to_do(errand=errand)
        )

    @staticmethod
    def _intention(*, linked: LinkedAction) -> str:
        """
        :return: What is wanted, in the words that the coordinator remembers it by.
        """
        action, place = linked.action, linked.place
        if action.taken is not None:
            return f"Pick up {name_of(action.taken)}"
        if action.released is None or place is None:
            return str(action).capitalize()
        carrier = place.carrier if isinstance(place, SpotOn) else place
        spot = f", at {place.spot.label}" if isinstance(place, SpotOn) else ""
        return f"Put {name_of(action.released)} on the {type(carrier).__name__}{spot}"

    @staticmethod
    def _things(*, linked: LinkedAction) -> dict[str, HasRootBody]:
        """
        :return: What an action is done with, where a part of furniture stands for its
            handle.
        """
        return {
            name: (
                graspable_of(each)
                if linked.cram.field(name).holds(GraspCandidate)
                else each
            )
            for name, each in linked.things.items()
        }

    def _around(self, *, linked: LinkedAction) -> list[IsGraspable]:
        """
        :return: What stands near where the hand works and could be knocked over,
            without the things of the action and without parts of furniture.
        """
        things = [*linked.things.values()]
        place = linked.place
        if isinstance(place, SpotOn):
            place = place.spot
        where = (place or things[0]).root
        other = variable(IsGraspable, domain=where._world.semantic_annotations)
        is_furniture = HasTypes(variable=other, types_=(HasMovableJoint, Handle))
        there = where.global_transform.to_np()[:3, 3]
        loose = entity(other).where(not_(is_furniture)).tolist()
        return [
            each
            for each in loose
            if not any(each is thing for thing in things)
            and np.linalg.norm(each.root.global_transform.to_np()[:3, 3] - there)
            < self.nearby
        ]
