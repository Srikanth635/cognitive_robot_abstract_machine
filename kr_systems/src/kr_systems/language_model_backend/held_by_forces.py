"""
What a hand holds in a simulation with forces.

There only the fingers hold a thing, and the digital twin does not say that it is in a
hand. Without more, the robot would back away from what it carries, the fingers would
count as having run into it, and a trial would leave it hanging in the air.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems import Happening
from kr_systems.cram_interface.actions import GraspingAction
from kr_systems.cram_interface.collisions import AllowCollisionBetweenGroups
from kr_systems.cram_interface.plans import ActionTrial, TrialBuilder
from kr_systems.cram_interface.robots import EndEffector
from kr_systems.cram_interface.statecharts import (
    Executor,
    LifeCycleValue,
    StatechartNode,
    StatementNode,
    TickingExecutorExtension,
)
from kr_systems.cram_interface.world import Body
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from kr_systems.language_model_backend.backend import SharedByCopies


@dataclass(kw_only=True)
class HeldByForces(TickingExecutorExtension):
    """
    Knows what each hand holds, and keeps the robot from avoiding that.
    """

    shared: SharedByCopies = field(repr=False)
    """
    What the backend has decided so far.
    """

    hands: dict[Body, EndEffector] = field(default_factory=dict, init=False)
    """
    The hand that holds each thing at the moment.
    """

    allowed: dict[Body, AllowCollisionBetweenGroups] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The rule that keeps the robot from avoiding each of these things.
    """

    def after_tick(self, *, executor: Executor) -> None:
        """
        Looks at what a hand has closed on, and at what was put down.
        """
        for thought in self.shared.thoughts:
            one = thought.one
            node = one.follower.node
            if thought.is_over or not thought.is_at_home or node is None:
                continue
            thing, state = one.thing.root, node.life_cycle_state
            if Happening.LET_GO in one.happens and state is LifeCycleValue.SUCCEEDED:
                self._let_go(thing=thing, executor=executor)
            elif Happening.TAKEN in one.happens and self._has_closed(node=node):
                self._hold(thing=thing, hand=one.arm.end_effector, executor=executor)

    @staticmethod
    def _has_closed(*, node: StatechartNode) -> bool:
        """
        :return: Whether the fingers have closed on something in an action.
        """
        return any(
            isinstance(each, GraspingAction)
            and each.life_cycle_state is LifeCycleValue.SUCCEEDED
            for each in (node, *node.descendants)
        )

    def _hold(self, *, thing: Body, hand: EndEffector, executor: Executor) -> None:
        """
        From now on a hand holds a thing, and its robot does not avoid that.
        """
        if thing in self.hands:
            return
        self.hands[thing] = hand
        self.allowed[thing] = AllowCollisionBetweenGroups(
            body_group_a=[*hand._robot.bodies_with_collision], body_group_b=[thing]
        )
        manager = executor.context.world.collision_manager
        # unlike temporary rules, these win over whatever an action keeps apart
        manager.ignore_collision_rules.append(self.allowed[thing])
        manager.update_collision_matrix()

    def _let_go(self, *, thing: Body, executor: Executor) -> None:
        """
        Forgets that a thing was held.
        """
        if thing not in self.hands:
            return
        del self.hands[thing]
        manager = executor.context.world.collision_manager
        manager.ignore_collision_rules.remove(self.allowed.pop(thing))
        manager.update_collision_matrix()

    def trial_like(self, *, trial: ActionTrial) -> TrialWithFullHands:
        """
        :return: The same trial, in which the hands hold what they hold here.
        """
        return TrialWithFullHands(
            executor=trial.executor,
            trial_executor_type=trial.trial_executor_type,
            plan_adaptations=trial.plan_adaptations,
            held=self,
        )


@dataclass(kw_only=True)
class TrialWithFullHands(ActionTrial):
    """
    A trial in a copy of the world without forces, where everything that is held is
    fastened to the hand.
    """

    held: HeldByForces
    """
    What is held in the world that is copied.
    """

    def succeeds(
        self,
        *,
        rebuild: TrialBuilder,
        tried_statements: frozenset[StatementNode] = frozenset(),
    ) -> bool:
        """
        Differs from :meth:`ActionTrial.succeeds` in fastening what is held before it,
        and loosening it again after it.
        """
        world = self._copy()
        version = world.get_world_model_manager().version
        with world.reset_state_context():
            for thing, hand in self.held.hands.items():
                world.move_branch(
                    branch_root=world.get_kinematic_structure_entity_by_id(
                        entity_id=thing.id
                    ),
                    new_parent=world.get_kinematic_structure_entity_by_id(
                        entity_id=hand.tool_frame.id
                    ),
                )
            try:
                return super().succeeds(
                    rebuild=rebuild, tried_statements=tried_statements
                )
            finally:
                world.rollback_to_version(version=version)
