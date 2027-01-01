"""
What was so at the beginning of each step, so that it can be asked later.

The agent keeps it only for the world that it answers for, and only in memory::

    step = variable(KeptStep, domain=world.steps)
    thing = variable(Mug, twin.semantic_annotations)
    entity(thing).where(CarrierBefore(thing=thing, step=step) == shelf)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from kr_systems import DOES_NOT_APPLY, DoesNotApply, StaysWhileThingsMove, ValueOf
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.things import (
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from kr_systems.cram_interface.world import Body, World
from krrood.patterns.classproperty import classproperty
from scipy.spatial.transform import Rotation
from typing_extensions import Any, Self

from kr_systems.world.world_agent.places import CarrierOf
from kr_systems.world.world_agent.robots import HeldBy
from kr_systems.world.world_agent.snapshot import Snapshot
from kr_systems.world.world_agent.taking_part import CanAct

# %% what is kept


@dataclass(eq=False, kw_only=True)
class KeptStep:
    """
    What was so at the beginning of one step, and at its end once the next has begun.
    """

    belongs_to: Any
    """
    The step, as whoever takes it has it.
    """

    world: World
    """
    The world that it was taken in.
    """

    before: Snapshot
    """
    Where everything was at the beginning.
    """

    carriers: dict[Body, Arm | HasRootBody | None]
    """
    What each thing was on or in at the beginning, or the arm that held it.
    """

    after: Snapshot | None = None
    """
    Where everything was at the end, or None while no other step has begun.
    """

    @classmethod
    def from_world(cls, *, belongs_to: Any, world: World, before: Snapshot) -> Self:
        """
        :return: A step that begins now.
        """
        things = world.get_semantic_annotations_by_type(
            semantic_annotation_type=IsGraspable
        )
        return cls(
            belongs_to=belongs_to,
            world=world,
            before=before,
            carriers={each.root: cls._carrier_now(thing=each) for each in things},
        )

    @staticmethod
    def _carrier_now(*, thing: HasRootBody) -> Arm | HasRootBody | None:
        """
        :return: The arm that holds a thing now, or the surface that it is on.
        """
        if (arm := HeldBy(thing=thing)()) is not None:
            return arm
        own = (thing.root, *thing.root.child_kinematic_structure_entities)
        surfaces = [
            each
            for each in thing._world.semantic_annotations
            if isinstance(each, HasSupportingSurface) and each.root not in own
        ]
        return CarrierOf(thing=thing, among=surfaces)()


# %% what can be asked of it


@dataclass(eq=False, kw_only=True)
class PositionBefore(StaysWhileThingsMove, ValueOf):
    """
    Where something was in the world when a step began, in metres.

    It does not apply to what was not there yet.
    """

    thing: HasRootBody
    """
    The thing.
    """

    step: KeptStep
    """
    The step.
    """

    def __call__(self) -> np.ndarray | DoesNotApply:
        return self.step.before.positions.get(self.thing.root, DOES_NOT_APPLY)


@dataclass(eq=False, kw_only=True)
class CarrierBefore(StaysWhileThingsMove, ValueOf):
    """
    What something was on or in when a step began, or the arm that held it, or None if
    it was neither held nor on anything known.

    It does not apply to what was not there yet or cannot be grasped.
    """

    thing: HasRootBody
    """
    The thing.
    """

    step: KeptStep
    """
    The step.
    """

    def __call__(self) -> Arm | HasRootBody | DoesNotApply | None:
        return self.step.carriers.get(self.thing.root, DOES_NOT_APPLY)


@dataclass(eq=False, kw_only=True)
class ChangedDuring(ValueOf):
    """
    What is somewhere else, turned or not as full as when a step began, apart from the
    robot itself.

    It is compared with the beginning of the next step, or with now if there is none.
    """

    step: KeptStep
    """
    The step.
    """

    moved_by_more_than: float = field(default=0.01)
    """
    How far something has to have moved to count, in metres.
    """

    turned_by_more_than: float = field(default=np.radians(5))
    """
    How far something has to have turned to count, in radians.
    """

    filled_by_more_than: float = field(default=0.02)
    """
    How much has to be added or missing to count, as a share of what goes into it.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "step"

    def __call__(self) -> list[HasRootBody]:
        step = self.step
        after = step.after or Snapshot.from_world(world=step.world)
        by_body = {
            each.root: each
            for each in step.world.semantic_annotations
            if isinstance(each, HasRootBody)
        }
        return [
            each
            for body, each in by_body.items()
            if self._has_changed(body=body, after=after) and not CanAct(thing=each)()
        ]

    def _has_changed(self, *, body: Body, after: Snapshot) -> bool:
        """
        :return: Whether a body that was there at both moments has changed in between.
        """
        before = self.step.before
        if body not in before.positions or body not in after.positions:
            return False
        way = np.linalg.norm(after.positions[body] - before.positions[body])
        turned = Rotation.from_matrix(
            before.rotations[body].T @ after.rotations[body]
        ).magnitude()
        gain = after.levels.get(body, 0.0) - before.levels.get(body, 0.0)
        return bool(
            way > self.moved_by_more_than
            or turned > self.turned_by_more_than
            or abs(gain) > self.filled_by_more_than
        )
