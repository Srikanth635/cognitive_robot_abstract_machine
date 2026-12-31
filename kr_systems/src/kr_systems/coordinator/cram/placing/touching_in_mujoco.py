"""
Feels in the physics of MuJoCo what a thing stands on.

It is a module of its own so that the rest can be used without a physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.coordinator.cram.placing.touching import SeenInTheTwin, SenseOfTouch


@dataclass(kw_only=True, eq=False)
class FeltInMujoco(SenseOfTouch):
    """
    Feels what pushes a thing up, wherever the digital twin believes that to be.
    """

    simulator: MujocoSimulator
    """
    The physics.
    """

    world: World
    """
    The world that the physics moves.
    """

    least_force: float = 1.0
    """
    How hard something has to push the thing up to count, in N.
    """

    in_a_copy: SenseOfTouch = field(default_factory=SeenInTheTwin)
    """
    What is asked where Coraplex tries things out in a copy of the world, in which
    nothing can be felt.
    """

    def find_support(self, *, thing: Body, others: list[Body]) -> Body | None:
        if thing._world is not self.world:
            return self.in_a_copy.find_support(thing=thing, others=others)
        touching = self.simulator.get_contact_bodies(body_name=thing.name.name).result
        return next(
            (
                each
                for each in others
                if each.name.name in touching
                and self._upward_force(thing=thing, other=each) >= self.least_force
            ),
            None,
        )

    def _upward_force(self, *, thing: Body, other: Body) -> float:
        """
        :return: How hard the other body pushes the thing up, in N.
        """
        names = [thing.name.name, other.name.name]
        points = self.simulator.get_contact_points(body_names=names).result
        return sum(
            float(point["normalForce"] * abs(point["contactNormalOnB"][2]))
            for point in points
        )
