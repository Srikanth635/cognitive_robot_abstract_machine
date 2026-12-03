"""
The objects lying free that the grippers of a robot touch in a hypothetical world, such
as an object a gripper holds, which physics carries instead of the world model.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
    CollisionRule,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness


# %% what the grippers touch
@dataclass(kw_only=True)
class TouchedFreeObjects:
    """
    The objects lying free that the end effectors of a robot touch now.
    """

    world: World
    """
    The world the robot and the objects are in.
    """

    robot: AbstractRobot
    """
    The robot whose end effectors touch the objects.
    """

    def create_allowances(self) -> list[CollisionRule]:
        """
        :return: For every end effector touching objects lying free, an allowance to go
            on touching them, as it does an object it holds.
        """
        free_objects = PhysicsReadiness(world=self.world).free_objects()
        allowances: list[CollisionRule] = []
        for end_effector in self.robot.all_end_effectors:
            checks = {
                CollisionCheck.create_for_bodies_with_collision(body, free_object, 0.0)
                for body in end_effector.bodies_with_collision
                for free_object in free_objects
                if free_object.has_collision()
            }
            contacts = self.world.collision_manager.collision_detector.check_collisions(
                CollisionMatrix(collision_checks=checks)
            ).contacts
            touched = [
                free_object
                for free_object in free_objects
                if any(free_object in (c.body_a, c.body_b) for c in contacts)
            ]
            if not touched:
                continue
            allowances.append(
                AllowCollisionBetweenGroups(
                    body_group_a=end_effector.bodies_with_collision,
                    body_group_b=touched,
                )
            )
        return allowances
