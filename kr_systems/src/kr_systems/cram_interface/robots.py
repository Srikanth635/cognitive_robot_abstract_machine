"""
The robot and its parts, and what they can be asked.
"""

from coraplex.querying.predicates import GripperHolds
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.reasoning.robot_predicates import (
    get_visible_bodies,
    is_gripper_holding_something,
    is_pose_free_for_robot,
    occluding_bodies,
)
from semantic_digital_twin.robots.robot_part_mixins import HasMobileBase, HasTwoFingers
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    AbstractRobotPart,
    Agent,
    Arm,
    Camera,
    EndEffector,
    Sensor,
)

__all__ = [
    "AbstractRobot",
    "AbstractRobotPart",
    "Agent",
    "Arm",
    "Camera",
    "EndEffector",
    "GripperHolds",
    "GripperState",
    "HasMobileBase",
    "HasTwoFingers",
    "Sensor",
    "StaticJointState",
    "TorsoState",
    "get_visible_bodies",
    "is_gripper_holding_something",
    "is_pose_free_for_robot",
    "occluding_bodies",
]
