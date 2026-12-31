"""
Where the base is left alone, and that it is preferred to stand there.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
from kr_systems.coordinator.cram.action.left_to_coraplex import SampledStanding  # noqa: E402
from kr_systems.coordinator.cram.reaching.room_for_the_base import RoomForTheBase  # noqa: E402
from krrood_spatial_math.spatial_types import Pose3Dimensional  # noqa: E402
from krrood_spatial_math.spatial_types_2_dimensional import (  # noqa: E402
    Pose2Dimensional,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Fridge,
)

from .test_left_to_coraplex import context, kitchen  # noqa: E402, F401


def in_front(*, thing, away) -> Pose2Dimensional:
    """
    :return: A position that far in front of the middle of a thing, with the front of
        the robot to it.
    """
    x, y, _ = thing.global_transform.to_np()[:3, 3]
    return Pose2Dimensional.from_xy_yaw(
        x=x + away, y=y, yaw=np.pi, reference_frame=thing._world.root
    )


def test_there_is_less_room_closer_to_something(kitchen, context):  # noqa: F811
    (fridge,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    room = RoomForTheBase(context=context)
    found = [
        room.where(standing=in_front(thing=fridge.root, away=each))
        for each in np.arange(0, 1.6, 0.05)
    ]
    assert found[0] <= 0 and found[-1] == 1
    assert any(0 < each < room.room_to_stay for each in found)


def test_the_robot_stands_where_it_is_not_pushed_away(kitchen, context):  # noqa: F811
    world, arm = kitchen.world, kitchen.robot.all_arms[0]
    standing = SampledStanding(context=context, amount=10)
    found = standing.samples(
        target=Pose3Dimensional(reference_frame=kitchen.milk.root),
        arm=arm,
        reach_fraction=0.75,
        is_closest_first=True,
    )
    room = RoomForTheBase(context=context)
    assert found and all(
        room.where(standing=each) >= room.room_to_stay for each in found
    )
