"""
Which part of a movement is tried.
"""

import numpy as np
import pytest

from kr_systems.world.inner_world import RecordedMotion

HEIGHT = 0.10


def lowering(*, speed: float) -> RecordedMotion:
    """
    :return: A hand that lowers a thing by 10 cm, lets go, and then stays where it is for
        a minute.
    """
    way = HEIGHT / speed
    times = np.arange(0.0, way + 60.0, 0.05)
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, 2, 3] = np.maximum(HEIGHT - speed * times, 0.0)
    return RecordedMotion(
        part_names=("hand",),
        placed_name="milk",
        times=times,
        part_poses=poses[:, None],
        placed_poses=poses,
        holders=np.where(times <= way, 0, -1),
    )


@pytest.mark.parametrize("speed", [0.1, 0.01, 0.002])
def test_a_slow_hand_is_followed_until_it_has_let_go(speed):
    part = lowering(speed=speed).from_last_approach()
    assert part.release is not None, "it still holds the thing in the end"
    assert part.placed_poses[-1, 2, 3] == pytest.approx(0.0, abs=1e-6)
    assert part.times[-1] - part.times[part.release] < 8.1
