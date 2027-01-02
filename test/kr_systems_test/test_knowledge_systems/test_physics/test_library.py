"""
The estimates that the physics system comes with.
"""

import pytest

from kr_systems import BasicFacts, IsStrained, SettledFact
from kr_systems.basic_facts import same_type
from kr_systems.knowledge_systems.frames.asking.frames import Frames
from kr_systems.knowledge_systems.physics.forecasts import CrushForecast, GripForecast
from kr_systems.knowledge_systems.physics.system import KeptSort, PhysicsSystem
from kr_systems.knowledge_systems.properties import Properties

SORTS = [*PhysicsSystem()._library[KeptSort.ESTIMATES]]
MARGIN = 1.5
"""
The one that the coordinator holds things with.
"""


def test_every_sort_is_kept_once_however_it_is_written():
    assert len({*map(same_type, SORTS)}) == len(SORTS)


@pytest.mark.parametrize("sort", SORTS)
def test_everything_bears_the_press_that_it_needs(sort):
    physics = PhysicsSystem()
    about = {"thing": sort, "setting": 1.0}
    needed = physics.forecast(forecast_type=GripForecast, **about)
    borne = physics.forecast(forecast_type=CrushForecast, **about)
    assert needed.careful_setting(wanted_margin=MARGIN) <= borne.careful_setting(
        wanted_margin=1.0
    )


@pytest.mark.parametrize("name", ["Glass", "Cereal", "Jug", "Bread", "Can", "Jar"])
def test_what_others_know_is_found_by_their_name(name):
    assert not PhysicsSystem().look_up(thing=name).friction_in_hand.is_carried_over


def test_nothing_that_the_systems_come_with_is_overruled_or_strained():
    settled = BasicFacts(systems=[Frames(), Properties(), PhysicsSystem()]).settled
    assert not [str(each) for each in settled if each.overruled or each.is_strained]
