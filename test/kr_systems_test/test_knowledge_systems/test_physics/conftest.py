import pytest
from kr_systems.knowledge_systems.physics import PhysicsSystem

from .answers import ANSWERS
from .small_world import SmallWorld


@pytest.fixture
def small_world() -> SmallWorld:
    return SmallWorld()


@pytest.fixture
def physics(tmp_path):
    """
    A system that knows nothing yet, in use for the predicates of the test.
    """
    system = PhysicsSystem(learned_path=tmp_path / "learned.json", library_path=None)
    with PhysicsSystem.in_use.only(system):
        yield system


@pytest.fixture
def informed_physics(physics):
    """
    A system that has asked about everything in :mod:`answers`.
    """
    from kr_systems import Prepared

    with physics.asking(Prepared(answers=ANSWERS)):
        for subject in ANSWERS:
            physics.look_up(thing=subject.removeprefix("traits of "))
    return physics
