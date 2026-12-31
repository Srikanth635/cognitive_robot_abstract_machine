import pytest

from kr_systems.world.world_agent import WorldAgent

from .kitchen import make


@pytest.fixture
def kitchen():
    return make()


@pytest.fixture
def world(kitchen):
    agent = WorldAgent(world=kitchen.world)
    agent.prepare()
    return agent
