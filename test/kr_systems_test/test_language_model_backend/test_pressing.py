"""
The decided grip strength and closing speed reach a simulation that knows forces, also
if the plan is answered by the backend.
"""

from types import SimpleNamespace

import pytest
from kr_systems.coordinator import By, Coordinator, Decision
from kr_systems.coordinator.cram import SettingName
from kr_systems.coordinator.cram.grasping import pressing as pressing_module
from kr_systems.coordinator.cram.grasping.closing import CloseToWidthAsFastAsDecided
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    PhysicallySimulatedPlanExecutor,
)
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.plan_transformations import CloseFingersToObjectWidth
from cramph.data_types import LifeCycleValue
from kr_systems.language_model_backend.carrying_out import (
    PressesAsThought,
    WeighsAsThought,
    join,
)
from semantic_digital_twin.world import World
from kr_systems.careful_execution.what_happens import BOOK

from kr_systems.coordinator.cram import Helpers


@pytest.fixture
def pressed(monkeypatch):
    """
    :return: How hard the hand was asked to press, in its order.
    """
    asked = []

    class Hand:
        def __init__(self, **_):
            pass

        def press_at_most(self, *, press):
            asked.append(press)

        def press_as_before(self):
            asked.append(None)

    monkeypatch.setattr(pressing_module, "SimulatedHand", Hand)
    return asked


def thought(*, action, press, is_over=False, is_at_home=True):
    """
    :return: A step that runs, with the press that was worked out for it.
    """
    decision = Decision(
        step=None,
        field=SettingName.PRESS,
        number=press,
        settled_by=By.BOUND,
        because="worked out",
    )
    node = SimpleNamespace(
        life_cycle_state=LifeCycleValue.RUNNING, arm=SimpleNamespace(end_effector=None)
    )
    return SimpleNamespace(
        is_over=is_over,
        is_at_home=is_at_home,
        one=SimpleNamespace(
            action=action,
            happens=frozenset().union(*BOOK.of(action).values()),
            follower=SimpleNamespace(node=node),
            step=SimpleNamespace(settings={SettingName.PRESS: decision}),
        ),
    )


def shared_by(*thoughts):
    """
    :return: What a backend with these thoughts shares.
    """
    return SimpleNamespace(
        thoughts=[*thoughts],
        helpers=Helpers(),
        coordinator=Coordinator(experts=[], listeners=[]),
    )


def test_only_the_pick_up_that_runs_says_how_hard(pressed):
    shared = shared_by(
        thought(action=PickUpAction, press=3.0, is_over=True),
        thought(action=PickUpAction, press=4.0, is_at_home=False),
        thought(action=PlaceAction, press=5.0),
        thought(action=PickUpAction, press=6.0),
    )
    PressesAsThought(shared=shared, simulation=None).after_tick(executor=None)
    assert pressed == [6.0]


@pytest.mark.parametrize(
    "kind, has_forces",
    [
        (PhysicallySimulatedPlanExecutor, True),
        (KinematicallySimulatedPlanExecutor, False),
    ],
)
def test_joining_adds_it_only_where_there_are_forces(kind, has_forces):
    rewriting = PlanRewriting(transformations=[CloseFingersToObjectWidth(squeeze=0.02)])
    context = SimpleNamespace(
        world=World(),
        get_extension=lambda *, extension_type: rewriting,
        require_extension=lambda *, extension_type: rewriting,
    )
    executor = object.__new__(kind)
    vars(executor).update(
        context=context,
        supplied_context_extensions=[],
        extensions=[],
        simulation="the running one",
    )
    join(shared=shared_by(), executor=executor)
    added = [each for each in executor.extensions if isinstance(each, PressesAsThought)]
    assert [each.simulation for each in added] == ["the running one"] * has_forces
    weighing = [
        each for each in executor.extensions if isinstance(each, WeighsAsThought)
    ]
    assert [each.simulation for each in weighing] == ["the running one"] * has_forces
    gentle = [
        each
        for each in rewriting.transformations
        if isinstance(each, CloseToWidthAsFastAsDecided)
    ]
    assert len(gentle) == has_forces
