"""
The inner world looks on while a thing is put down, and changes nothing.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import PropertiesExpert
from kr_systems.coordinator.cram.action.listening import InnerWorldListener, PutDownNote
from kr_systems.world.inner_world import ActionTrialWithForces, InnerWorld
from krrood.entity_query_language.factories import entity, variable
from kr_systems.language_model_backend import LanguageModelBackend
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug, Table

from ..test_coordinator.test_holding import ABOVE, SIDE, on_a_floor, room, vessel
from .test_carried_out import PrefersPlaces, carry_out, pick_up, put_down


class Breaks(InnerWorld):
    """
    Cannot try anything.
    """

    def try_put_down(self, **_):
        np.random.seed(7)
        raise ValueError("nothing works in here")


class SaysTheVaseFalls(InnerWorld):
    """
    Would want another candidate each time.
    """

    def try_put_down(self, **_):
        np.random.seed(7)
        return SimpleNamespace(
            goes_well=False,
            harmed=[SimpleNamespace(name="vase")],
            trials=[SimpleNamespace(placed="mug")],
        )


AS_WITHOUT = 0.005
"""
How far two runs may end from each other, in metres. The motions of Giskard are not the same to the last digit: two
runs that nobody listens to were already 1.9 mm apart.
"""


def run(listener):
    """
    :return: The backend, and where everything is after a mug was moved.
    """
    scene = on_a_floor(room(Mug, vessel(height=0.18)))
    table = scene.world.get_body_by_name(name="table")
    with scene.world.modify_world():
        scene.world.add_semantic_annotation(semantic_annotation=Table(root=table))
    listeners = [] if listener is None else [listener]
    backend = LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()], listeners=listeners),
        model=PrefersPlaces(SIDE, ABOVE),
    )
    outcome = carry_out(scene, backend, pick_up(scene.thing), put_down(scene.thing))
    assert outcome.succeeded, outcome
    poses = [each.global_transform.to_np() for each in scene.world.bodies]
    decisions = [
        (each.field, str(each.value)) for each in backend.shared.coordinator.decisions
    ]
    return backend, np.array(poses), decisions


@pytest.fixture(scope="module")
def without():
    return run(None)


def not_listening():
    listener = InnerWorldListener.keeping_in()
    listener.is_listening = False
    return listener


@pytest.mark.parametrize(
    "make, would_have_changed, words",
    [
        (InnerWorldListener.keeping_in, False, "can be put down there"),
        (lambda: InnerWorldListener(inner_world=SaysTheVaseFalls()), True, "vase"),
        (lambda: InnerWorldListener(inner_world=Breaks()), None, "nothing works"),
        (not_listening, ..., ""),
    ],
)
def test_it_notes_and_changes_nothing(without, make, would_have_changed, words):
    _, poses, decisions = without
    backend, now, decided = run(make())
    assert decided == decisions
    assert np.allclose(now, poses, rtol=0, atol=AS_WITHOUT)
    note = variable(PutDownNote, domain=backend.shared.coordinator.stored)
    notes = entity(note).tolist()
    if would_have_changed is ...:
        assert not notes
        return
    (only,) = notes
    print(only, only.seconds)
    assert only.would_have_changed is would_have_changed
    assert words in str(only)


def test_no_trial_is_replaced_if_nobody_listens():
    chooser = SimpleNamespace(trial=None)
    not_listening().join(executor=SimpleNamespace(child_chooser=chooser))
    assert not isinstance(chooser.trial, ActionTrialWithForces)
