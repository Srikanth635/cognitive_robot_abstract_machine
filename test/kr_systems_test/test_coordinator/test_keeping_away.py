"""
How far the hand and what it holds are asked to stay away from others.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("coraplex")
from kr_systems.coordinator.cram.reaching import keeping_away  # noqa: E402
from kr_systems.coordinator.cram.reaching.keeping_away import KeepApart, LetTheArmDown  # noqa: E402

ASKED = 0.05


class Named(SimpleNamespace):
    """
    Something with a name that can be the key of a dictionary.
    """

    __hash__ = object.__hash__


@pytest.mark.parametrize(
    "room, kept",
    [(None, ASKED), (0.2, ASKED), (0.03, 0.025), (0.001, 0.002)],
    ids=["far from the goal", "enough room", "less room", "hardly any room"],
)
def test_no_more_distance_is_asked_for_than_the_goal_leaves(monkeypatch, room, kept):
    knife, glass, finger = (
        Named(name=SimpleNamespace(name=each)) for each in ("knife", "glass", "finger")
    )
    asked = {}

    class Alone(KeepApart):
        def __init__(self):
            self.leeway, self.report = SimpleNamespace(changed=[]), []

        _thing = staticmethod(
            lambda action: SimpleNamespace(root=knife, name=knife.name)
        )
        _others = lambda self, **_: [([glass], ASKED)]  # noqa: E731

        def _at_the_goals(self, action, held, moved, others):
            return [] if room is None else [(glass, room, False)]

        @staticmethod
        def _keep_apart(action, these, those, distance):
            for each in those:
                asked[these[0].name.name, each.name.name] = distance

    monkeypatch.setattr(keeping_away.BOOK, "things", lambda *_: [], raising=False)
    hand = SimpleNamespace(bodies_with_collision=[finger])
    Alone().apply(plan_node=SimpleNamespace(arm=SimpleNamespace(end_effector=hand)))
    assert asked["knife", "glass"] == pytest.approx(kept)
    assert asked["finger", "glass"] == pytest.approx(min(kept, 0.02))


@pytest.mark.parametrize(
    "room, asked_of_the_wrist",
    [(0.2, []), (0.01, [0.005]), (0.001, [0.002])],
    ids=["enough room", "less room", "hardly any room"],
)
def test_the_arm_may_get_down_to_the_table(room, asked_of_the_wrist):
    """
    The held thing hangs on the arm, and has to get to the table all the same.

    The wrist goes where the hand goes, so it may get closer if it has to.
    """
    cup, table, finger, wrist, forearm = (
        Named(name=SimpleNamespace(name=each))
        for each in ("cup", "table", "finger", "wrist", "forearm")
    )
    asked = []

    class Alone(LetTheArmDown):
        def __init__(self):
            pass

        _thing = staticmethod(lambda action: SimpleNamespace(root=cup))
        _fixed_to_the_hand = staticmethod(lambda *, action: [wrist])

        def _at_the_goals(self, action, held, moved, others):
            return [(table, room, False)]

        @staticmethod
        def _keep_apart(action, these, those, distance):
            asked.append((these, those, distance))

    of_the_arm = [forearm, wrist, finger]
    Alone().apply(
        plan_node=SimpleNamespace(
            arm=SimpleNamespace(
                end_effector=SimpleNamespace(bodies_with_collision=[finger, cup]),
                bodies_with_collision=[*of_the_arm, cup],
            ),
            world=SimpleNamespace(bodies_with_collision=[table, *of_the_arm, cup]),
            robot=SimpleNamespace(bodies=of_the_arm),
        )
    )
    everything_behind, *closer = asked
    assert everything_behind == ([forearm, wrist], [table], 0.02)
    assert closer == [
        ([wrist], [table], pytest.approx(each)) for each in asked_of_the_wrist
    ]
