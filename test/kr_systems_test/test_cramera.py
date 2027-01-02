"""
What CRAMERA is told of the values that the language model backend offered.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import pytest

pytest.importorskip("cramera_protocol")

from cramera_protocol.resolutions import PlanResolutions, SceneHighlight  # noqa: E402

from kr_systems.coordinator.parts import (  # noqa: E402
    Decision,
    OpenChoice,
    OpenNumber,
    OpenWay,
    Option,
)
from kr_systems.coordinator.words import By  # noqa: E402
from kr_systems.cramera import Answerer, OfferedAction, PublishedDecisions  # noqa: E402
from kr_systems.language_model_backend import (  # noqa: E402
    BackendMemory,
    Basis,
    ResolvedValue,
)

# %% an action and a viewer


@dataclass(kw_only=True)
class SetDown:
    """
    An action with a place and a speed.
    """

    place: str
    """
    Where to.
    """

    speed: float | None
    """
    How fast.
    """

    threshold: float = 0.1
    """
    What nobody asks about.
    """


@dataclass(kw_only=True)
class RememberingPublisher:
    """
    Stands in for what the viewer reads, and keeps all that it is given.
    """

    published: list[PlanResolutions] = field(default_factory=list)
    """
    Everything that was published.
    """

    @property
    def resolutions(self) -> RememberingPublisher:
        """
        Where resolutions are published.
        """
        return self

    def publish(self, resolutions: PlanResolutions) -> None:
        """
        Keep them.
        """
        self.published.append(resolutions)

    def scene_highlight(self, *, about: list) -> SceneHighlight:
        """
        :return: Nothing, since there is no scene.
        """
        return SceneHighlight()


@pytest.fixture
def values() -> list[ResolvedValue]:
    """
    :return: What the backend remembers of one action: a place, a speed and a way that
        were decided, and a threshold of CRAM.
    """
    place = OpenChoice(
        name="place", words="Where to.", options=[Option(name="beside the plate")]
    )
    speed = OpenNumber(
        name="speed",
        words="How fast.",
        low=0.0,
        high=1.0,
        usual=0.4,
        unit="m/s",
        shown_by="",
    )
    way = OpenWay(name="keep_upright", words="It does not lean.")
    step = SimpleNamespace(fields=[place, way], numbers=[speed])
    offered = SetDown(place="a pose", speed=0.05)

    def resolved(
        *, field_name: str, value: object, basis: Basis, decision: Decision | None
    ) -> ResolvedValue:
        """
        :return: One value of the action.
        """
        return ResolvedValue(
            action=SetDown,
            offered_in=offered,
            field_name=field_name,
            value=value,
            basis=basis,
            because="" if decision is None else decision.because,
            decision=decision,
        )

    decided = {
        "step": step,
        "settled_by": By.REASONING,
        "because": "A hard impact can crack it.",
    }
    return [
        resolved(
            field_name="threshold", value=0.1, basis=Basis.MEASURED, decision=None
        ),
        resolved(
            field_name="place",
            value=offered.place,
            basis=Basis.KNOWN,
            decision=Decision(field="place", chosen=place.options[0], **decided),
        ),
        resolved(
            field_name="speed",
            value=offered.speed,
            basis=Basis.OPEN_HYPOTHESIS,
            decision=Decision(field="speed", number=offered.speed, **decided),
        ),
        resolved(
            field_name="keep_upright",
            value=True,
            basis=Basis.OPEN_HYPOTHESIS,
            decision=Decision(field="keep_upright", is_added=True, **decided),
        ),
    ]


# %% one action


def test_only_what_was_decided_is_an_open_part(values):
    resolution = OfferedAction(values=values, number=1, offered_at=5.0).resolution(
        highlight=SceneHighlight()
    )
    assert {each.identifier: each.answers for each in resolution.parts} == {
        "place": ["beside the plate"],
        "speed": ["0.05 m/s"],
        "keep_upright": ["yes"],
    }


def test_a_part_says_who_decided_it_and_why(values):
    resolution = OfferedAction(values=values, number=1, offered_at=5.0).resolution(
        highlight=SceneHighlight()
    )
    place, speed, _ = resolution.parts
    assert place.backend == Answerer.KNOWLEDGE_SYSTEMS.description
    assert speed.backend == Answerer.LANGUAGE_MODEL.description
    assert speed.statement == "How fast."
    assert values[2].because in speed.evidence


def test_a_way_stands_beside_the_fields_of_the_action(values):
    resolution = OfferedAction(values=values, number=1, offered_at=5.0).resolution(
        highlight=SceneHighlight()
    )
    parts = [each.part for each in resolution.underspecified]
    assert parts == [None, "place", "speed", None, "keep_upright"]


# %% while the plan runs


def test_an_action_that_is_tried_again_is_shown_once(values):
    again = SetDown(place="a pose", speed=0.05)
    memory = BackendMemory(
        values=values + [replace(each, offered_in=again) for each in values]
    )
    publisher = RememberingPublisher()
    PublishedDecisions(memory=memory, publisher=publisher).publish_new()
    (published,) = publisher.published
    assert len(published.resolutions) == 1


def test_each_offered_action_is_published_once(values):
    memory = BackendMemory()
    publisher = RememberingPublisher()
    decisions = PublishedDecisions(memory=memory, publisher=publisher)
    decisions.publish_new()
    assert publisher.published == []
    memory.values += values
    decisions.publish_new()
    decisions.publish_new()
    (published,) = publisher.published
    assert [each.identifier for each in published.resolutions] == ["1"]
