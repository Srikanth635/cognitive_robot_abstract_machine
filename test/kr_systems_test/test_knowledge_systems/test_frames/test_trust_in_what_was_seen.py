"""How far what is usual can be relied on, once a robot has looked: by who looked, and by whether it bears out what was said."""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import entity, variable

from kr_systems import Standing, Trust, TrustOf
from kr_systems.knowledge_systems.frames import Frames
from kr_systems.knowledge_systems.frames.asking.known import KnownSlot
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source

# %% what was seen


def _after_seeing(*values: Value, kind: str, slot: str, source: Source) -> KnownSlot:
    """
    :param values: What was seen, each of another thing of that kind in another kitchen.
    :return: What is usual of the slot from then on.
    """
    knowledge = Frames().knowledge
    for number, value in enumerate(values):
        knowledge.record(
            Evidence(
                kind=kind,
                slot=slot,
                value=value,
                source=source,
                context=f"kitchen {number}",
                individual=f"{kind} {number}",
            )
        )
    return Frames(knowledge).frame(kind).usual(slot)


# %% who looked


@pytest.mark.parametrize("kind", ["Mug", "Avocado"], ids=["written", "said by a model"])
@pytest.mark.parametrize(
    ("source", "trust"),
    [(Source.SIMULATION, Trust.SIMULATED), (Source.EXECUTION, Trust.SEEN)],
)
def test_what_a_real_robot_saw_counts_as_seen(
    kind: str, source: Source, trust: Trust
) -> None:
    usual = Frames().frame(kind).usual("width").typical
    width = _after_seeing(usual, usual, usual, kind=kind, slot="width", source=source)
    assert width.trust is trust
    assert [each.is_simulation for each in width.evidence] == [
        source is Source.SIMULATION
    ] * 3


# %% what was written


def test_what_nobody_looked_at_is_as_it_was_written() -> None:
    weight = Frames().frame("Mug").usual("weight")
    assert weight.trust is Trust.WRITTEN and not weight.evidence


def test_what_was_written_and_seen_otherwise_is_doubted() -> None:
    weight = _after_seeing(
        1.8, 1.8, 1.8, 1.8, 1.8, 1.8, kind="Mug", slot="weight", source=Source.EXECUTION
    )
    assert weight.typical > Frames().frame("Mug").usual("weight").typical
    assert (
        weight.trust is Trust.DOUBTED
        and weight.standing is Standing.DISAGREED
        and len(weight.evidence) == 6
    )
    assert weight.said_by is None and not weight.is_hypothesis


def test_all_that_was_written_as_usual_is_borne_out() -> None:
    usual = Frames().frame("Mug").usual("weight")
    assert usual.least < usual.typical < usual.most
    weight = _after_seeing(
        usual.least, usual.most, kind="Mug", slot="weight", source=Source.EXECUTION
    )
    assert weight.standing is Standing.AGREED


def test_it_can_be_queried() -> None:
    doubted = _after_seeing(
        1.8, 1.8, kind="Mug", slot="weight", source=Source.EXECUTION
    )
    slot = variable(KnownSlot, list(doubted.frame.slots))
    assert entity(slot).where(TrustOf(statement=slot) == Trust.DOUBTED).tolist() == [
        doubted
    ]
