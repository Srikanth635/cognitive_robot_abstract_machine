"""
What segmind's detectors find of a world while it changes: the situations that hold,
from when until when, in the ontology's terms.
"""

from __future__ import annotations

from uuid import UUID

from llm_reasoner.inner_world.monitors import SituationMonitor
from llm_reasoner.inner_world.situations import HeldSituation, Situation, TimeSpan
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)


# %% what was observed
def situations_of(
    *, monitor: SituationMonitor, relation: RelationDefinition, until: float
) -> list[HeldSituation]:
    """
    :return: When the relation held, as the monitor observed it.
    """
    return [
        held
        for held in monitor.observed_run(until=until).held_situations
        if held.situation.relation is relation
    ]


def touching(*, first: UUID, second: UUID) -> tuple[UUID, ...]:
    """
    :return: Two things that touch, in the order the monitor names them.
    """
    return tuple(sorted((first, second), key=str))


# %% situations
def test_a_support_holds_from_the_first_to_the_last_time_it_was_observed(
    monitor, box_on_a_table
):
    """
    The table supports the box until the second before it is found lifted.
    """
    monitor.observe(time=0.0)
    monitor.observe(time=1.0)
    box_on_a_table.put_box(z=0.6)
    monitor.observe(time=2.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.SUPPORTS, until=2.0
    ) == [
        HeldSituation(
            situation=Situation(
                relation=RelationDefinition.SUPPORTS,
                individuals=(box_on_a_table.table.id, box_on_a_table.box.id),
            ),
            span=TimeSpan(start=0.0, end=1.0),
        )
    ]


def test_a_contact_still_made_holds_until_the_end_asked_for(monitor, box_on_a_table):
    """
    The box touches the table through to the end of the run.
    """
    monitor.observe(time=0.0)
    monitor.observe(time=1.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.IN_CONTACT_WITH, until=1.5
    ) == [
        HeldSituation(
            situation=Situation(
                relation=RelationDefinition.IN_CONTACT_WITH,
                individuals=touching(
                    first=box_on_a_table.box.id, second=box_on_a_table.table.id
                ),
            ),
            span=TimeSpan(start=0.0, end=1.5),
        )
    ]


def test_a_contact_made_again_is_another_situation(monitor, box_on_a_table):
    """
    A box lifted and put back touched the table twice.
    """
    monitor.observe(time=0.0)
    box_on_a_table.put_box(z=0.6)
    monitor.observe(time=1.0)
    box_on_a_table.put_box(z=box_on_a_table.standing_height)
    monitor.observe(time=2.0)

    assert [
        held.span
        for held in situations_of(
            monitor=monitor, relation=RelationDefinition.IN_CONTACT_WITH, until=3.0
        )
    ] == [TimeSpan(start=0.0, end=0.0), TimeSpan(start=2.0, end=3.0)]


def test_a_box_put_into_a_bin_is_contained_in_it(box_on_a_table):
    """
    The box is in the bin from the moment it stands on its floor.
    """
    bin_body = box_on_a_table.add_bin()
    monitor = SituationMonitor(world=box_on_a_table.world, bodies=[box_on_a_table.box])
    monitor.observe(time=0.0)
    box_on_a_table.put_box(x=0.3, z=0.12)
    monitor.observe(time=1.0)

    assert situations_of(
        monitor=monitor, relation=RelationDefinition.CONTAINED_IN, until=1.0
    ) == [
        HeldSituation(
            situation=Situation(
                relation=RelationDefinition.CONTAINED_IN,
                individuals=(box_on_a_table.box.id, bin_body.id),
            ),
            span=TimeSpan(start=1.0, end=1.0),
        )
    ]


def test_a_run_lasts_until_the_second_asked_for(monitor):
    monitor.observe(time=0.0)

    assert monitor.observed_run(until=2.5).duration == 2.5
