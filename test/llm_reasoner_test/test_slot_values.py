"""
Tests of reading a value a sub-agent's finding states for a slot: whether the slot
accepts it, and the value in the slot's own type.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import the

from llm_reasoner.resolver.reflection import Slot
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import SlotValueProblem, StatedSlotValue
from llm_reasoner.world.naming import HandleRegistry

from .resolver_mimics import (
    ActionOnAKindOfContainer,
    ActionWithADefaultChoice,
    ActionWithAValueOfSeveralTypes,
    CandidateBody,
    Container,
    Cup,
    Side,
)
from .resolver_queries import open_slots, tilt_query


# %% helpers
def offered(slot: Slot, value: object, handles: HandleRegistry | None = None):
    """
    :return: The value as a finding offers it for the slot.
    """
    return StatedSlotValue(
        slot=slot, offered=value, handles=handles or HandleRegistry()
    )


def refused(slot: Slot, value: object, problem: SlotValueProblem) -> SlotValueRejected:
    """
    :return: The rejection of the value for the slot, for that reason.
    """
    return SlotValueRejected(slot_path=slot.path, value=value, reason=problem)


@pytest.fixture
def side_slot(jug) -> Slot:
    query = the(ActionWithADefaultChoice)(source=jug, side=..., depth=0.1, support=None)
    (slot,) = open_slots(query)
    return slot


@pytest.fixture
def kind_slot() -> Slot:
    (slot,) = open_slots(the(ActionOnAKindOfContainer)(container_kind=...))
    return slot


# %% individuals
class TestIndividuals:
    def test_a_handle_of_a_candidate_is_read_as_the_individual(self, jug):
        source, _ = open_slots(tilt_query(jug))
        handles = HandleRegistry()
        value = offered(source, handles.handle_of(individual=jug), handles)
        assert value.rejection() is None
        assert value.decode() is jug

    def test_a_handle_of_an_individual_outside_the_candidates_is_refused(
        self, jug, pot
    ):
        source, _ = open_slots(tilt_query(jug))
        handles = HandleRegistry()
        handle = handles.handle_of(individual=pot)
        assert offered(source, handle, handles).rejection() == refused(
            source, handle, SlotValueProblem.NOT_A_CANDIDATE
        )

    def test_a_handle_another_registry_gave_out_names_no_individual(self, jug):
        source, _ = open_slots(tilt_query(jug))
        handle = HandleRegistry().handle_of(individual=jug)
        assert offered(source, handle).rejection() == refused(
            source, handle, SlotValueProblem.HANDLE_NAMES_NO_INDIVIDUAL
        )

    def test_what_is_no_text_is_no_handle(self, jug):
        source, _ = open_slots(tilt_query(jug))
        assert offered(source, 1).rejection() == refused(
            source, 1, SlotValueProblem.NOT_A_HANDLE
        )


# %% kinds
class TestKinds:
    def test_the_name_of_a_kind_the_slot_ranges_over_is_read_as_the_kind(
        self, kind_slot
    ):
        value = offered(kind_slot, Cup.__name__)
        assert value.rejection() is None
        assert value.decode() is Cup

    @pytest.mark.parametrize("named", [CandidateBody.__name__, 3, {"kind": "Cup"}])
    def test_what_names_none_of_the_slots_kinds_is_refused(self, kind_slot, named):
        assert Container in kind_slot.candidates
        assert offered(kind_slot, named).rejection() == refused(
            kind_slot, named, SlotValueProblem.NOT_A_KIND
        )


# %% plain values
class TestPlainValues:
    def test_an_enumeration_member_is_read_by_its_name(self, side_slot):
        value = offered(side_slot, Side.LEFT.name)
        assert value.rejection() is None
        assert value.decode() is Side.LEFT

    def test_a_number_is_read_as_the_slots_type(self, jug):
        _, angle = open_slots(tilt_query(jug))
        value = offered(angle, 1)
        assert value.rejection() is None
        assert (value.decode(), type(value.decode())) == (1.0, float)

    @pytest.mark.parametrize("stated", [True, "steep", None])
    def test_what_is_no_number_is_refused_for_a_number(self, jug, stated):
        _, angle = open_slots(tilt_query(jug))
        assert offered(angle, stated).rejection() == refused(
            angle, stated, SlotValueProblem.NOT_OF_THE_SLOTS_TYPE
        )

    def test_a_value_is_read_as_the_first_of_the_slots_types_taking_it(self):
        (amount,) = open_slots(the(ActionWithAValueOfSeveralTypes)(amount=...))
        assert [offered(amount, stated).decode() for stated in (2, "half")] == [
            2,
            "half",
        ]
