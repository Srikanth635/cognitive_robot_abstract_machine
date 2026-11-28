"""
Tests of the handles the individuals of a world are named by.
"""

from __future__ import annotations

import gc

import pytest

from llm_reasoner.world.exceptions import ExpiredHandle, UnknownHandle
from llm_reasoner.world.naming import HandleRegistry

from .resolver_mimics import CandidateBody, Cup


# %% giving handles out
def test_a_handle_names_the_kind_and_counts_its_individuals(jug, pot):
    registry = HandleRegistry()
    handles = [registry.handle_of(individual=body) for body in (jug, pot)]
    assert handles == [
        f"{CandidateBody.__name__}{registry.kind_separator}{number}"
        for number in (1, 2)
    ]


def test_each_kind_is_counted_on_its_own(jug):
    registry = HandleRegistry()
    cup = Cup()
    registry.handle_of(individual=jug)
    assert registry.handle_of(individual=cup) == (
        f"{Cup.__name__}{registry.kind_separator}1"
    )


def test_an_individual_keeps_its_handle(jug, pot):
    registry = HandleRegistry()
    first = registry.handle_of(individual=jug)
    registry.handle_of(individual=pot)
    assert registry.handle_of(individual=jug) == first


# %% reading handles back
def test_a_handle_gives_back_its_individual(jug):
    registry = HandleRegistry()
    handle = registry.handle_of(individual=jug)
    assert registry.individual_of(handle=handle) is jug
    assert registry.is_live(handle=handle)


def test_a_handle_never_given_out_is_refused_naming_its_kind(jug):
    registry = HandleRegistry()
    given = registry.handle_of(individual=jug)
    never_given = f"{CandidateBody.__name__}{registry.kind_separator}2"
    with pytest.raises(UnknownHandle) as raised:
        registry.individual_of(handle=never_given)
    assert raised.value.kind_name == CandidateBody.__name__
    assert not registry.is_live(handle=never_given)
    assert registry.is_live(handle=given)


def test_text_not_written_as_a_handle_names_no_kind():
    with pytest.raises(UnknownHandle) as raised:
        HandleRegistry().individual_of(handle="the jug")
    assert raised.value.kind_name is None


def test_a_handle_expires_with_its_individual():
    registry = HandleRegistry()
    body = CandidateBody(name="glass")
    handle = registry.handle_of(individual=body)
    del body
    gc.collect()
    with pytest.raises(ExpiredHandle) as raised:
        registry.individual_of(handle=handle)
    assert raised.value.handle == handle
    assert not registry.is_live(handle=handle)


# %% why a handle names nothing
def test_a_handle_naming_an_individual_has_no_naming_error(jug):
    registry = HandleRegistry()
    assert registry.naming_error(handle=registry.handle_of(individual=jug)) is None


def test_the_error_of_a_handle_is_the_one_reading_it_back_raises(jug):
    registry = HandleRegistry()
    never_given = f"{CandidateBody.__name__}{registry.kind_separator}7"
    error = registry.naming_error(handle=never_given)
    with pytest.raises(UnknownHandle) as raised:
        registry.individual_of(handle=never_given)
    assert (type(error), error.handle, error.kind_name) == (
        UnknownHandle,
        raised.value.handle,
        raised.value.kind_name,
    )
