"""
The queries the tests resolve, and how the tests read a query's slots and a queried
class's fields.
"""

from __future__ import annotations

import dataclasses

from krrood.entity_query_language.factories import the, variable
from krrood.entity_query_language.query.match import Match

from llm_reasoner.resolver.reflection import Slot, SlotReflector

from .resolver_mimics import ActionWithBodyAndValueSlots, CandidateBody


# %% queries
def tilt_query(*bodies: CandidateBody) -> Match:
    """
    :return: A query for a tilting action whose body, among those given, and angle are
        both left open.
    """
    return the(ActionWithBodyAndValueSlots)(
        source=variable(CandidateBody, list(bodies)), angle=...
    )


# %% slots and fields
def slot_path(owner: type, *attribute_names: str) -> str:
    """
    :return: The access path of an attribute of a queried type, as a slot names it.
    """
    return ".".join([owner.__name__, *attribute_names])


def reflected(query: Match) -> list[Slot]:
    """
    :return: Every slot of the query, given and open.
    """
    return SlotReflector().reflect(expression=query)


def defaulted_slots(query: Match) -> list[Slot]:
    """
    :return: The slots of the fields the query leaves to their defaults.
    """
    return SlotReflector().defaulted_slots(expression=query)


def open_slots(query: Match) -> list[Slot]:
    """
    :return: The slots the query leaves open.
    """
    return [slot for slot in reflected(query) if slot.is_open]


def declared_field(owner: type, name: str) -> dataclasses.Field:
    """
    :return: The field of that name as the dataclass declares it.
    """
    (declared,) = [
        declared for declared in dataclasses.fields(owner) if declared.name == name
    ]
    return declared
